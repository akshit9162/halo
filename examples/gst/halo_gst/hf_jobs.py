"""Hugging Face Jobs launcher, paid from the HF credit only: every job reserves its worst case (GPUs x rate x hard
timeout) in halo_gst/budget.py before it starts and settles from the job's own clock. The job runs Halo's image on
this checkout's halo/, scripts/ and examples/gst, uploaded to a private code repo and mounted read-only at a pinned
revision, so the run is reproducible from that commit."""

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from huggingface_hub import HfApi, Volume

from halo_gst.budget import Budget

logger = logging.getLogger(__name__)

HALO_VERSION = "1.3.0"
HALO_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
PLATFORM = "huggingface"
CODE_REPO_NAME = "halo-gst-code"
CODE_MOUNT = "/code"
CODE_PATTERNS = ["halo/**", "scripts/**", "examples/gst/**"]
CODE_IGNORE = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**"]
FLAVORS = {"H200": "h200"}
TERMINAL = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}
RETRY_WAITS = (5, 15, 30, 60, 120)


def with_retries[T](fn: Callable[[], T], waits: tuple[float, ...] = RETRY_WAITS) -> T:
    """Call ``fn``, retrying on dropped connections (this network resets TLS often); the last failure raises."""
    for wait in waits:
        try:
            return fn()
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
            logger.warning("connection failed (%s); retrying in %ss", exc, wait)
            time.sleep(wait)
    return fn()


def _owner(out_repo: str) -> str:
    return out_repo.split("/", 1)[0]


def sft_job(
    recipe: str, *, code_revision: str, out_repo: str, hours: float, gpu: str = "H200", max_steps: int | None = None
) -> dict[str, Any]:
    """The run_job arguments for one SFT run of ``recipe`` that uploads its output to the private ``out_repo``."""
    script = "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p /workspace && cp -r {CODE_MOUNT}/. /workspace/ && cd /workspace",
            "export PYTHONPATH=/workspace:/workspace/examples/gst PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            f"python scripts/training/sft.py {recipe} --report_to=none --output_dir=/workspace/out"
            + (f" --max_steps={max_steps}" if max_steps else ""),
            f"hf upload {out_repo} /workspace/out . --private --commit-message 'SFT: {recipe}'",
        ]
    )
    return {
        "image": HALO_IMAGE,
        "command": ["bash", "-c", script],
        "flavor": FLAVORS[gpu],
        "timeout": f"{hours:g}h",
        "secrets": {"HF_TOKEN": None},
        "volumes": [
            Volume(
                type="model",
                source=f"{_owner(out_repo)}/{CODE_REPO_NAME}",
                mount_path=CODE_MOUNT,
                revision=code_revision,
                read_only=True,
            )
        ],
        "labels": {"project": "halo-gst", "kind": "sft"},
    }


def _timeout_hours(timeout: str) -> float:
    if not timeout.endswith("h"):
        raise ValueError(f"job timeout {timeout!r} must be given in hours, e.g. '5h'")
    return float(timeout[:-1])


def launch(
    api: Any, budget: Budget, name: str, job: dict[str, Any], *, gpu: str, gpus: int, poll_secs: float = 60
) -> Any:
    """Reserve, start ``job``, wait for it to end and settle; raises if it did not complete. A launcher that dies
    leaves its reservation at the worst case, which the job's hard timeout bounds."""
    run = budget.reserve(PLATFORM, name, gpu, gpus=gpus, timeout_hours=_timeout_hours(job["timeout"]))
    logger.info("reserved $%.2f; HF credit left after: $%.2f", run["usd"], budget.remaining(PLATFORM))
    started = with_retries(lambda: api.run_job(**job))
    logger.info("job %s started: %s", started.id, started.url)
    while True:
        info = with_retries(lambda: api.inspect_job(job_id=started.id))
        if info.status.stage in TERMINAL:
            break
        time.sleep(poll_secs)
    durations = getattr(info, "durations", None)
    hours = durations.total_secs / 3600 if durations and durations.total_secs else run["timeout_hours"]
    budget.settle(run, actual_hours=hours)
    logger.info(
        "job %s %s after %.1f min; HF credit left: $%.2f",
        started.id,
        info.status.stage,
        hours * 60,
        budget.remaining(PLATFORM),
    )
    if info.status.stage != "COMPLETED":
        raise RuntimeError(f"job {started.id} ended {info.status.stage}: {info.status.message}")
    return info


def sync_code(api: HfApi, repo_root: str, owner: str) -> str:
    """Upload this checkout's code to the private code repo; returns the commit the job mounts."""
    repo_id = f"{owner}/{CODE_REPO_NAME}"
    with_retries(lambda: api.create_repo(repo_id, private=True, exist_ok=True))
    commit = with_retries(
        lambda: api.upload_folder(
            repo_id=repo_id,
            folder_path=repo_root,
            allow_patterns=CODE_PATTERNS,
            ignore_patterns=CODE_IGNORE,
            commit_message="code for a GST job",
        )
    )
    return commit.oid
