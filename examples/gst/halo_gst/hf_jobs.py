"""Hugging Face Jobs launcher, paid from the HF credit only: every job reserves its worst case (GPUs x rate x hard
timeout) in halo_gst/budget.py before it starts and settles from the job's own clock. The job runs Halo's image on
this checkout's halo/, scripts/ and examples/gst, uploaded to a private code repo and mounted read-only at a pinned
revision, so the run is reproducible from that commit."""

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
from huggingface_hub import HfApi, Volume

from halo_gst.budget import Budget
from halo_gst.serving import serve_flags

logger = logging.getLogger(__name__)

HALO_VERSION = "1.3.0"
HALO_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
PLATFORM = "huggingface"
CODE_REPO_NAME = "halo-gst-code"
CODE_MOUNT = "/code"
CODE_PATTERNS = ["halo/**", "scripts/**", "examples/gst/**"]
CODE_IGNORE = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**"]
FLAVORS = {"H200": "h200", "A100": "a100-large", "CPU": "cpu-upgrade"}
SERVER_ALIAS = "rollout"
ADAPTER_NAME = "gst"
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


_CODE_SETUP = (
    f"mkdir -p /workspace && cp -r {CODE_MOUNT}/. /workspace/ && cd /workspace",
    "export PYTHONPATH=/workspace:/workspace/examples/gst PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
)


def _code_volume(owner: str, revision: str) -> Volume:
    return Volume(
        type="model", source=f"{owner}/{CODE_REPO_NAME}", mount_path=CODE_MOUNT, revision=revision, read_only=True
    )


def _owner(out_repo: str) -> str:
    return out_repo.split("/", 1)[0]


def sft_job(
    recipe: str, *, code_revision: str, out_repo: str, hours: float, gpu: str = "H200", max_steps: int | None = None
) -> dict[str, Any]:
    """The run_job arguments for one SFT run of ``recipe`` that uploads its output to the private ``out_repo``."""
    script = "\n".join(
        [
            "set -euo pipefail",
            *_CODE_SETUP,
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            f"python scripts/training/sft.py {recipe} --report_to=none --output_dir=/workspace/out"
            + (f" --max_steps={max_steps}" if max_steps else ""),
            f"hf upload {out_repo} /workspace/out . --private --commit-message 'SFT: {recipe}'",
            "last=$(ls -d /workspace/out/checkpoint-* | sort -V | tail -1)",
            f'hf upload {out_repo} "$last" . --private --commit-message "final adapter at the root"',
        ]
    )
    return {
        "image": HALO_IMAGE,
        "command": ["bash", "-c", script],
        "flavor": FLAVORS[gpu],
        "timeout": f"{hours:g}h",
        "secrets": {"HF_TOKEN": None},
        "volumes": [_code_volume(_owner(out_repo), code_revision)],
        "labels": {"project": "halo-gst", "kind": "sft"},
    }


def eval_jobs(
    *,
    model: str,
    adapter: str | None,
    envs: tuple[str, ...],
    runs: int,
    code_revision: str,
    owner: str,
    hours: float,
    group: str,
    api_key: str,
    result_name: str,
    seeds: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A vLLM server job and an eval client job in one network group; the client scores each of ``envs`` against the
    server and uploads each result to the private ``<owner>/gst-eval-results`` dataset as ``<result_name>/<env>.json``,
    with its episodes beside it."""
    serve = ["vllm serve", model, "--host 0.0.0.0 --port 8000", '--api-key "$OPENAI_API_KEY"',
             "--seed 0 --max-model-len 32768", *serve_flags(model)]  # fmt: skip
    if adapter:
        serve += ["--enable-lora --max-lora-rank 64", f"--lora-modules {ADAPTER_NAME}={adapter}"]
    client_lines = []
    for env in envs:
        client_lines += [
            " ".join(
                [
                    "python examples/gst/eval_gst.py",
                    f"--model {ADAPTER_NAME if adapter else model}",
                    f"--base_url http://${{HF_NETWORK_GROUP_PREFIX}}{SERVER_ALIAS}:8000/v1",
                    f"--env {env} --runs {runs} --out /workspace/{env}.json --save_trajectories",
                    *([f"--seeds {seeds}"] if seeds else []),
                ]
            ),
            f"hf upload {owner}/gst-eval-results /workspace/{env}.json {result_name}/{env}.json "
            "--repo-type dataset --private",
            f"hf upload {owner}/gst-eval-results /workspace/{env}.trajectories.jsonl.gz "
            f"{result_name}/{env}.trajectories.jsonl.gz --repo-type dataset --private",
        ]
    common = {"timeout": f"{hours:g}h", "network_group": group, "labels": {"project": "halo-gst", "kind": "eval"}}
    server = {
        **common,
        "image": VLLM_IMAGE,
        "flavor": FLAVORS["H200"],
        "network_aliases": [SERVER_ALIAS],
        "command": ["bash", "-c", "set -euo pipefail\nexec " + " ".join(serve)],
        "env": {"VLLM_LOGGING_LEVEL": "WARNING"},
        "secrets": {"OPENAI_API_KEY": api_key, "HF_TOKEN": None},
    }
    client = {
        **common,
        "image": HALO_IMAGE,
        "flavor": FLAVORS["A100"],  # HF places no CPU flavor in an H200's network group
        "command": ["bash", "-c", "\n".join(["set -euo pipefail", *_CODE_SETUP, *client_lines])],
        "secrets": {"OPENAI_API_KEY": api_key, "HF_TOKEN": None},
        "volumes": [_code_volume(owner, code_revision)],
    }
    return server, client


NCCL_ENV = {"NCCL_NET": "Socket", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "^lo,docker"}


def merge_job(*, adapter_repo: str, out_repo: str, code_revision: str, hours: float) -> dict[str, Any]:
    """Fold a LoRA adapter into its base model on CPU and upload the full model to the private ``out_repo``."""
    script = "\n".join(
        [
            "set -euo pipefail",
            *_CODE_SETUP,
            f"hf download {adapter_repo} --local-dir /workspace/adapter --exclude 'checkpoint-*/*' --exclude 'log/*'",
            "python scripts/after_training/merge_peft_adapters.py --adapter_dir /workspace/adapter "
            "--output_dir /workspace/merged --streaming",
            f"hf upload {out_repo} /workspace/merged . --private --commit-message 'merged {adapter_repo}'",
        ]
    )
    return {
        "image": HALO_IMAGE,
        "command": ["bash", "-c", script],
        "flavor": FLAVORS["CPU"],
        "timeout": f"{hours:g}h",
        "secrets": {"HF_TOKEN": None},
        "volumes": [_code_volume(_owner(out_repo), code_revision)],
        "labels": {"project": "halo-gst", "kind": "merge"},
    }


def grpo_jobs(
    *,
    recipe: str,
    model: str,
    out_repo: str,
    code_revision: str,
    owner: str,
    hours: float,
    group: str,
    max_steps: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A vLLM rollout server and an environmental-GRPO trainer in one network group; the trainer pushes its weights
    to the server over NCCL and uploads its checkpoints and completions to the private ``out_repo`` when it exits."""
    serve = ["vllm serve", model, "--host 0.0.0.0 --port 8000 --seed 0 --max-model-len 32768",
             "--gpu-memory-utilization 0.85 --dtype auto", "--weight-transfer-config '{\"backend\": \"nccl\"}'",
             "--moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs",
             "--enable-prefix-caching", *serve_flags(model)]  # fmt: skip
    train = [
        f"python examples/gst/train_gst.py {recipe}",
        f"--model_name_or_path={model}",
        f"--rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}{SERVER_ALIAS}:8000",
        "--output_dir=/workspace/out --report_to=none",
        *([f"--max_steps={max_steps}"] if max_steps else []),
    ]
    upload = f"hf upload {out_repo} /workspace/out . --private --commit-message 'GRPO: {recipe}'"
    common = {"timeout": f"{hours:g}h", "network_group": group, "labels": {"project": "halo-gst", "kind": "grpo"}}
    server = {
        **common,
        "image": VLLM_IMAGE,
        "flavor": FLAVORS["H200"],
        "network_aliases": [SERVER_ALIAS],
        "command": ["bash", "-c", "set -euo pipefail\nexec " + " ".join(serve)],
        "env": {**NCCL_ENV, "VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"},
        "secrets": {"HF_TOKEN": None},
    }
    trainer = {
        **common,
        "image": HALO_IMAGE,
        "flavor": FLAVORS["H200"],
        "command": [
            "bash",
            "-c",
            "\n".join(
                [
                    "set -euo pipefail",
                    *_CODE_SETUP,
                    "mkdir -p /workspace/out",
                    "finish() {",
                    f"  {upload} || true",
                    "  last=$(ls -d /workspace/out/checkpoint-* 2>/dev/null | sort -V | tail -1)",
                    f'  if [ -n "$last" ]; then hf upload {out_repo} "$last" . --private '
                    "--commit-message 'final adapter at the root' || true; fi",
                    "}",
                    "trap finish EXIT",  # partial checkpoints survive a failed run
                    # a run killed at its hard timeout gets no EXIT trap: upload as it goes
                    f"(while sleep 1200; do {upload} > /dev/null 2>&1 || true; done) &",
                    "nvidia-smi --query-gpu=name,memory.total --format=csv",
                    " ".join(train),
                ]
            ),
        ],
        "env": dict(NCCL_ENV),
        "secrets": {"HF_TOKEN": None},
        "volumes": [_code_volume(owner, code_revision)],
    }
    return server, trainer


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
    info = _wait(api, started.id, poll_secs)
    _settle(budget, run, info)
    if info.status.stage != "COMPLETED":
        raise RuntimeError(f"job {started.id} ended {info.status.stage}: {info.status.message}")
    return info


def launch_pair(
    api: Any,
    budget: Budget,
    name: str,
    server: dict[str, Any],
    client: dict[str, Any],
    *,
    client_gpu: str = "A100",
    poll_secs: float = 60,
) -> Any:
    """Run ``client`` against ``server``: both reserved first, the server cancelled once the client ends (whatever
    happens), both settled; raises if the client did not complete."""
    server_run = budget.reserve(
        PLATFORM, name + " (server)", "H200", gpus=1, timeout_hours=_timeout_hours(server["timeout"])
    )
    client_run = budget.reserve(
        PLATFORM, name + " (client)", client_gpu, gpus=1, timeout_hours=_timeout_hours(client["timeout"])
    )
    server_job = with_retries(lambda: api.run_job(**server))
    logger.info("server job %s started: %s", server_job.id, server_job.url)
    try:
        try:
            client_job = with_retries(lambda: api.run_job(**client))
        except Exception:
            budget.settle(client_run, actual_hours=0)  # never started
            raise
        logger.info("client job %s started: %s", client_job.id, client_job.url)
        info = _wait(api, client_job.id, poll_secs)
        _settle(budget, client_run, info)
    finally:
        with_retries(lambda: api.cancel_job(job_id=server_job.id), waits=RETRY_WAITS * 4)
        _settle(budget, server_run, _wait(api, server_job.id, poll_secs))
    if info.status.stage != "COMPLETED":
        raise RuntimeError(f"eval client {client_job.id} ended {info.status.stage}: {info.status.message}")
    return info


def _wait(api: Any, job_id: str, poll_secs: float) -> Any:
    """Poll until the job ends; a dropped connection is waited out, since the job's own timeout bounds the loop."""
    while True:
        try:
            info = with_retries(lambda: api.inspect_job(job_id=job_id))
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
            continue
        if info.status.stage in TERMINAL:
            return info
        time.sleep(poll_secs)


def _settle(budget: Budget, run: dict[str, Any], info: Any) -> None:
    durations = getattr(info, "durations", None)
    if durations and durations.total_secs:
        hours = durations.total_secs / 3600
    elif created := getattr(info, "created_at", None):  # a job cancelled before it ran reports no duration
        hours = min(run["timeout_hours"], (datetime.now(UTC) - created).total_seconds() / 3600)
    else:
        hours = run["timeout_hours"]
    budget.settle(run, actual_hours=hours)
    logger.info(
        "%s: %s after %.1f min; HF credit left: $%.2f",
        run["name"],
        info.status.stage,
        hours * 60,
        budget.remaining(PLATFORM),
    )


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
