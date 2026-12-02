"""Hugging Face Jobs launcher: each job is built from one recipe, mounts this checkout's code at a pinned revision,
reserves its worst case against the HF credit before it starts and settles from the job's own clock."""

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from halo_gst.budget import Budget, BudgetExceeded
from halo_gst.datasets import SFT_REPOS
from halo_gst.hf_jobs import CODE_MOUNT, HALO_IMAGE, launch, sft_job, with_retries

HERE = Path(__file__).resolve().parents[1]
RECIPE = HERE / "recipes" / "qwen3-4b-sft.yaml"


def _budget(tmp_path, credit):
    cfg = tmp_path / "budget.yaml"
    cfg.write_text(
        yaml.safe_dump({"platforms": {"huggingface": {"credit_usd": credit, "rates_usd_per_hour": {"H200": 5.0}}}})
    )
    return Budget(cfg, tmp_path / "ledger.jsonl")


def test_sft_recipe_trains_every_tier_with_its_tools():
    cfg = yaml.safe_load(RECIPE.read_text())
    assert cfg["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert cfg["dataset"] == [f"{repo}@train" for repo in SFT_REPOS]
    assert len(SFT_REPOS) == 7
    assert cfg["conversation_field"] == "messages" and cfg["tools_field"] == "tools"
    assert cfg["max_length"] >= 12_288  # the longest worked example is ~9.3k tokens
    assert cfg["use_peft"] and cfg["report_to"] == "none"


def test_sft_job_runs_the_recipe_on_mounted_code_and_uploads_the_adapter():
    job = sft_job("examples/gst/recipes/qwen3-4b-sft.yaml", code_revision="abc123", out_repo="me/gst-sft", hours=5)
    assert job["image"] == HALO_IMAGE and job["flavor"] == "h200" and job["timeout"] == "5h"
    (vol,) = job["volumes"]
    assert (vol.source, vol.revision, vol.mount_path, vol.read_only) == (
        "me/halo-gst-code",
        "abc123",
        CODE_MOUNT,
        True,
    )
    assert set(job["secrets"]) == {"HF_TOKEN"}
    script = job["command"][-1]
    assert "python scripts/training/sft.py examples/gst/recipes/qwen3-4b-sft.yaml" in script
    assert "--report_to=none" in script and "--output_dir=/workspace/out" in script
    assert "hf upload me/gst-sft /workspace/out" in script and "--private" in script
    assert script.index("sft.py") < script.index("hf upload") and script.startswith("set -euo pipefail")


class _FakeApi:
    def __init__(self, running_secs=1800):
        self.started, self.running_secs = [], running_secs

    def run_job(self, **spec):
        self.started.append(spec)
        return SimpleNamespace(id="job1", url="https://hf/job1")

    def inspect_job(self, job_id):
        return SimpleNamespace(
            status=SimpleNamespace(stage="COMPLETED", message=None),
            durations=SimpleNamespace(total_secs=self.running_secs),
        )


def test_launch_refuses_a_job_the_credit_cannot_cover(tmp_path):
    api = _FakeApi()
    job = sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=5)
    with pytest.raises(BudgetExceeded):
        launch(api, _budget(tmp_path, credit=20), "sft", job, gpu="H200", gpus=1, poll_secs=0)
    assert api.started == []


def test_launch_settles_from_the_jobs_own_duration(tmp_path):
    budget = _budget(tmp_path, credit=150)
    job = sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=5)
    info = launch(_FakeApi(running_secs=1800), budget, "sft", job, gpu="H200", gpus=1, poll_secs=0)
    assert info.status.stage == "COMPLETED"
    assert budget.spent("huggingface") == pytest.approx(2.5)  # half an hour of one H200


def test_failed_job_still_settles_and_raises(tmp_path):
    budget = _budget(tmp_path, credit=150)
    api = _FakeApi(running_secs=360)
    api.inspect_job = lambda job_id: SimpleNamespace(
        status=SimpleNamespace(stage="ERROR", message="OOM"), durations=SimpleNamespace(total_secs=360)
    )
    with pytest.raises(RuntimeError, match="OOM"):
        launch(
            api,
            budget,
            "sft",
            sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=5),
            gpu="H200",
            gpus=1,
            poll_secs=0,
        )
    assert budget.spent("huggingface") == pytest.approx(0.5)


def test_connection_resets_are_retried_then_raised():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectError("Connection reset by peer")
        return "ok"

    assert with_retries(flaky, waits=(0, 0, 0)) == "ok" and len(calls) == 3
    with pytest.raises(httpx.ConnectError):
        with_retries(lambda: (_ for _ in ()).throw(httpx.ConnectError("reset")), waits=(0, 0))


def test_smoke_run_caps_steps():
    job = sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=0.5, max_steps=5)
    assert "--max_steps=5" in job["command"][-1] and job["timeout"] == "0.5h"
    assert "--max_steps" not in sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=5)["command"][-1]
