"""Hugging Face Jobs launcher: each job is built from one recipe, mounts this checkout's code at a pinned revision,
reserves its worst case against the HF credit before it starts and settles from the job's own clock."""

import shlex
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from halo_gst.budget import Budget, BudgetExceeded
from halo_gst.datasets import SFT_REPOS
from halo_gst.hf_jobs import (
    CODE_MOUNT,
    HALO_IMAGE,
    VLLM_IMAGE,
    eval_jobs,
    grpo_jobs,
    launch,
    launch_pair,
    merge_job,
    sft_job,
    with_retries,
)
from halo_gst.serving import serve_command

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


def test_sft_job_puts_the_final_adapter_at_the_repo_root():
    script = sft_job("r.yaml", code_revision="x", out_repo="me/o", hours=5)["command"][-1]
    assert "ls -d /workspace/out/checkpoint-* | sort -V | tail -1" in script
    assert script.index("hf upload me/o /workspace/out .") < script.index('hf upload me/o "$last" .')


def test_eval_jobs_share_a_network_and_a_key():
    server, client = eval_jobs(
        model="Qwen/Qwen3-4B-Instruct-2507", adapter="me/gst-sft", envs=("gst_cycle", "gst_law_qa"), runs=3,
        code_revision="abc", owner="me", hours=1.5, group="gst-eval-1", api_key="k3y", result_name="base",
    )  # fmt: skip
    assert server["network_group"] == client["network_group"] == "gst-eval-1"
    assert server["network_aliases"] == ["rollout"] and server["image"] == VLLM_IMAGE and server["flavor"] == "h200"
    assert client["image"] == HALO_IMAGE and client["flavor"] == "a100-large"  # HF places no CPU flavor beside an H200
    assert server["timeout"] == client["timeout"] == "1.5h"
    s, c = server["command"][-1], client["command"][-1]
    assert "vllm serve Qwen/Qwen3-4B-Instruct-2507" in s and "--tool-call-parser hermes" in s
    assert '--api-key "$OPENAI_API_KEY"' in s and "--lora-modules gst=me/gst-sft" in s
    assert server["secrets"]["OPENAI_API_KEY"] == client["secrets"]["OPENAI_API_KEY"] == "k3y"
    assert "python examples/gst/eval_gst.py" in c and "--model Qwen/Qwen3-4B-Instruct-2507 --adapter me/gst-sft" in c
    assert "--base_url http://${HF_NETWORK_GROUP_PREFIX}rollout:8000/v1" in c
    assert "--env gst_cycle" in c and "--env gst_law_qa" in c and "--runs 3" in c
    for env in ("gst_cycle", "gst_law_qa"):
        assert (
            f"hf upload me/gst-eval-results /workspace/{env}.json base/{env}.json --repo-type dataset --private" in c
        )
        assert (  # the episodes, for White Circle's policy checks and the writeup
            f"hf upload me/gst-eval-results /workspace/{env}.trajectories.jsonl.gz "
            f"base/{env}.trajectories.jsonl.gz --repo-type dataset --private" in c
        )
    assert c.count("--save_trajectories") == 2
    base_server, base_client = eval_jobs(
        model="Qwen/Qwen3-4B-Instruct-2507", adapter=None, envs=("gst_filing",), runs=1,
        code_revision="abc", owner="me", hours=1, group="g", api_key="k", result_name="r",
    )  # fmt: skip
    assert "--lora-modules" not in base_server["command"][-1]
    assert shlex.join(serve_command("Qwen/Qwen3-4B-Instruct-2507", None)) in base_server["command"][-1]
    assert "--model Qwen/Qwen3-4B-Instruct-2507" in base_client["command"][-1]


class _PairApi(_FakeApi):
    def __init__(self, client_stage="COMPLETED"):
        super().__init__()
        self.client_stage, self.cancelled = client_stage, []

    def run_job(self, **spec):
        self.started.append(spec)
        return SimpleNamespace(id=f"job{len(self.started)}", url="u")

    def inspect_job(self, job_id):
        self.polls = getattr(self, "polls", 0) + 1
        assert self.polls < 20, "the server job was never cancelled"
        stage = self.client_stage if job_id == "job2" else ("CANCELED" if job_id in self.cancelled else "RUNNING")
        return SimpleNamespace(
            status=SimpleNamespace(stage=stage, message="boom"), durations=SimpleNamespace(total_secs=1800)
        )

    def cancel_job(self, job_id):
        self.cancelled.append(job_id)


def _pair_budget(tmp_path):
    cfg = tmp_path / "budget.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"platforms": {"huggingface": {"credit_usd": 150, "rates_usd_per_hour": {"H200": 5.0, "A100": 2.5}}}}
        )
    )
    return Budget(cfg, tmp_path / "ledger.jsonl")


@pytest.mark.parametrize("stage", ["COMPLETED", "ERROR"])
def test_pair_stops_the_server_when_the_client_ends_and_settles_both(tmp_path, stage):
    api, budget = _PairApi(client_stage=stage), _pair_budget(tmp_path)
    server, client = eval_jobs(
        model="Qwen/Qwen3-4B-Instruct-2507",
        adapter=None,
        envs=("gst_filing",),
        runs=1,
        code_revision="a",
        owner="me",
        hours=1,
        group="g",
        api_key="k",
        result_name="r",
    )
    run = lambda: launch_pair(api, budget, "eval", server, client, client_gpu="A100", poll_secs=0)  # noqa: E731
    if stage == "COMPLETED":
        run()
    else:
        with pytest.raises(RuntimeError, match="boom"):
            run()
    assert api.cancelled == ["job1"]
    assert budget.spent("huggingface") == pytest.approx(0.5 * 5.0 + 0.5 * 2.5, abs=0.01)  # costs are kept to the cent


class _RefusedClientApi(_PairApi):
    """HF refuses the client job; the server, cancelled while scheduling, reports no duration."""

    def run_job(self, **spec):
        if self.started:
            raise RuntimeError("Flavor 'a100-large' is not available where network group 'g' already runs")
        return super().run_job(**spec)

    def inspect_job(self, job_id):
        created = datetime.now(UTC) - timedelta(minutes=6)
        return SimpleNamespace(
            status=SimpleNamespace(stage="CANCELED", message=None), durations=None, created_at=created
        )


def test_refused_client_cancels_the_server_and_books_only_the_time_it_existed(tmp_path):
    api, budget = _RefusedClientApi(), _pair_budget(tmp_path)
    server, client = eval_jobs(
        model="Qwen/Qwen3-4B-Instruct-2507", adapter=None, envs=("gst_filing",), runs=1,
        code_revision="a", owner="me", hours=3, group="g", api_key="k", result_name="r",
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="not available"):
        launch_pair(api, budget, "eval", server, client, client_gpu="A100", poll_secs=0)
    assert api.cancelled == ["job1"]
    assert budget.spent("huggingface") == pytest.approx(0.1 * 5.0, abs=0.02)  # six minutes of H200, no client
    assert budget.remaining("huggingface") == pytest.approx(150 - 0.5, abs=0.02)  # no reservation left held


GRPO_RECIPE = HERE / "recipes" / "qwen3-4b-grpo.yaml"


def test_grpo_recipe_trains_every_tier_from_the_sft_model():
    cfg = yaml.safe_load(GRPO_RECIPE.read_text())
    assert cfg.get("test_size") is None  # Halo takes a proportion in (0, 1); unset keeps the prompts' train-only split
    assert cfg["model_name_or_path"] == "akshitgupta9162/gst-qwen3-4b-sft-merged"
    assert cfg["environment_type"] == "gst_mixed" and cfg["max_turns"] == 40
    assert cfg["dataset"] == ["akshitgupta9162/gst-mixed-prompts@train"]
    assert cfg["context_fields"] == ["seed", "tier", "client_summary"]
    assert cfg["rewards"] == [{"source": "environment"}]
    assert cfg["report_to"] == "none" and cfg["save_completions"] is True


def test_grpo_recipe_trains_one_trimmed_episode_per_forward():
    # Four episodes per forward padded to ~28k tokens with a full-vocab logits plane OOMed an H200 (139 GiB).
    cfg = yaml.safe_load(GRPO_RECIPE.read_text())
    assert cfg["per_device_train_batch_size"] == 1  # rows trimmed to their own span, no padded mask
    assert cfg["use_chunked_grpo_logprobs"] is True  # no [rows, tokens, 151936] logits plane
    episodes = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    assert episodes == 32 and episodes % cfg["num_generations"] == 0
    # One row per assistant turn re-forwards the whole history ~20 times an episode: 15 min a step in the smoke run.
    assert cfg["train_on_sampled_tokens"] is False  # one re-rendered row per episode
    assert not cfg.get("enable_prefetch")  # prefetch's staleness needs the IS correction the single row turns off


def test_merge_job_folds_the_adapter_and_uploads_a_full_model():
    job = merge_job(adapter_repo="me/sft", out_repo="me/sft-merged", code_revision="r", hours=1)
    assert job["image"] == HALO_IMAGE and job["flavor"] == "cpu-upgrade"
    s = job["command"][-1]
    assert "hf download me/sft --local-dir /workspace/adapter" in s
    download = shlex.split(next(line for line in s.splitlines() if line.startswith("hf download")))
    takes_value = {"--local-dir", "--exclude", "--include"}
    positional = [
        t for i, t in enumerate(download[2:], 2) if not t.startswith("-") and download[i - 1] not in takes_value
    ]
    assert positional == ["me/sft"], (
        f"hf download would fetch {positional[1:]} as file names"
    )  # it then ignores --exclude
    assert {"checkpoint-*/*", "log/*"} <= {download[i + 1] for i, t in enumerate(download) if t == "--exclude"}
    assert "python scripts/after_training/merge_peft_adapters.py --adapter_dir /workspace/adapter" in s
    assert "--output_dir /workspace/merged" in s and "hf upload me/sft-merged /workspace/merged . --private" in s


def test_grpo_jobs_serve_the_trained_model_and_sync_over_nccl():
    server, trainer = grpo_jobs(
        recipe="examples/gst/recipes/qwen3-4b-grpo.yaml", model="me/gst-qwen3-4b-sft-merged", out_repo="me/grpo",
        code_revision="r", owner="me", hours=2, group="g", max_steps=100,
    )  # fmt: skip
    assert server["network_group"] == trainer["network_group"] == "g" and server["network_aliases"] == ["rollout"]
    assert server["image"] == VLLM_IMAGE and trainer["image"] == HALO_IMAGE
    assert server["flavor"] == trainer["flavor"] == "h200"
    s, t = server["command"][-1], trainer["command"][-1]
    for flag in (
        "vllm serve me/gst-qwen3-4b-sft-merged",
        '--weight-transfer-config \'{"backend": "nccl"}\'',
        "--return-tokens-as-token-ids",
        "--logprobs-mode processed_logprobs",
        "--tool-call-parser hermes",
    ):
        assert flag in s, flag
    assert server["env"]["VLLM_SERVER_DEV_MODE"] == "1"
    for env in (server["env"], trainer["env"]):
        assert env["NCCL_NET"] == "Socket" and env["NCCL_IB_DISABLE"] == "1"
    assert "python examples/gst/train_gst.py examples/gst/recipes/qwen3-4b-grpo.yaml" in t
    assert "--rollout_server_url=http://${HF_NETWORK_GROUP_PREFIX}rollout:8000" in t
    assert "--model_name_or_path=me/gst-qwen3-4b-sft-merged" in t and "--max_steps=100" in t
    assert "trap finish EXIT" in t and "hf upload me/grpo /workspace/out . --private" in t
    assert "while sleep 1200" in t  # a run killed at its hard timeout still leaves its checkpoints
    assert 'hf upload me/grpo "$last" .' in t  # the final adapter at the root, where vLLM loads it


def test_polling_outlasts_a_long_outage_so_the_server_is_still_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr("halo_gst.hf_jobs.time.sleep", lambda s: None)
    api, budget = _PairApi(), _pair_budget(tmp_path)
    outage = iter(range(12))  # more failures than with_retries' default tolerance
    real_inspect = api.inspect_job

    def inspect_job(job_id):
        if next(outage, None) is not None:
            raise httpx.ConnectError("Connection reset by peer")
        return real_inspect(job_id)

    api.inspect_job = inspect_job
    server, client = eval_jobs(
        model="Qwen/Qwen3-4B-Instruct-2507", adapter=None, envs=("gst_filing",), runs=1,
        code_revision="a", owner="me", hours=1, group="g", api_key="k", result_name="r",
    )  # fmt: skip
    launch_pair(api, budget, "eval", server, client, client_gpu="A100", poll_secs=0)
    assert api.cancelled == ["job1"]
