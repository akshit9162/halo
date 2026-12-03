"""eval_gst: Halo's eval episode loop over fresh seeds, scored as a pass rate with a Wilson interval."""

import ast
import asyncio
import gzip
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from gst_env.cycle import generate_cycle_task
from gst_env.expert import Expert
from gst_env.generator import generate_task
from gst_env.solver import solve
from gst_env.stats import wilson
from halo_gst.datasets import TIER_ROWS, cycle_client_summary, difficulty_for
from halo_gst.evaluate import DEFAULT_SEEDS, ENVIRONMENTS, evaluate, parse_seeds, rate_with_intervals
from halo_gst.gstr1_env import generate_gstr1_task, golden_gstr1
from halo_gst.import_env import generate_import_task, golden_return
from halo_gst.law_env import generate_law_task, law_row
from halo_gst.prefile_env import generate_prefile_task, golden_corrections
from halo_gst.recon_env import generate_recon_task, golden_reconciliation
from halo_gst.serving import SERVED_ADAPTER, serve_command

GST = Path(__file__).resolve().parents[1]
_GSTIN = re.compile(r"filing GSTR-3B for (\S+)")


class ScriptedClient:
    """An OpenAI-compatible client whose policy files ``answer(task)`` on its first turn."""

    def __init__(self, answer, seeds):
        self.answer = answer
        self.tasks = {}
        for seed in seeds:
            task = generate_task(seed, difficulty_for(seed))
            self.tasks[task.filer_gstin] = task
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append(request)
        user = next(m for m in request["messages"] if m["role"] == "user")
        task = self.tasks[_GSTIN.search(user["content"]).group(1)]
        call = {
            "id": "call_0",
            "type": "function",
            "function": {"name": "submit_return", "arguments": json.dumps({"gstr3b": self.answer(task)})},
        }
        body = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                }
            ],
            "usage": {"completion_tokens": 10, "prompt_tokens": 100},
        }
        return SimpleNamespace(choices=body["choices"], model_dump=lambda: body)


def _zeros(task):
    heads = {"igst": 0, "cgst": 0, "sgst": 0}
    return {
        "outward_taxable_value": 0,
        "nil_exempt_value": 0,
        "outward_tax": heads,
        "rcm_tax": heads,
        "itc_available": heads,
        "blocked_itc": 0,
        "total_cash_payable": 0,
    }


def _run(answer, seeds, runs=2, seed=0):
    client = ScriptedClient(answer, seeds)
    out = asyncio.run(evaluate(client, model="scripted", seeds=seeds, runs=runs, seed=seed))
    return out, client


def test_default_seeds_are_each_tiers_eval_split():
    assert {env: TIER_ROWS[env][1] for env in ENVIRONMENTS} == DEFAULT_SEEDS


def test_parse_seeds():
    assert list(parse_seeds("1000000:1000003")) == [1000000, 1000001, 1000002]


def test_eval_scripted_policy():
    seeds = range(1_000_000, 1_000_020)
    out, _ = _run(solve, seeds)
    assert out["pass_rate"] == 1.0
    assert out["n"] == 20 and out["runs"] == 2
    assert out["pass_ci95"][0] > 0.8
    assert set(out["by_difficulty"]) == {"easy", "medium", "hard"}
    assert out["metric"] == "GSTR-3B pass rate (all 13 fields exact, ₹1 tolerance)"


def test_eval_zero_policy_fails_hard_split():
    seeds = [s for s in range(1_000_000, 1_000_040) if difficulty_for(s) == "hard"]
    out, _ = _run(_zeros, seeds)
    assert out["pass_rate"] == 0.0
    assert out["by_difficulty"]["hard"]["pass_rate"] == 0.0


def test_eval_sends_sampling_seed_per_run():
    _, client = _run(solve, range(1_000_000, 1_000_002), runs=2, seed=7)
    assert sorted({r["seed"] for r in client.requests}) == [7, 8]


@pytest.mark.parametrize("path", ["halo_gst/evaluate.py", "eval_gst.py"])
def test_eval_runs_without_network_extras(path):
    """The judges' rerun installs nothing: only the stdlib, the vendored package, Halo and the image's packages."""
    allowed = {"halo", "halo_gst", "gst_env", "openai", "httpx", "vllm", "huggingface_hub", "__future__"}
    tree = ast.parse((GST / path).read_text())
    roots = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and (not isinstance(node, ast.ImportFrom) or node.level == 0)
        for alias in node.names
    }
    assert roots - allowed - set(sys.stdlib_module_names) == set()


class ReplayClient:
    """Replays a scripted episode per client turn by turn: the n-th request gets the n-th call."""

    def __init__(self, logs, key=lambda prompt: re.search(r"client (\S+) \(", prompt).group(1)):
        self.logs = logs  # key of the user prompt (the client GSTIN by default) -> [{"name", "args"}]
        self.key = key
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        user = next(m for m in request["messages"] if m["role"] == "user")
        n = sum(1 for m in request["messages"] if m["role"] == "assistant")
        entry = self.logs[self.key(user["content"])][n]
        call = {
            "id": f"c{n}",
            "type": "function",
            "function": {"name": entry["name"], "arguments": json.dumps(entry["args"] or {})},
        }
        body = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                }
            ],
            "usage": {"completion_tokens": 10},
        }
        return SimpleNamespace(choices=body["choices"], model_dump=lambda: body)


def _expert_cycle_logs(seeds):
    logs = {}
    for seed in seeds:
        task = generate_cycle_task(seed)
        logs[task.filer_gstin] = Expert(task, cycle_client_summary(seed)).run().log
    return logs


def test_eval_cycle_tier_with_expert_policy():
    seeds = range(1_100_000, 1_100_006)
    client = ReplayClient(_expert_cycle_logs(seeds))
    out = asyncio.run(evaluate(client, model="expert", seeds=seeds, runs=1, env="gst_cycle"))
    assert out["pass_rate"] == 1.0
    assert out["env"] == "gst_cycle"
    assert set(out["by_difficulty"]) == {"client_summary", "no_summary"}
    assert out["mean_process_score"] == 1.0


def test_eval_prefile_tier_with_golden_reviewer():
    seeds = range(1_200_000, 1_200_006)
    logs = {}
    for seed in seeds:
        task = generate_prefile_task(seed)
        logs[task.books.gstin] = [
            {"name": "get_draft", "args": {}},
            {"name": "submit_review", "args": {"corrections": golden_corrections(task)}},
        ]
    out = asyncio.run(evaluate(ReplayClient(logs), model="golden", seeds=seeds, runs=1, env="gst_prefile"))
    assert out["pass_rate"] == 1.0 and out["env"] == "gst_prefile" and out["n"] == 6
    lazy = {gstin: [{"name": "submit_review", "args": {"corrections": []}}] for gstin in logs}
    out = asyncio.run(evaluate(ReplayClient(lazy), model="lazy", seeds=seeds, runs=1, env="gst_prefile"))
    assert out["pass_rate"] == 0.0 and out["mean_reward"] == 0.0


def test_eval_import_tier_with_golden_filer():
    seeds = range(1_300_000, 1_300_004)
    logs = {}
    for seed in seeds:
        task = generate_import_task(seed)
        logs[task.books.gstin] = [
            {"name": "list_files", "args": {}},
            {"name": "submit_gstr3b", "args": {"gstr3b": golden_return(task)}},
        ]
    out = asyncio.run(evaluate(ReplayClient(logs), model="golden", seeds=seeds, runs=1, env="gst_import"))
    assert out["pass_rate"] == 1.0 and out["env"] == "gst_import"


def test_eval_gstr1_tier_with_golden_preparer():
    seeds = range(1_400_000, 1_400_004)
    logs, lazy = {}, {}
    for seed in seeds:
        task = generate_gstr1_task(seed)
        logs[task.gstin] = [
            {"name": "get_sales_register", "args": {}},
            {"name": "submit_gstr1", "args": {"gstr1": golden_gstr1(task)}},
        ]
        lazy[task.gstin] = [{"name": "submit_gstr1", "args": {"gstr1": {"gstin": task.gstin}}}]
    out = asyncio.run(evaluate(ReplayClient(logs), model="golden", seeds=seeds, runs=1, env="gst_gstr1"))
    assert out["pass_rate"] == 1.0 and out["env"] == "gst_gstr1" and out["n"] == 4
    out = asyncio.run(evaluate(ReplayClient(lazy), model="lazy", seeds=seeds, runs=1, env="gst_gstr1"))
    assert out["pass_rate"] == 0.0 and out["mean_reward"] == 0.0


def test_eval_recon_tier_with_golden_reviewer():
    seeds = range(1_500_000, 1_500_004)
    logs, lazy = {}, {}
    for seed in seeds:
        task = generate_recon_task(seed)
        gold = golden_reconciliation(task)
        logs[task.books.gstin] = [{"name": "submit_reconciliation", "args": gold}]
        accept_all = [{**d, "status": "matched", "ims_action": "accept"} for d in gold["documents"]]
        lazy[task.books.gstin] = [
            {
                "name": "submit_reconciliation",
                "args": {"documents": accept_all, "missing_in_gstr2b": [], "itc_at_risk": 0},
            }
        ]
    out = asyncio.run(evaluate(ReplayClient(logs), model="golden", seeds=seeds, runs=1, env="gst_recon"))
    assert out["pass_rate"] == 1.0 and out["env"] == "gst_recon" and out["n"] == 4
    out = asyncio.run(evaluate(ReplayClient(lazy), model="lazy", seeds=seeds, runs=1, env="gst_recon"))
    assert out["pass_rate"] < 1.0


def test_eval_law_tier_with_golden_answerer():
    seeds = range(1_600_000, 1_600_004)
    logs = {}
    for seed in seeds:
        task = generate_law_task(seed)
        logs[law_row(seed)["prompt"]] = [
            {"name": "submit_answer", "args": {"answer": task.answer, "citations": task.citations[:1]}}
        ]
    client = ReplayClient(logs, key=lambda prompt: prompt)
    out = asyncio.run(evaluate(client, model="golden", seeds=seeds, runs=1, env="gst_law_qa"))
    assert out["pass_rate"] == 1.0 and out["env"] == "gst_law_qa" and out["n"] == 4


def _eval_script():
    spec = importlib.util.spec_from_file_location("eval_gst", Path(__file__).resolve().parents[1] / "eval_gst.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_check_sends_the_servers_key(monkeypatch):
    eval_gst, seen = _eval_script(), []
    monkeypatch.setenv("OPENAI_API_KEY", "k3y")

    def get(url, **kwargs):
        seen.append(kwargs.get("headers", {}).get("Authorization"))
        return SimpleNamespace(status_code=200 if seen[-1] == "Bearer k3y" else 401)

    monkeypatch.setattr(eval_gst.httpx, "get", get)
    eval_gst._wait_ready("http://rollout:8000/v1", timeout=1)
    assert seen == ["Bearer k3y"]


def test_a_refused_key_fails_at_once_instead_of_waiting_out_the_timeout(monkeypatch):
    eval_gst = _eval_script()
    monkeypatch.setattr(eval_gst.httpx, "get", lambda url, **kwargs: SimpleNamespace(status_code=401))
    monkeypatch.setattr(eval_gst.time, "sleep", lambda s: pytest.fail("waited on a 401"))
    with pytest.raises(SystemExit, match="401"):
        eval_gst._wait_ready("http://rollout:8000/v1", timeout=600)


def test_env_all_scores_every_tier_on_one_server_and_summarizes(monkeypatch, tmp_path):
    eval_gst, scored = _eval_script(), []
    rates = {env: i / 10 for i, env in enumerate(ENVIRONMENTS)}

    async def fake_evaluate(client, *, model, seeds, env, **kwargs):
        scored.append((env, seeds))
        return {"env": env, "pass_rate": rates[env], "pass_ci95": [0, 1], "mean_reward": 2 * rates[env],
                "n": len(seeds), "runs": 3, "errors": 0, "wall_seconds": 1.0}  # fmt: skip

    monkeypatch.setattr(eval_gst, "evaluate", fake_evaluate)
    monkeypatch.setattr(eval_gst, "_wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_gst.py", "--model", "m", "--env", "all", "--base_url", "http://x/v1", "--out", str(tmp_path)],
    )
    eval_gst.main()
    assert scored == [(env, DEFAULT_SEEDS[env]) for env in ENVIRONMENTS]
    for env in ENVIRONMENTS:
        assert json.loads((tmp_path / f"{env}.json").read_text())["pass_rate"] == rates[env]
    summary = json.loads((tmp_path / "summary.json").read_text())
    headline = [env for env in ENVIRONMENTS if env != "gst_law_qa"]  # law eval items are near duplicates of train
    assert summary["tiers"] == list(ENVIRONMENTS)
    assert summary["headline_tiers"] == headline
    assert summary["mean_pass_rate"] == pytest.approx(sum(rates[env] for env in headline) / len(headline))
    assert summary["mean_reward"] == pytest.approx(2 * sum(rates[env] for env in headline) / len(headline))
    assert summary["pass_rate"] == {env: rates[env] for env in ENVIRONMENTS}


def test_evaluate_hands_back_every_episode_when_asked():
    seeds = range(1_600_000, 1_600_002)
    logs = {}
    for seed in seeds:
        task = generate_law_task(seed)
        logs[law_row(seed)["prompt"]] = [
            {"name": "submit_answer", "args": {"answer": task.answer, "citations": task.citations[:1]}}
        ]
    episodes = []
    out = asyncio.run(
        evaluate(ReplayClient(logs, key=lambda p: p), model="g", seeds=seeds, runs=2, env="gst_law_qa",
                 trajectories=episodes)
    )  # fmt: skip
    assert out["pass_rate"] == 1.0 and "trajectories" not in out
    assert sorted((e["run"], e["task"]) for e in episodes) == [(r, s) for r in (0, 1) for s in seeds]
    first = episodes[0]
    assert first["env"] == "gst_law_qa" and first["success"] is True and first["reward"] == 1.0
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant", "tool"]
    assert first["gst"]["passed"] is True and "fields" in first["gst"]


def test_save_trajectories_writes_gzipped_jsonl_beside_each_result(monkeypatch, tmp_path):
    eval_gst = _eval_script()

    async def fake_evaluate(client, *, env, trajectories=None, **kwargs):
        trajectories.append({"env": env, "run": 0, "task": 1, "messages": [{"role": "user", "content": "hi"}]})
        return {"env": env, "pass_rate": 0.5, "pass_ci95": [0, 1], "mean_reward": 0.5, "n": 1, "runs": 1,
                "errors": 0, "wall_seconds": 1.0}  # fmt: skip

    monkeypatch.setattr(eval_gst, "evaluate", fake_evaluate)
    monkeypatch.setattr(eval_gst, "_wait_ready", lambda *a, **k: None)
    out = tmp_path / "law.json"
    monkeypatch.setattr(
        sys, "argv",
        ["eval_gst.py", "--model", "m", "--env", "gst_law_qa", "--base_url", "http://x/v1", "--out", str(out),
         "--save_trajectories"],
    )  # fmt: skip
    eval_gst.main()
    with gzip.open(tmp_path / "law.trajectories.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert rows == [{"env": "gst_law_qa", "run": 0, "task": 1, "messages": [{"role": "user", "content": "hi"}]}]


def test_limit_takes_the_first_tasks_of_each_tiers_own_eval_split(monkeypatch, tmp_path):
    eval_gst, scored = _eval_script(), {}

    async def fake_evaluate(client, *, env, seeds, **kwargs):
        scored[env] = list(seeds)
        return {"env": env, "pass_rate": 0.0, "pass_ci95": [0, 1], "mean_reward": 0.0, "n": len(seeds), "runs": 1,
                "errors": 0, "wall_seconds": 1.0}  # fmt: skip

    monkeypatch.setattr(eval_gst, "evaluate", fake_evaluate)
    monkeypatch.setattr(eval_gst, "_wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(
        sys, "argv",
        ["eval_gst.py", "--model", "m", "--env", "all", "--limit", "2", "--base_url", "http://x/v1", "--out",
         str(tmp_path)],
    )  # fmt: skip
    eval_gst.main()
    assert scored == {env: list(DEFAULT_SEEDS[env])[:2] for env in ENVIRONMENTS}


def test_interval_counts_tasks_not_repeated_runs():
    # 30 episodes are 10 tasks x 3 runs: their runs agree, so the evidence is 10 tasks, not 30 draws
    rate = rate_with_intervals(passed=15, n=30, tasks=10)
    assert rate["pass_rate"] == 0.5
    assert rate["pass_ci95"] == list(wilson(5, 10))
    assert rate["pass_ci95_episodes"] == list(wilson(15, 30))
    assert rate["pass_ci95"][1] - rate["pass_ci95"][0] > rate["pass_ci95_episodes"][1] - rate["pass_ci95_episodes"][0]


def test_serve_command_serves_the_adapter_under_the_name_the_eval_asks_for():
    cmd = serve_command("Qwen/Qwen3-4B-Instruct-2507", "me/gst-sft", port=8123)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"]
    assert cmd[cmd.index("--port") + 1] == "8123"
    assert "hermes" in cmd and cmd[cmd.index("--lora-modules") + 1] == f"{SERVED_ADAPTER}=me/gst-sft"
    assert "--lora-modules" not in serve_command("Qwen/Qwen3-4B-Instruct-2507", None)


def test_print_serve_command_prints_the_line_the_server_container_runs(monkeypatch, capsys):
    eval_gst = _eval_script()
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_gst.py", "--model", "Qwen/Qwen3-4B-Instruct-2507", "--adapter", "me/a", "--print_serve_command"],
    )
    eval_gst.main()
    assert capsys.readouterr().out.strip() == shlex.join(serve_command("Qwen/Qwen3-4B-Instruct-2507", "me/a"))


def test_without_a_server_the_eval_says_how_to_start_one(monkeypatch):
    eval_gst = _eval_script()
    monkeypatch.setattr(sys, "argv", ["eval_gst.py", "--model", "m", "--out", "/tmp/x"])
    with pytest.raises(SystemExit, match="eval.sh"):
        eval_gst.main()


def test_eval_asks_the_server_for_the_adapter_by_its_served_name(monkeypatch, tmp_path):
    eval_gst, asked = _eval_script(), []

    async def fake_evaluate(client, *, model, seeds, env, **kwargs):
        asked.append(model)
        return {"env": env, "pass_rate": 0.0, "pass_ci95": [0, 1], "mean_reward": 0.0, "n": 1, "runs": 1,
                "errors": 0, "wall_seconds": 1.0}  # fmt: skip

    monkeypatch.setattr(eval_gst, "evaluate", fake_evaluate)
    monkeypatch.setattr(eval_gst, "_wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["eval_gst.py", "--model", "m", "--adapter", "me/a", "--base_url", "http://x/v1",
                                      "--env", "gst_recon", "--out", str(tmp_path / "r.json")])  # fmt: skip
    eval_gst.main()
    assert asked == [SERVED_ADAPTER]
    assert json.loads((tmp_path / "r.json").read_text())["adapter"] == "me/a"


def _fake_docker(tmp_path, eval_exit=0):
    log = tmp_path / "docker.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> {log}\n'
        'case "$*" in\n'
        '  *--print_serve_command*) echo "vllm serve m --port 8000";;\n'
        f"  *--base_url*) exit {eval_exit};;\n"
        "esac\n"
    )
    (bin_dir / "docker").chmod(0o755)
    return bin_dir, log


@pytest.mark.parametrize("eval_exit", [0, 3])
def test_eval_sh_serves_scores_and_always_removes_the_server(tmp_path, eval_exit):
    bin_dir, log = _fake_docker(tmp_path, eval_exit)
    script = Path(__file__).resolve().parents[1] / "eval.sh"
    done = subprocess.run(
        ["bash", str(script), str(tmp_path / "out"), "--model", "m", "--limit", "2"],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == eval_exit
    calls = log.read_text().splitlines()
    assert "--print_serve_command" in calls[0] and "halo:hopper" in calls[0]
    assert (
        calls[1].startswith("run -d")
        and "halo:vllm-0.32.0" in calls[1]
        and "exec vllm serve m --port 8000" in calls[1]
    )
    assert "--base_url http://localhost:8000/v1" in calls[2] and "--limit 2" in calls[2] and "--env all" in calls[2]
    assert calls[3].startswith("rm -f")


def test_vllm_server_url_names_the_server_when_no_base_url_is_given(monkeypatch, tmp_path):
    eval_gst, ready = _eval_script(), []

    async def fake_evaluate(client, *, model, seeds, env, **kwargs):
        return {"env": env, "pass_rate": 0.0, "pass_ci95": [0, 1], "mean_reward": 0.0, "n": 1, "runs": 1,
                "errors": 0, "wall_seconds": 1.0}  # fmt: skip

    monkeypatch.setattr(eval_gst, "evaluate", fake_evaluate)
    monkeypatch.setattr(eval_gst, "_wait_ready", lambda url, timeout: ready.append(url))
    monkeypatch.setenv("VLLM_SERVER_URL", "http://rollout:8000/")  # Halo's form: the server root
    monkeypatch.setattr(
        sys, "argv", ["eval_gst.py", "--model", "m", "--env", "gst_recon", "--out", str(tmp_path / "r")]
    )
    eval_gst.main()
    assert ready == ["http://rollout:8000/v1"]
