"""GSTR-3B pass rate on fresh seeds through Halo's own eval episode loop (the training rollout's parser and turns)."""

import time
from collections.abc import Sequence
from typing import Any

from gst_env.stats import wilson

from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results
from halo_gst.cycle_env import GstCycleEnvironment
from halo_gst.datasets import (
    TIER_ROWS,
    cycle_prompt_rows,
    gstr1_prompt_rows,
    import_prompt_rows,
    law_prompt_rows,
    prefile_prompt_rows,
    prompt_rows,
    recon_prompt_rows,
)
from halo_gst.env import GstFilingEnvironment
from halo_gst.gstr1_env import GstGstr1Environment
from halo_gst.import_env import GstImportEnvironment
from halo_gst.law_env import GstLawEnvironment
from halo_gst.prefile_env import GstPrefileEnvironment
from halo_gst.recon_env import GstReconEnvironment

METRIC = "GSTR-3B pass rate (all 13 fields exact, ₹1 tolerance)"


def parse_seeds(spec: str) -> range:
    lo, hi = spec.split(":")
    return range(int(lo), int(hi))


class _SeededClient:
    """Lays a sampling ``seed`` over every request, so each run is reproducible on vLLM."""

    def __init__(self, client: Any, seed: int):
        self._client = client
        self._seed = seed
        self.chat = self
        self.completions = self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def create(self, **request: Any) -> Any:
        return await self._client.chat.completions.create(**request, seed=self._seed)


def rate_with_intervals(passed: int, n: int, tasks: int) -> dict[str, Any]:
    """The pass rate of ``n`` episodes over ``tasks`` tasks. ``pass_ci95`` counts tasks, not episodes: a task's
    repeated runs are correlated, so it takes the worst case, runs that always agree; ``pass_ci95_episodes`` treats
    every episode as an independent draw."""
    rate = passed / n if n else 0.0
    return {
        "pass_rate": rate,
        "pass_ci95": list(wilson(rate * tasks, tasks)) if tasks else [0.0, 1.0],
        "pass_ci95_episodes": list(wilson(passed, n)) if n else [0.0, 1.0],
        "n": n,
    }


ENVIRONMENTS = ("gst_filing", "gst_cycle", "gst_prefile", "gst_import", "gst_gstr1", "gst_recon", "gst_law_qa")
# Law eval questions differ from train questions only in dates and amounts: reported, kept out of the headline mean.
IN_DISTRIBUTION = ("gst_law_qa",)
DEFAULT_SEEDS: dict[str, Sequence[int]] = {env: TIER_ROWS[env][1] for env in ENVIRONMENTS}
METRICS = {
    "gst_filing": METRIC,
    "gst_cycle": "GST monthly cycle pass rate (GSTR-1, IMS, GSTR-3B and client message all correct)",
    "gst_prefile": "Pre-filing review pass rate (every wrong GSTR-3B cell corrected, nothing right broken)",
    "gst_import": "GSTR-3B pass rate from portal JSON and Tally exports (every checked cell exact, Rs 1 tolerance)",
    "gst_gstr1": "GSTR-1 pass rate from the sales register (every table cell exact, Rs 1 tolerance, counts exact)",
    "gst_recon": "GSTR-2B reconciliation pass rate (every document status and IMS action, missing list and credit at risk)",
    "gst_law_qa": "GST law answer rate with the deciding provision cited (CGST/IGST Acts, CGST Rules, current text)",
}


def _batches(env: str, seeds: Sequence[int], max_turns: int | None) -> list[tuple[Any, list[dict[str, Any]]]]:
    """``(environment, examples)`` pairs: the cycle tier's two variants take different tool sets, so one each."""
    turns = {"max_turns": max_turns} if max_turns else {}
    if env == "gst_filing":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"], "difficulty": r["difficulty"]},
             "group": r["difficulty"], "id": r["seed"]}
            for r in prompt_rows(seeds)
        ]  # fmt: skip
        return [(GstFilingEnvironment(**turns), examples)]
    if env == "gst_cycle":
        batches = []
        for summary in (True, False):
            examples = [
                {"prompt": r["prompt"], "context": {"seed": r["seed"]},
                 "group": "client_summary" if summary else "no_summary", "id": r["seed"]}
                for r in cycle_prompt_rows(seeds)
                if r["client_summary"] is summary
            ]  # fmt: skip
            if examples:
                batches.append((GstCycleEnvironment(client_summary=summary, **turns), examples))
        return batches
    if env == "gst_prefile":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"]}, "group": "prefile", "id": r["seed"]}
            for r in prefile_prompt_rows(seeds)
        ]
        return [(GstPrefileEnvironment(**turns), examples)]
    if env == "gst_import":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"]}, "group": "import", "id": r["seed"]}
            for r in import_prompt_rows(seeds)
        ]
        return [(GstImportEnvironment(**turns), examples)]
    if env == "gst_gstr1":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"]}, "group": "gstr1", "id": r["seed"]}
            for r in gstr1_prompt_rows(seeds)
        ]
        return [(GstGstr1Environment(**turns), examples)]
    if env == "gst_recon":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"]}, "group": "recon", "id": r["seed"]}
            for r in recon_prompt_rows(seeds)
        ]
        return [(GstReconEnvironment(**turns), examples)]
    if env == "gst_law_qa":
        examples = [
            {"prompt": r["prompt"], "context": {"seed": r["seed"]}, "group": "law", "id": r["seed"]}
            for r in law_prompt_rows(seeds)
        ]
        return [(GstLawEnvironment(**turns), examples)]
    raise ValueError(f"env must be one of {ENVIRONMENTS}, got {env!r}")


def _episode(env: str, run: int, task: Any, sample: dict[str, Any]) -> dict[str, Any]:
    trajectory = sample.get("trajectory") or {}
    return {
        "env": env, "run": run, "task": task, "success": sample.get("success"), "reward": sample.get("reward"),
        "messages": trajectory.get("messages", []), "gst": (trajectory.get("info") or {}).get("gst") or {},
    }  # fmt: skip


async def evaluate(
    client: Any,
    *,
    model: str,
    seeds: Sequence[int],
    runs: int = 3,
    seed: int = 0,
    env: str = "gst_filing",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    max_turns: int | None = None,
    max_workers: int = 64,
    trajectories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``runs`` passes over every seed, sampling seeds ``seed``..``seed+runs-1``. A sample the driver lost (endpoint
    fault) counts as a failure and is reported under ``errors``. A ``trajectories`` list receives every episode:
    its tier, run, task id, verdict, reward, messages and the grader's ``gst`` record."""
    batches = _batches(env, seeds, max_turns)
    rollout = RolloutConfig(temperature=temperature, max_tokens=max_tokens, model_name=model, request_timeout=600.0)
    started = time.monotonic()
    samples: list[tuple[str, dict[str, Any]]] = []
    per_run = []
    for k in range(runs):
        run_samples = []
        for environment, examples in batches:
            results = await collect_results(
                environment, examples, _SeededClient(client, seed + k), rollout=rollout, max_workers=max_workers,
                collect_trajectories=True,
            )  # fmt: skip
            run_samples += [(r["group"], s) for r in results for s in r["samples"]]
            if trajectories is not None:
                trajectories += [_episode(env, k, r["id"], s) for r in results for s in r["samples"]]
        per_run.append(sum(bool(s["success"]) for _, s in run_samples) / max(1, len(run_samples)))
        samples += run_samples

    def gst_info(sample: dict[str, Any]) -> dict[str, Any]:
        return ((sample.get("trajectory") or {}).get("info") or {}).get("gst") or {}

    def summary(subset: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        passed = sum(bool(s["success"]) for _, s in subset)
        rewards = [s["reward"] or 0.0 for _, s in subset]
        tasks = len(subset) // runs
        return {**rate_with_intervals(passed, len(subset), tasks), "mean_reward": sum(rewards) / max(1, len(rewards))}

    n = sum(len(examples) for _, examples in batches)
    result = {
        "metric": METRICS[env],
        "env": env,
        "model": model,
        **summary(samples),
        "n": n,
        "runs": runs,
        "per_run_pass_rate": per_run,
        "by_difficulty": {d: summary([x for x in samples if x[0] == d]) for d in sorted({g for g, _ in samples})},
        "errors": sum(1 for _, s in samples if s.get("success") is None or "error" in s),
        "seeds": ([seeds.start, seeds.stop] if isinstance(seeds, range) else list(seeds)) if n else [],
        "sampling_seeds": list(range(seed, seed + runs)),
        "temperature": temperature,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    process = [gst_info(s)["process_score"] for _, s in samples if "process_score" in gst_info(s)]
    if process:
        result["mean_process_score"] = sum(process) / len(process)
    return result
