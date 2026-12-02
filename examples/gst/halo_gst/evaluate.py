"""GSTR-3B pass rate on fresh seeds through Halo's own eval episode loop (the training rollout's parser and turns)."""

import time
from typing import Any

from gst_env.stats import wilson

from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results
from halo_gst.datasets import prompt_rows
from halo_gst.env import GstFilingEnvironment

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


def _rate(passed: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(passed, n) if n else (0.0, 0.0)
    return {"pass_rate": passed / n if n else 0.0, "pass_ci95": [lo, hi], "n": n}


async def evaluate(
    client: Any,
    *,
    model: str,
    seeds: range | list[int],
    runs: int = 3,
    seed: int = 0,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    max_turns: int | None = None,
    max_workers: int = 64,
) -> dict[str, Any]:
    """``runs`` passes over every seed, sampling seeds ``seed``..``seed+runs-1``. A sample the driver lost (endpoint
    fault) counts as a failure and is reported under ``errors``."""
    env = GstFilingEnvironment(**({"max_turns": max_turns} if max_turns else {}))
    rows = prompt_rows(seeds)
    examples = [
        {
            "prompt": r["prompt"],
            "context": {"seed": r["seed"], "difficulty": r["difficulty"]},
            "group": r["difficulty"],
            "id": r["seed"],
        }
        for r in rows
    ]
    rollout = RolloutConfig(temperature=temperature, max_tokens=max_tokens, model_name=model, request_timeout=600.0)
    started = time.monotonic()
    samples: list[tuple[str, dict[str, Any]]] = []
    per_run = []
    for k in range(runs):
        results = await collect_results(
            env, examples, _SeededClient(client, seed + k), rollout=rollout, max_workers=max_workers
        )
        run_samples = [(r["group"], s) for r in results for s in r["samples"]]
        per_run.append(sum(bool(s["success"]) for _, s in run_samples) / max(1, len(run_samples)))
        samples += run_samples

    def summary(subset: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        passed = sum(bool(s["success"]) for _, s in subset)
        rewards = [s["reward"] or 0.0 for _, s in subset]
        return {**_rate(passed, len(subset)), "mean_reward": sum(rewards) / max(1, len(rewards))}

    overall = summary(samples)
    return {
        "metric": METRIC,
        "model": model,
        **overall,
        "n": len(rows),
        "runs": runs,
        "per_run_pass_rate": per_run,
        "by_difficulty": {d: summary([x for x in samples if x[0] == d]) for d in sorted({g for g, _ in samples})},
        "errors": sum(1 for _, s in samples if s.get("success") is None or "error" in s),
        "seeds": [min(seeds), max(seeds) + 1] if len(rows) else [],
        "sampling_seeds": list(range(seed, seed + runs)),
        "temperature": temperature,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
