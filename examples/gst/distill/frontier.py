"""Score hosted frontier models on the seven GST tiers with the same evaluator as Qwen3-4B, with a hard token cap.

    export NEBIUS_API_KEY=...   # or OPENAI_PARTNER_API_KEY; see PROVIDERS
    python frontier.py nebius openai/gpt-oss-120b --limit 40 --cap-mtok 40
    python frontier.py openai gpt-5.4-mini --limit 40 --cap-mtok 20

Writes distill-out/frontier/<model>/<env>.json, <env>.trajectories.jsonl.gz and usage.json. The cap counts prompt +
completion tokens the API reports; the run stops (and keeps what finished) once a request would pass it.
"""

import argparse
import asyncio
import gzip
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "examples/gst"), str(REPO)]

from halo_gst.evaluate import DEFAULT_SEEDS, ENVIRONMENTS, evaluate  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_PARTNER_API_KEY"),
}


OPENAI_FIELDS = {"model", "messages", "tools", "tool_choice", "parallel_tool_calls", "max_tokens",
                 "max_completion_tokens", "temperature", "top_p", "seed", "n", "stop", "logprobs", "top_logprobs",
                 "reasoning_effort", "timeout"}


class CapReached(RuntimeError):
    pass


class Metered:
    """An AsyncOpenAI stand-in that counts tokens and refuses requests past the cap. OpenAI's reasoning models take
    max_completion_tokens and only their default temperature, so those requests are adapted."""

    def __init__(self, client: AsyncOpenAI, cap_tokens: int, openai: bool, openai_reasoning: bool):
        self._client, self.cap, self.openai, self.reasoning = client, cap_tokens, openai, openai_reasoning
        self._warned = False
        self.prompt_tokens = self.completion_tokens = self.cached_tokens = self.requests = 0
        self.chat = self.completions = self

    async def create(self, **request):
        if self.prompt_tokens + self.completion_tokens >= self.cap:
            raise CapReached(f"token cap {self.cap:,} reached")
        if self.openai:  # Halo's rollout adds vLLM-only sampling fields (top_k, min_p, ...) OpenAI refuses
            dropped = sorted(set(request) - OPENAI_FIELDS)
            if dropped and not self._warned:
                print(f"dropping fields OpenAI does not take: {dropped}", flush=True)
                self._warned = True
            request = {k: v for k, v in request.items() if k in OPENAI_FIELDS}
        if self.reasoning:
            request["max_completion_tokens"] = request.pop("max_tokens", None) or 4096
            request.pop("temperature", None)
            request.pop("seed", None)
        response = await self._client.chat.completions.create(**request)
        usage = response.usage
        if usage is not None:
            self.prompt_tokens += usage.prompt_tokens or 0
            self.completion_tokens += usage.completion_tokens or 0
            details = getattr(usage, "prompt_tokens_details", None)
            self.cached_tokens += (getattr(details, "cached_tokens", 0) or 0) if details else 0
        self.requests += 1
        return response

    def usage(self) -> dict:
        return {"requests": self.requests, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "cached_prompt_tokens": self.cached_tokens}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("model")
    p.add_argument("--envs", default=",".join(ENVIRONMENTS))
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--cap-mtok", type=float, required=True, help="hard cap, millions of prompt+completion tokens")
    p.add_argument("--max-workers", type=int, default=16)
    args = p.parse_args()
    base_url, key_var = PROVIDERS[args.provider]
    reasoning = args.provider == "openai" and args.model.startswith(("gpt-5", "gpt-6", "o3", "o4"))
    client = Metered(AsyncOpenAI(base_url=base_url, api_key=os.environ[key_var], max_retries=4),
                     int(args.cap_mtok * 1e6), args.provider == "openai", reasoning)
    out = Path("distill-out/frontier") / args.model.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    for env in args.envs.split(","):
        episodes: list[dict] = []
        try:
            result = await evaluate(
                client, model=args.model, seeds=list(DEFAULT_SEEDS[env])[: args.limit], env=env, runs=args.runs,
                max_workers=args.max_workers, trajectories=episodes,
            )
        except CapReached as exc:
            print(f"{env}: stopped, {exc}", flush=True)
            break
        capped = client.prompt_tokens + client.completion_tokens >= client.cap
        if capped:  # the evaluator books a refused request as a failed episode: this tier's score is not a score
            print(f"{env}: token cap reached mid-tier; not reported", flush=True)
            (out / "usage.json").write_text(json.dumps(client.usage(), indent=2))
            break
        result.update({"base_model": args.model, "provider": args.provider,
                       "temperature_note": "provider default (reasoning model)" if reasoning else "0.7"})
        (out / f"{env}.json").write_text(json.dumps(result, indent=2))
        with gzip.open(out / f"{env}.trajectories.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(e, default=str) + "\n" for e in episodes)
        (out / "usage.json").write_text(json.dumps(client.usage(), indent=2))
        print(f"{args.model} {env}: pass {result['pass_rate']:.3f} [{result['pass_ci95'][0]:.3f}, "
              f"{result['pass_ci95'][1]:.3f}] reward {result['mean_reward']:.3f} errors {result['errors']} "
              f"tokens {client.prompt_tokens + client.completion_tokens:,}", flush=True)
    (out / "usage.json").write_text(json.dumps(client.usage(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
