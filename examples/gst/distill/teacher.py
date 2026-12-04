"""Teacher episodes for distillation: a hosted model plays training-pool tasks with an instruction to show its
arithmetic in the visible message, and the evaluator grades each episode. Only passing episodes become SFT rows
(see teacher_rows.py). Eval seeds are never used: every seed comes from the tier's training pool, past the range
the scripted-expert SFT data already covers.

    python teacher.py nebius moonshotai/Kimi-K3 --envs gst_filing,gst_prefile --per-tier 20 --cap-mtok 3 --tag pilot
"""

import argparse
import asyncio
import gzip
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "examples/gst"), str(REPO), str(Path(__file__).parent)]

from frontier import PROVIDERS, CapReached, Metered  # noqa: E402
from halo_gst.evaluate import evaluate  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

# First seed per tier: the training pool past the scripted-expert SFT range (datasets.py), far from any eval seed.
TEACHER_START = {
    "gst_filing": 5_000, "gst_cycle": 2_000, "gst_prefile": 22_000, "gst_import": 42_000,
    "gst_gstr1": 62_000, "gst_recon": 82_000,
}
SHOW_WORK = (
    "\n\nShow your working in the visible text of your messages. Before any call that files, submits or answers, "
    "write the calculation out line by line in that same message: each document's taxable value and its tax under "
    "each head, then every total you are about to enter, added up step by step. Figures only, no commentary."
)


class ShowWork:
    """Adds the show-your-working instruction to the system message of every request; the saved episode keeps the
    environment's own system prompt, which is what the student is trained and evaluated with."""

    def __init__(self, client: Metered):
        self._client = client
        self.chat = self.completions = self

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def create(self, **request):
        messages = [dict(m) for m in request["messages"]]
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = (messages[0]["content"] or "") + SHOW_WORK
        else:
            messages.insert(0, {"role": "system", "content": SHOW_WORK.strip()})
        return await self._client.create(**{**request, "messages": messages})


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("model")
    p.add_argument("--envs", required=True)
    p.add_argument("--per-tier", type=int, required=True)
    p.add_argument("--offset", type=int, default=0, help="skip this many seeds past the tier's teacher start")
    p.add_argument("--cap-mtok", type=float, required=True)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    base_url, key_var = PROVIDERS[args.provider]
    metered = Metered(AsyncOpenAI(base_url=base_url, api_key=os.environ[key_var], max_retries=4),
                      int(args.cap_mtok * 1e6), args.provider == "openai", False)
    out = Path("distill-out/teacher") / args.tag / args.model.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    for env in args.envs.split(","):
        start = TEACHER_START[env] + args.offset
        episodes: list[dict] = []
        try:
            result = await evaluate(ShowWork(metered), model=args.model, seeds=range(start, start + args.per_tier),
                                    env=env, runs=1, max_workers=args.max_workers, trajectories=episodes)
        except CapReached as exc:
            print(f"{env}: stopped, {exc}", flush=True)
            break
        with gzip.open(out / f"{env}.trajectories.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(e, default=str) + "\n" for e in episodes)
        (out / f"{env}.json").write_text(json.dumps(result, indent=2))
        (out / "usage.json").write_text(json.dumps(metered.usage(), indent=2))
        print(f"{args.model} {env}: pass {result['pass_rate']:.3f} of {len(episodes)} "
              f"tokens {metered.prompt_tokens + metered.completion_tokens:,}", flush=True)
        if metered.prompt_tokens + metered.completion_tokens >= metered.cap:
            print(f"{env}: token cap reached mid-tier", flush=True)
            break
    (out / "usage.json").write_text(json.dumps(metered.usage(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
