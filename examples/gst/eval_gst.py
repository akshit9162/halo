"""Score a model on GSTR-3B filing: pass rate over fresh seeds, 3 sampling runs, written to a JSON file.

    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --out results-base.json
    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter akshitgupta9162/<adapter> --out tuned.json
    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --env all --out /tmp/gst-base  # every tier

It scores against a vLLM server already running at --base_url. examples/gst/eval.sh starts one in Halo's public vLLM
image with the command --print_serve_command prints, runs this script in the Halo image and stops the server.
Tasks are generated from their seeds, so it reads no dataset; it downloads only the public model (and adapter).
"""

import argparse
import asyncio
import gzip
import json
import logging
import os
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import httpx  # noqa: E402
from halo_gst.evaluate import DEFAULT_SEEDS, ENVIRONMENTS, IN_DISTRIBUTION, evaluate, parse_seeds  # noqa: E402
from halo_gst.serving import SERVED_ADAPTER, serve_command  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

logger = logging.getLogger("gst.eval")


def _wait_ready(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'EMPTY')}"}
    while time.monotonic() < deadline:
        try:
            status = httpx.get(f"{base_url}/models", headers=headers, timeout=5).status_code
        except httpx.HTTPError:
            status = None
        if status == 200:
            return
        if status in (401, 403):
            raise SystemExit(
                f"{base_url} refused the key (HTTP {status}): set OPENAI_API_KEY to the server's --api-key"
            )
        time.sleep(5)
    raise SystemExit(f"no server answered at {base_url} within {timeout:.0f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hub id of the base model")
    p.add_argument("--adapter", help="Hub id or path of a LoRA adapter on --model")
    p.add_argument(
        "--base_url", help="the vLLM server serving --model (and --adapter); examples/gst/eval.sh starts one"
    )
    p.add_argument("--print_serve_command", action="store_true", help="print the server's vLLM command and exit")
    p.add_argument(
        "--env", choices=(*ENVIRONMENTS, "all"), default="gst_filing",
        help="which tier to score; all scores every tier on its eval split into --out/<tier>.json and summary.json",
    )  # fmt: skip
    p.add_argument("--seeds", default=None, help="lo:hi, half-open (default: the tier's eval split)")
    p.add_argument("--limit", type=int, default=None, help="score only the first N tasks of each tier's eval split")
    p.add_argument("--runs", type=int, default=3, help="sampling runs over every seed")
    p.add_argument("--seed", type=int, default=0, help="first sampling seed; run k uses seed+k")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=4096, help="per turn")
    p.add_argument("--max_turns", type=int, default=None, help="default: the environment's (24)")
    p.add_argument("--max_workers", type=int, default=64, help="concurrent episodes")
    p.add_argument("--out", type=Path, default=Path("results.json"), help="a JSON file; a directory with --env all")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max_model_len", type=int, default=32768)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--max_lora_rank", type=int, default=64)
    p.add_argument("--ready_timeout", type=float, default=1800.0)
    p.add_argument(
        "--save_trajectories", action="store_true",
        help="also write every episode to <out>.trajectories.jsonl.gz beside each result",
    )  # fmt: skip
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.print_serve_command:
        sys.stdout.write(shlex.join(serve_command(
            args.model, args.adapter, port=args.port, seed=args.seed, max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size, max_lora_rank=args.max_lora_rank,
        )) + "\n")  # fmt: skip
        return
    if not args.base_url and os.environ.get("VLLM_SERVER_URL"):  # Halo's form: the server root, without /v1
        args.base_url = os.environ["VLLM_SERVER_URL"].rstrip("/") + "/v1"
    if not args.base_url:
        raise SystemExit(
            "no --base_url or VLLM_SERVER_URL: run bash examples/gst/eval.sh, which starts the vLLM server and scores"
        )
    envs = ENVIRONMENTS if args.env == "all" else (args.env,)
    results = {}
    _wait_ready(args.base_url, args.ready_timeout)
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    served = SERVED_ADAPTER if args.adapter else args.model
    for env in envs:
        seeds = parse_seeds(args.seeds) if args.seeds else DEFAULT_SEEDS[env]
        seeds = seeds[: args.limit] if args.limit else seeds
        episodes: list[dict] | None = [] if args.save_trajectories else None
        results[env] = asyncio.run(
            evaluate(
                client, model=served, seeds=seeds, env=env, runs=args.runs, seed=args.seed,
                temperature=args.temperature, max_tokens=args.max_tokens, max_turns=args.max_turns,
                max_workers=args.max_workers, trajectories=episodes,
            )
        )  # fmt: skip
        results[env].update({"base_model": args.model, "adapter": args.adapter})
        out = args.out / f"{env}.json" if args.env == "all" else args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results[env], indent=2))
        if episodes is not None:
            with gzip.open(out.with_suffix(".trajectories.jsonl.gz"), "wt") as f:
                f.writelines(json.dumps(e, default=str) + "\n" for e in episodes)
        r = results[env]
        logger.info(
            "%s %s: pass rate %.3f [%.3f, %.3f] over %d tasks x %d runs (%d errors) in %.0fs -> %s",
            args.adapter or args.model, env, r["pass_rate"], *r["pass_ci95"], r["n"], r["runs"], r["errors"],
            r["wall_seconds"], out,
        )  # fmt: skip
    if args.env == "all":
        headline = [env for env in envs if env not in IN_DISTRIBUTION]
        summary = {
            "base_model": args.model, "adapter": args.adapter, "tiers": list(envs), "headline_tiers": headline,
            "mean_pass_rate": sum(results[env]["pass_rate"] for env in headline) / len(headline),
            "mean_reward": sum(results[env]["mean_reward"] for env in headline) / len(headline),
            "pass_rate": {env: r["pass_rate"] for env, r in results.items()},
        }  # fmt: skip
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        logger.info("mean pass rate over %d tiers %.3f -> %s", len(headline), summary["mean_pass_rate"], args.out)


if __name__ == "__main__":
    main()
