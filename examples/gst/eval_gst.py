"""Score a model on GSTR-3B filing: pass rate over fresh seeds, 3 sampling runs, written to a JSON file.

    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --out results-base.json
    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter akshitgupta9162/<adapter> --out tuned.json
    python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --env all --out /tmp/gst-base  # every tier

Without --base_url it starts vLLM on this machine (the Halo vLLM image) with the family's tool-call flags and stops
it at the end; with --base_url it uses a server already running. Tasks are generated from their seeds, so it reads no
dataset; it downloads only the public model (and adapter).
"""

import argparse
import asyncio
import gzip
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import httpx  # noqa: E402
from halo_gst.evaluate import DEFAULT_SEEDS, ENVIRONMENTS, evaluate, parse_seeds  # noqa: E402
from halo_gst.serving import serve_flags  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

logger = logging.getLogger("gst.eval")
ADAPTER_NAME = "gst"


def _serve(args: argparse.Namespace) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model, "--port", str(args.port), "--seed", str(args.seed),
        "--max-model-len", str(args.max_model_len), "--tensor-parallel-size", str(args.tensor_parallel_size),
        *serve_flags(args.model),
    ]  # fmt: skip
    if args.adapter:
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(args.max_lora_rank),
            "--lora-modules",
            f"{ADAPTER_NAME}={args.adapter}",
        ]
    cmd += args.serve_args.split() if args.serve_args else []
    logger.info("starting vLLM: %s", " ".join(cmd))
    return subprocess.Popen(cmd, env={**os.environ, "VLLM_LOGGING_LEVEL": "WARNING"})


def _wait_ready(base_url: str, server: subprocess.Popen | None, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'EMPTY')}"}
    while time.monotonic() < deadline:
        if server is not None and server.poll() is not None:
            raise SystemExit(f"vLLM exited with code {server.returncode} before it was ready")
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
    p.add_argument("--base_url", help="an OpenAI-compatible server already serving the model; else vLLM is started")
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
    p.add_argument("--serve_args", default="", help="extra vLLM flags, space-separated")
    p.add_argument("--ready_timeout", type=float, default=1800.0)
    p.add_argument(
        "--save_trajectories", action="store_true",
        help="also write every episode to <out>.trajectories.jsonl.gz beside each result",
    )  # fmt: skip
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    envs = ENVIRONMENTS if args.env == "all" else (args.env,)
    server = None if args.base_url else _serve(args)
    base_url = args.base_url or f"http://localhost:{args.port}/v1"
    results = {}
    try:
        _wait_ready(base_url, server, args.ready_timeout)
        client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        served = ADAPTER_NAME if (args.adapter and server is not None) else (args.adapter or args.model)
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
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)
    if args.env == "all":
        summary = {
            "base_model": args.model, "adapter": args.adapter, "tiers": list(envs),
            "mean_pass_rate": sum(r["pass_rate"] for r in results.values()) / len(results),
            "mean_reward": sum(r["mean_reward"] for r in results.values()) / len(results),
            "pass_rate": {env: r["pass_rate"] for env, r in results.items()},
        }  # fmt: skip
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        logger.info("mean pass rate over %d tiers %.3f -> %s", len(envs), summary["mean_pass_rate"], args.out)


if __name__ == "__main__":
    main()
