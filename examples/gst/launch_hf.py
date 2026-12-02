"""Run a GST job on Hugging Face Jobs, paid from the HF credit only (halo_gst/budget.py refuses anything it can't cover).

python examples/gst/launch_hf.py sft examples/gst/recipes/qwen3-4b-sft.yaml --out-repo <user>/gst-qwen3-4b-sft
"""

import argparse
import json
import logging
import secrets
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # halo_gst, and halo at the repo root

from halo_gst.budget import Budget  # noqa: E402
from halo_gst.datasets import HUB_USER  # noqa: E402
from halo_gst.evaluate import ENVIRONMENTS  # noqa: E402
from halo_gst.hf_jobs import (  # noqa: E402
    PLATFORM,
    eval_jobs,
    grpo_jobs,
    launch,
    launch_pair,
    merge_job,
    sft_job,
    sync_code,
    with_retries,
)  # noqa: E402
from huggingface_hub import HfApi, get_token, hf_hub_download  # noqa: E402

LEDGER = HERE.parents[2] / "budget" / "ledger.jsonl"  # outside the repo: never pushed


def _fill_token(job: dict) -> dict:
    token = get_token()
    job["secrets"] = {k: (token if v is None else v) for k, v in job["secrets"].items()}
    return job


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="kind", required=True)
    sft = sub.add_parser("sft")
    sft.add_argument("recipe", help="recipe path relative to the repo root")
    sft.add_argument("--out-repo", required=True, help="private model repo the adapter is uploaded to")
    sft.add_argument("--hours", type=float, default=5.0, help="hard timeout; the worst case reserved")
    sft.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke run)")
    mg = sub.add_parser("merge")
    mg.add_argument("--adapter-repo", required=True)
    mg.add_argument("--out-repo", required=True)
    mg.add_argument("--hours", type=float, default=1.0)
    rl = sub.add_parser("grpo")
    rl.add_argument("recipe")
    rl.add_argument("--model", required=True, help="the model both the trainer and the rollout server start from")
    rl.add_argument("--out-repo", required=True)
    rl.add_argument("--hours", type=float, default=2.0, help="hard timeout of both jobs; the worst case reserved")
    rl.add_argument("--max-steps", type=int)
    ev = sub.add_parser("eval")
    ev.add_argument("--model", required=True)
    ev.add_argument("--adapter", help="LoRA adapter repo on --model")
    ev.add_argument("--envs", default=",".join(ENVIRONMENTS), help="comma-separated tiers (default: all)")
    ev.add_argument("--runs", type=int, default=3)
    ev.add_argument("--seeds", help="lo:hi for every tier (default: each tier's eval split)")
    ev.add_argument("--name", required=True, help="results go to gst-eval-results/<name>/<env>.json")
    ev.add_argument("--out", type=Path, required=True, help="local directory the results are copied to")
    ev.add_argument("--hours", type=float, default=2.0, help="hard timeout of both jobs; the worst case reserved")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    budget = Budget(HERE / "budget.yaml", LEDGER)
    api = HfApi()
    revision = sync_code(api, str(HERE.parents[1]), HUB_USER)
    if args.kind == "sft":
        job = sft_job(
            args.recipe, code_revision=revision, out_repo=args.out_repo, hours=args.hours, max_steps=args.max_steps
        )
        launch(api, budget, f"sft {args.recipe}", _fill_token(job), gpu="H200", gpus=1)
        logging.info("done; adapter in %s; HF credit left: $%.2f", args.out_repo, budget.remaining(PLATFORM))
        return
    if args.kind == "merge":
        job = merge_job(
            adapter_repo=args.adapter_repo, out_repo=args.out_repo, code_revision=revision, hours=args.hours
        )
        launch(api, budget, f"merge {args.adapter_repo}", _fill_token(job), gpu="CPU", gpus=1)
        logging.info("done; merged model in %s", args.out_repo)
        return
    if args.kind == "grpo":
        server, trainer = grpo_jobs(
            recipe=args.recipe, model=args.model, out_repo=args.out_repo, code_revision=revision, owner=HUB_USER,
            hours=args.hours, group=f"gst-grpo-{secrets.token_hex(4)}", max_steps=args.max_steps,
        )  # fmt: skip
        launch_pair(api, budget, f"grpo {args.recipe}", _fill_token(server), _fill_token(trainer), client_gpu="H200")
        logging.info("done; checkpoints in %s; HF credit left: $%.2f", args.out_repo, budget.remaining(PLATFORM))
        return
    envs = tuple(args.envs.split(","))
    server, client = eval_jobs(
        model=args.model, adapter=args.adapter, envs=envs, runs=args.runs, seeds=args.seeds,
        code_revision=revision, owner=HUB_USER, hours=args.hours, group=f"gst-eval-{secrets.token_hex(4)}",
        api_key=secrets.token_urlsafe(24), result_name=args.name,
    )  # fmt: skip
    launch_pair(api, budget, f"eval {args.name}", _fill_token(server), _fill_token(client), client_gpu="A100")
    args.out.mkdir(parents=True, exist_ok=True)
    for env in envs:
        path = with_retries(
            lambda env=env: hf_hub_download(
                f"{HUB_USER}/gst-eval-results", f"{args.name}/{env}.json", repo_type="dataset", force_download=True
            )
        )
        dest = args.out / args.name / f"{env}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, dest)
        r = json.loads(dest.read_text())
        logging.info(
            "%s %s: pass %.3f [%.3f, %.3f] reward %.3f n=%sx%s", args.name, env, r["pass_rate"],
            *r["pass_ci95"], r["mean_reward"], r["n"], r["runs"],
        )  # fmt: skip
    logging.info("HF credit left: $%.2f", budget.remaining(PLATFORM))


if __name__ == "__main__":
    main()
