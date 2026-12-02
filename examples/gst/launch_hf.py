"""Run a GST job on Hugging Face Jobs, paid from the HF credit only (halo_gst/budget.py refuses anything it can't cover).

python examples/gst/launch_hf.py sft examples/gst/recipes/qwen3-4b-sft.yaml --out-repo <user>/gst-qwen3-4b-sft
"""

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from halo_gst.budget import Budget  # noqa: E402
from halo_gst.hf_jobs import PLATFORM, launch, sft_job, sync_code  # noqa: E402
from huggingface_hub import HfApi, get_token  # noqa: E402

LEDGER = HERE.parents[2] / "budget" / "ledger.jsonl"  # outside the repo: never pushed


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="kind", required=True)
    sft = sub.add_parser("sft")
    sft.add_argument("recipe", help="recipe path relative to the repo root")
    sft.add_argument("--out-repo", required=True, help="private model repo the adapter is uploaded to")
    sft.add_argument("--hours", type=float, default=5.0, help="hard timeout; the worst case reserved")
    sft.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke run)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    budget = Budget(HERE / "budget.yaml", LEDGER)
    api = HfApi()
    revision = sync_code(api, str(HERE.parents[1]), args.out_repo.split("/", 1)[0])
    job = sft_job(
        args.recipe, code_revision=revision, out_repo=args.out_repo, hours=args.hours, max_steps=args.max_steps
    )
    job["secrets"] = {"HF_TOKEN": get_token()}
    launch(api, budget, f"sft {args.recipe}", job, gpu="H200", gpus=1)
    logging.info(f"done; adapter in {args.out_repo}; HF credit left: ${budget.remaining(PLATFORM):.2f}")


if __name__ == "__main__":
    main()
