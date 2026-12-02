"""Build the GST splits as Parquet, and optionally push each to the Hugging Face Hub (private).

    python examples/gst/data/build.py --split train --out data/gst3b-prompts
    python examples/gst/data/build.py --split sft   --out data/gst3b-sft  --push akshitgupta9162/gst3b-sft
    python examples/gst/data/build.py --split eval  --out data/gst3b-eval

train: GRPO prompt rows (seed, difficulty, instructions) for 50,000 seeds. sft: the expert's tool-call episodes on
seeds 0-4,999. eval: 300 prompt rows on seeds 1,000,000-1,000,299. No row carries an answer.
"""

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from datasets import Dataset  # noqa: E402
from halo_gst.datasets import (  # noqa: E402
    CYCLE_EVAL_SEEDS,
    CYCLE_SFT_SEEDS,
    CYCLE_TRAIN_SEEDS,
    EVAL_SEEDS,
    GSTR1_EVAL_SEEDS,
    GSTR1_SFT_SEEDS,
    GSTR1_TRAIN_SEEDS,
    IMPORT_EVAL_SEEDS,
    IMPORT_SFT_SEEDS,
    IMPORT_TRAIN_SEEDS,
    LAW_EVAL_SEEDS,
    LAW_SFT_SEEDS,
    LAW_TRAIN_SEEDS,
    PREFILE_EVAL_SEEDS,
    PREFILE_SFT_SEEDS,
    PREFILE_TRAIN_SEEDS,
    RECON_EVAL_SEEDS,
    RECON_SFT_SEEDS,
    RECON_TRAIN_SEEDS,
    SFT_SEEDS,
    TRAIN_SEEDS,
    cycle_prompt_rows,
    cycle_sft_row,
    gstr1_prompt_rows,
    gstr1_sft_row,
    import_prompt_rows,
    import_sft_row,
    law_prompt_rows,
    law_sft_row,
    mixed_prompt_rows,
    prefile_prompt_rows,
    prefile_sft_row,
    prompt_rows,
    recon_prompt_rows,
    recon_sft_row,
    rows_digest,
    sft_row,
)

logger = logging.getLogger("gst.build")

SPLITS = {
    "train": lambda: prompt_rows(TRAIN_SEEDS),
    "sft": lambda: [sft_row(s) for s in SFT_SEEDS],
    "eval": lambda: prompt_rows(EVAL_SEEDS),
    "cycle-train": lambda: cycle_prompt_rows(CYCLE_TRAIN_SEEDS),
    "cycle-sft": lambda: [cycle_sft_row(s) for s in CYCLE_SFT_SEEDS],
    "cycle-eval": lambda: cycle_prompt_rows(CYCLE_EVAL_SEEDS),
    "prefile-train": lambda: prefile_prompt_rows(PREFILE_TRAIN_SEEDS),
    "prefile-sft": lambda: [prefile_sft_row(s) for s in PREFILE_SFT_SEEDS],
    "prefile-eval": lambda: prefile_prompt_rows(PREFILE_EVAL_SEEDS),
    "import-train": lambda: import_prompt_rows(IMPORT_TRAIN_SEEDS),
    "import-sft": lambda: [import_sft_row(s) for s in IMPORT_SFT_SEEDS],
    "import-eval": lambda: import_prompt_rows(IMPORT_EVAL_SEEDS),
    "gstr1-train": lambda: gstr1_prompt_rows(GSTR1_TRAIN_SEEDS),
    "gstr1-sft": lambda: [gstr1_sft_row(s) for s in GSTR1_SFT_SEEDS],
    "gstr1-eval": lambda: gstr1_prompt_rows(GSTR1_EVAL_SEEDS),
    "recon-train": lambda: recon_prompt_rows(RECON_TRAIN_SEEDS),
    "recon-sft": lambda: [recon_sft_row(s) for s in RECON_SFT_SEEDS],
    "recon-eval": lambda: recon_prompt_rows(RECON_EVAL_SEEDS),
    "law-train": lambda: law_prompt_rows(LAW_TRAIN_SEEDS),
    "law-sft": lambda: [law_sft_row(s) for s in LAW_SFT_SEEDS],
    "law-eval": lambda: law_prompt_rows(LAW_EVAL_SEEDS),
    "mixed-train": lambda: mixed_prompt_rows(per_tier=3_000, split="train"),
    "mixed-eval": lambda: mixed_prompt_rows(per_tier=50, split="eval"),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=sorted(SPLITS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--push", metavar="REPO_ID", help="push as a private dataset to this Hub repo")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = SPLITS[args.split]()
    ds = Dataset.from_list(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(args.out / f"{args.split}.parquet")
    logger.info("%s: %d rows -> %s (digest %s)", args.split, len(ds), args.out, rows_digest(rows)[:16])
    if args.push:
        ds.push_to_hub(args.push, split="test" if args.split.endswith("eval") else "train", private=True)
        logger.info("pushed to https://huggingface.co/datasets/%s (private)", args.push)


if __name__ == "__main__":
    main()
