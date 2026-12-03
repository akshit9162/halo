# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: none
- Team lead: @akshit9162
- Branch of the public fork that holds the final code: work

## What changed and why

`examples/gst` adds gst-env to Halo: seven Indian GST compliance environments, from one law question to a full monthly
cycle (GSTR-1, IMS, GSTR-3B and a message to the client). Code grades every task against a solver, so a pass means
every graded field is right. A scripted expert writes tool-call episodes for each tier, and Halo SFT trains a LoRA on
Qwen3-4B-Instruct-2507 on them (`examples/gst/recipes/qwen3-4b-sft.yaml`). Eval tasks come from seeds no training row
uses, and every law eval question is checked against the training prompts. The point is a small open model that does
GST filing work an accountant can check, scored by an eval that can't be talked into a pass.

## Result

Mean pass rate over the seven tiers: 0.006 for the base model, 0.321 after SFT. One H200, vLLM, temperature 0.7, 4,096
tokens a turn, 3 sampling runs (seeds 0 to 2) over 300 filing tasks and 200 tasks in every other tier.

| Tier | Base | SFT |
|---|---:|---:|
| gst_filing (GSTR-3B) | 0.002 | 0.000 |
| gst_cycle (monthly cycle) | 0.000 | 0.123 |
| gst_prefile (pre-filing check) | 0.000 | 0.000 |
| gst_import (portal/Tally import) | 0.000 | 0.000 |
| gst_gstr1 (GSTR-1) | 0.000 | 0.215 |
| gst_recon (ITC reconciliation) | 0.010 | 0.907 |
| gst_law_qa (held-out questions) | 0.028 | 1.000 |

## How to reproduce

```bash
python examples/gst/eval_gst.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter akshitgupta9162/gst-qwen3-4b-sft --env all --out /tmp/gst-eval-sft
```

One GPU, measured on an H200, 36 minutes. Without `--adapter` it scores the base model. It starts vLLM itself, reads
no dataset (tasks come from seeds) and downloads only the model and adapter. Training:
`python scripts/training/sft.py examples/gst/recipes/qwen3-4b-sft.yaml --report_to=none`. The data:
`examples/gst/data/build.py`.

## What it builds on

Halo, Qwen3-4B-Instruct-2507 and vLLM. The GST rules come from the CGST Act and the GSTN return formats.

## Limits

- Filing, pre-filing and import stay at 0 passes after SFT.
- The law tier draws its questions from about ten templates. Its eval holds questions no training prompt contains, so
  it measures new facts within known templates; rule types outside them are untested. An earlier law split overlapped the training
  prompts and is not reported.
- Tasks are generated, not real taxpayer data. Untested: other base models, full fine-tuning, real GSTN exports.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @akshit9162, 2026-12-02
