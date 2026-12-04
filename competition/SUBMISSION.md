# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: nebius, firecrawl, white-circle
- Team lead: @akshit9162
- Branch of the public fork that holds the final code: work

## What changed and why

`examples/gst` adds gst-env to Halo: seven Indian GST compliance environments, from one law question to a full monthly
cycle (GSTR-1, IMS, GSTR-3B and a message to the client). Code grades every task against a solver, so a pass means
every graded field is right. A scripted expert writes tool-call episodes for each tier. Kimi-K3, on Nebius Token
Factory, adds 224 episodes that write the filing arithmetic out before filing; each is kept only if it passes and
replays to full marks in a fresh environment (`examples/gst/distill`). Halo SFT trains a LoRA on
Qwen3-4B-Instruct-2507 on the mix (`examples/gst/recipes/qwen3-4b-sft-v2.yaml`). Eval tasks come from seeds no
training row uses. The point is a small open model that does GST filing work an accountant can check, graded by code against a
solver rather than by a model.

## Result

Mean pass rate over the six held-out tiers: 0.001 for the base model, 0.219 after SFT. One H200, vLLM, temperature
0.7, 4,096 tokens a turn, 3 sampling runs (seeds 0 to 2) over 300 filing tasks and 200 tasks in every other tier. Each
tier's JSON carries a 95% interval over tasks.

| Tier | Base | SFT |
|---|---:|---:|
| gst_filing (GSTR-3B) | 0.001 | 0.129 |
| gst_cycle (monthly cycle) | 0.000 | 0.103 |
| gst_prefile (pre-filing check) | 0.000 | 0.000 |
| gst_import (portal/Tally import) | 0.000 | 0.000 |
| gst_gstr1 (GSTR-1) | 0.000 | 0.230 |
| gst_recon (ITC reconciliation) | 0.003 | 0.852 |
| gst_law_qa (in-distribution, outside the mean) | 0.045 | 0.998 |

A first model trained on the scripted rows alone scored 0.211 with filing at 0 (`competition/results/qwen3-4b-sft`).
The two means are within each other's intervals; this one files returns.

White Circle, as a second check: five GST integrity policies over 210 of these eval episodes. "Invented figures"
flags 51% of the episodes the grader failed and 12% of those it passed; the evasion and skipped-records policies mostly
flag correct practice, such as rejecting an unmatched supplier invoice (`competition/results/whitecircle`).

## How to reproduce

```bash
bash examples/gst/eval.sh /tmp/gst-eval-sft --model Qwen/Qwen3-4B-Instruct-2507 --adapter akshitgupta9162/gst-qwen3-4b-sft-v2
```

One GPU and Docker, measured on an H200, 50 minutes. Without `--adapter` it scores the base model. It serves the model
in Halo's vLLM image and scores in the Halo image, reads no dataset (tasks come from seeds) and downloads only the
model and adapter. Against a server already running, `python examples/gst/eval_gst.py` reads `VLLM_SERVER_URL`, and
`--print_serve_command` prints the vLLM launch command. Training:
`python scripts/training/sft.py examples/gst/recipes/qwen3-4b-sft-v2.yaml --report_to=none --output_dir=/workspace/out`.
The data: `examples/gst/distill/build_mix_v2.py` (the mix) and `examples/gst/data/build.py` (the scripted rows).

## What it builds on

Halo, Qwen3-4B-Instruct-2507, vLLM, and Kimi-K3 as the teacher for 224 episodes. The GST rules come from the CGST Act and the GSTN return formats.

## Limits

- Pre-filing and import stay at 0 passes; filing passes no hard task. Against the scripted-only model, recon falls
  from 0.912 to 0.852 and cycle from 0.128 to 0.103.
- The law tier's eval questions cover 3 of its 9 templates and differ from training questions only in dates and
  amounts, so it is an in-distribution check, outside the headline mean.
- Tasks are generated, not real taxpayer data. Untested: other base models, full fine-tuning, real GSTN exports.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @akshit9162, 2026-12-02
