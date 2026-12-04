# Distillation data for SFT v2

How the ft-hf submission's training mix was made: Kimi-K3 plays training-pool tasks with an instruction to write its
arithmetic out before each filing call, and only episodes that pass, then replay to full marks in a fresh environment,
become SFT rows.

```bash
export NEBIUS_API_KEY=...
python teacher.py nebius moonshotai/Kimi-K3 --envs gst_filing,gst_import,gst_prefile,gst_gstr1 --per-tier 150 --cap-mtok 10 --tag main
python teacher_rows.py distill-out/teacher/main      # replays each passing episode; refuses eval seeds
python build_mix_v2.py --push                        # teacher rows 3x + scripted rows -> one dataset
python ../../../scripts/training/sft.py ../recipes/qwen3-4b-sft-v2.yaml --report_to=none
```

`frontier.py` holds the provider table and token meter, and scores hosted models for the baseline table. Teacher seeds
start past each tier's scripted-SFT range (`TEACHER_START` in `teacher.py`), far from every eval seed.
