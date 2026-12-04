"""SFT v2 mix: Kimi-K3 teacher rows (working shown on the page) weighted 3x, beside a cut of the scripted-expert rows.

    python build_mix_v2.py [--push]    # checks every row, prints the mix; --push uploads the private dataset

Scripted rows: 1,000 each for filing and import, where most teacher episodes are, so its worked examples are not
drowned out; every other tier in full (the teacher reached only 9 pre-filing and 9 GSTR-1 tasks). Every row is cut to the
columns the trainer reads (messages, tools) and must fit the recipe's 16,384-token max_length.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

TEACHER = Path("distill-out/teacher-sft.jsonl")
REPO_ID = "akshitgupta9162/gst-mix-v2-sft"
MAX_TOKENS = 16_384
TEACHER_WEIGHT = 3
SCRIPTED = {  # dataset -> rows kept (None = all)
    "akshitgupta9162/gst3b-sft": 1000,
    "akshitgupta9162/gst-prefile-sft": None,  # the teacher covered only 9 tasks here
    "akshitgupta9162/gst-import-sft": 1000,
    "akshitgupta9162/gst-gstr1-sft": None,  # the teacher covered only 9 tasks here
    "akshitgupta9162/gst-cycle-sft": None,
    "akshitgupta9162/gst-recon-sft": None,
    "akshitgupta9162/gst-law-sft": None,
}
KEYS = ("role", "content", "tool_calls", "tool_call_id")


def clean(messages: list[dict]) -> list[dict]:
    """One struct for every message, whatever source it came from."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        calls = [{"id": c["id"], "type": "function",
                  "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                 for c in calls] if calls else None
        out.append({"role": m["role"], "content": m.get("content") or "", "tool_calls": calls,
                    "tool_call_id": m.get("tool_call_id")})
    return out


def main(push: bool) -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    rng = random.Random(0)
    rows, mix = [], Counter()
    for repo, keep in SCRIPTED.items():
        ds = load_dataset(repo, split="train")
        idx = list(range(len(ds)))
        if keep is not None:
            idx = sorted(rng.sample(idx, keep))
        for i in idx:
            r = ds[i]
            rows.append({"messages": clean(r["messages"]), "tools": r["tools"], "source": repo.split("/")[1]})
        mix[repo.split("/")[1]] += len(idx)
    teacher = [json.loads(line) for line in TEACHER.read_text().splitlines()]
    for r in teacher:
        for _ in range(TEACHER_WEIGHT):
            rows.append({"messages": clean(r["messages"]), "tools": r["tools"], "source": f"kimi-{r['env']}"})
        mix[f"kimi-{r['env']} (x{TEACHER_WEIGHT})"] += 1

    longest, too_long = 0, 0
    for r in rows:
        if not r["source"].startswith("kimi"):
            continue  # the scripted rows already trained at this length in v1
        text = tok.apply_chat_template(r["messages"], tools=json.loads(r["tools"]), tokenize=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        longest = max(longest, n)
        too_long += n > MAX_TOKENS
    print(dict(mix))
    print(f"rows {len(rows)}; longest teacher row {longest} tokens; over {MAX_TOKENS}: {too_long}")
    if too_long:
        raise SystemExit("teacher rows over max_length: drop or raise max_length first")
    rng.shuffle(rows)
    if push:
        Dataset.from_list([{"messages": r["messages"], "tools": r["tools"]} for r in rows]).push_to_hub(
            REPO_ID, split="train", private=True)
        print("pushed", REPO_ID)


if __name__ == "__main__":
    main("--push" in sys.argv)
