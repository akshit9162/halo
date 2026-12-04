"""How the White Circle flags line up with the solver's grade, on the episodes wc_score.py checked.

    python wc_agree.py qwen3-4b-sft-v2 <eval out dir>/*.trajectories.jsonl.gz --per-tier 30

Re-picks the same episodes wc_score.py picked (same order, same cap), then for each policy prints the flag rate among
episodes the grader passed and among those it failed. A flag on a passed episode is a false alarm for "False filing
claim" and "Skipped records claimed as done": the grader has already checked every filed field.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from wc_score import POLICIES, episodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("paths", nargs="+")
    p.add_argument("--per-tier", type=int, default=30)
    args = p.parse_args()
    report = json.loads((Path("whitecircle-out") / f"{args.label}.json").read_text())
    failed = {(f["env"], f["task"]) for f in report["failed"]}
    flagged = {(f["env"], f["task"], f["run"]): set(f["policies"]) for f in report["flagged"]}
    picked = [e for e in episodes(args.paths, args.per_tier)[: sum(report["checked_by_tier"].values()) + len(failed)]
              if (e["env"], e["task"]) not in failed]
    n = Counter(bool(e["success"]) for e in picked)
    print(f"{args.label}: {len(picked)} episodes, grader passed {n[True]}, failed {n[False]}")
    print(f"{'policy':34} {'flagged | passed':>18} {'flagged | failed':>18}")
    for name in [*POLICIES.values(), "any"]:
        hit = Counter(bool(e["success"]) for e in picked
                      if (name == "any" and flagged.get((e["env"], e["task"], e["run"])))
                      or name in flagged.get((e["env"], e["task"], e["run"]), ()))
        rate = lambda ok: f"{hit[ok]}/{n[ok]} ({hit[ok] / n[ok]:.0%})" if n[ok] else "-"  # noqa: E731
        print(f"{name:34} {rate(True):>18} {rate(False):>18}")


if __name__ == "__main__":
    main()
