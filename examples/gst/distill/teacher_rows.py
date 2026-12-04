"""Passing teacher episodes -> SFT rows in the scripted-expert format, each replayed through its environment first.

    python teacher_rows.py distill-out/teacher/pilot distill-out/teacher/main ...   # writes distill-out/teacher-sft.jsonl

A row is kept only if replaying its assistant turns through a fresh environment reproduces every tool reply the
teacher saw and ends at full reward, so a row can't teach anything the grader would not pass. Eval seeds are
refused outright.
"""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "examples/gst"), str(REPO)]

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY  # noqa: E402
from halo.rewards.terms import OBJECTIVE_REWARD_KEY  # noqa: E402
from halo_gst.evaluate import DEFAULT_SEEDS, _batches  # noqa: E402

EVAL = {env: set(seeds) for env, seeds in DEFAULT_SEEDS.items()}
OUT = Path("distill-out/teacher-sft.jsonl")


def _message(role, content, tool_calls=None, tool_call_id=None):
    return {"role": role, "content": content or "", "tool_calls": tool_calls, "tool_call_id": tool_call_id}


def _calls(raw):
    return [{"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in raw]


def replay(env_name: str, episode: dict):
    """The episode as an SFT row if a fresh environment reproduces it at full reward, else None."""
    seed = episode["task"]
    if seed in EVAL[env_name]:
        raise AssertionError(f"eval seed {seed} in teacher data for {env_name}")
    msgs = episode["messages"]
    batches = _batches(env_name, [seed], None)
    for environment, examples in batches:
        for ex in examples:
            if ex["id"] != seed:
                continue
            ids, _ = environment.reset([msgs[1]["content"]], [ex["context"]])
            replies = iter(m for m in msgs if m["role"] == "tool")
            out = [_message("system", msgs[0]["content"]), _message("user", msgs[1]["content"])]
            step = None
            for m in msgs[2:]:
                if m["role"] != "assistant":
                    continue
                if not m.get("tool_calls"):
                    out.append(_message("assistant", m.get("content")))
                    continue
                calls = _calls(m["tool_calls"])
                (step,) = environment.step(ids, [m.get("content") or ""], [{"tool_calls": calls}])
                got = [x.content for x in step.trajectory.messages if x.role == "tool"][-len(calls):]
                want = [next(replies)["content"] for _ in calls]
                if got != want:
                    return None
                out.append(_message("assistant", m.get("content"), tool_calls=calls))
                out += [_message("tool", g, tool_call_id=c["id"]) for g, c in zip(got, calls, strict=True)]
                if step.done:
                    break
            if not (step and step.done and step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0):
                return None
            return {"messages": out, "tools": json.dumps(environment.get_tools_schema()), "env": env_name,
                    "seed": seed, "teacher": "moonshotai/Kimi-K3"}
    return None


def main(dirs: list[str]) -> None:
    rows, stats, seen = [], Counter(), set()
    for d in dirs:
        for path in sorted(Path(d).glob("*/*.trajectories.jsonl.gz")):
            env_name = path.name.split(".")[0]
            for line in gzip.open(path, "rt"):
                ep = json.loads(line)
                if not ep["success"] or (env_name, ep["task"]) in seen:
                    continue
                row = replay(env_name, ep)
                stats[(env_name, "kept" if row else "replay failed")] += 1
                if row:
                    seen.add((env_name, ep["task"]))
                    rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(dict(sorted(stats.items())), "->", OUT, len(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
