"""Seed splits and row builders for the GRPO prompts, the SFT warm start and the eval set.

Rows carry a seed, never an answer: the environment rebuilds the task from it. Train and eval seed ranges are
disjoint, and gst-env's published held-out range (9000-9999) is kept out of training.
"""

import hashlib
import json
from collections.abc import Iterable
from typing import Any

from gst_env.cycle import SUMMARY_TOOL, TOOLS, CycleSession, generate_cycle_task
from gst_env.expert import Expert
from gst_env.generator import generate_task
from gst_env.tools import FilingSession

from halo_gst.env import SYSTEM_PROMPT, build_registry, registry_from_specs
from halo_gst.golden import golden_turns

TRAIN_SEEDS = [*range(0, 9_000), *range(10_000, 51_000)]  # 50,000 seeds, gst-env's held-out 9000-9999 excluded
SFT_SEEDS = range(0, 5_000)
EVAL_SEEDS = range(1_000_000, 1_000_300)
# The monthly cycle tier: its own seed space (a different generator), gst-env's held-out 9000-9999 kept out.
CYCLE_TRAIN_SEEDS = [*range(0, 9_000), *range(10_000, 20_000)]
CYCLE_SFT_SEEDS = range(0, 2_000)
CYCLE_EVAL_SEEDS = range(1_100_000, 1_100_200)
# Fresh items for the judges' contamination check: never built into any split here.
FRESH_SEED_START = 2_000_000

_MIX = ("easy", "medium", "medium", "hard", "hard")  # 20/40/40


def difficulty_for(seed: int) -> str:
    return _MIX[seed % len(_MIX)]


def prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        difficulty = difficulty_for(seed)
        rows.append(
            {
                "prompt": FilingSession(generate_task(seed, difficulty)).instructions(),
                "seed": seed,
                "difficulty": difficulty,
            }
        )
    return rows


def task_fingerprint(seed: int, difficulty: str) -> str:
    """The task's content without its ids: two seeds that drew the same books share it."""
    task = generate_task(seed, difficulty)
    books = sorted(
        (
            i.kind,
            i.counterparty_gstin or "",
            i.counterparty_state,
            i.taxable_value,
            i.rate,
            i.category or "",
            i.reverse_charge,
        )
        for i in task.invoices
    )
    payload = json.dumps([task.filer_gstin, books, task.opening_credit], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _reason(turn: list[tuple[str, dict]]) -> str:
    names = {name for name, _ in turn}
    if names == {"submit_return"}:
        return "Every invoice, the ledger and each purchase category are read; filing the computed return."
    parts = []
    if "list_invoices" in names:
        parts.append("list the invoices")
    if "get_invoice" in names:
        parts.append("read invoice details")
    if "get_credit_ledger" in names:
        parts.append("check the credit ledger")
    if "describe_category" in names:
        parts.append("look up purchase categories")
    return "Next: " + ", ".join(parts) + "."


def _message(role: str, content: str, tool_calls: list | None = None, tool_call_id: str | None = None) -> dict:
    # One key set for every message, so the column is one Arrow struct.
    return {"role": role, "content": content, "tool_calls": tool_calls, "tool_call_id": tool_call_id}


def sft_row(seed: int) -> dict[str, Any]:
    """The expert's episode on ``seed`` as an OpenAI-format chat, tool replies produced by the real tools."""
    difficulty = difficulty_for(seed)
    task = generate_task(seed, difficulty)
    session = FilingSession(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    for t, turn in enumerate(golden_turns(task)):
        calls = [
            {"id": f"call_{t}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(turn)
        ]
        messages.append(_message("assistant", _reason(turn), tool_calls=calls))
        for call, (name, args) in zip(calls, turn, strict=True):
            messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call["id"]))
    if not (session.result and session.result["passed"]):
        raise AssertionError(f"expert failed seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Filed GSTR-3B for {task.period}."))
    return {
        "messages": messages,
        "tools": json.dumps(build_registry().to_openai_tools()),
        "seed": seed,
        "difficulty": difficulty,
        "task_id": task.task_id,
    }


def rows_digest(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()


def cycle_client_summary(seed: int) -> bool:
    """Half the cycle episodes end with a graded message to the client."""
    return seed % 2 == 0


def cycle_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        summary = cycle_client_summary(seed)
        rows.append(
            {
                "prompt": CycleSession(generate_cycle_task(seed), summary).instructions(),
                "seed": seed,
                "client_summary": summary,
            }
        )
    return rows


def cycle_sft_row(seed: int) -> dict[str, Any]:
    """The expert's monthly cycle on ``seed``, one call per turn (each step reads the last), with its stated reason."""
    summary = cycle_client_summary(seed)
    task = generate_cycle_task(seed)
    expert = Expert(task, summary)
    session = expert.run()
    if not session.result["passed"]:
        raise AssertionError(f"expert failed cycle seed {seed}: {session.result}")
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    for i, (why, entry) in enumerate(zip(expert.reasons, session.log, strict=True)):
        call_id = f"call_{i}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": entry["name"], "arguments": json.dumps(entry["args"] or {})},
        }
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(entry["result"]), tool_call_id=call_id))
    messages.append(_message("assistant", f"Filed this month's GSTR-1 and GSTR-3B for {task.filer_gstin}."))
    tools = registry_from_specs([*TOOLS, SUMMARY_TOOL] if summary else list(TOOLS)).to_openai_tools()
    return {
        "messages": messages,
        "tools": json.dumps(tools),
        "seed": seed,
        "client_summary": summary,
        "task_id": task.task_id,
    }
