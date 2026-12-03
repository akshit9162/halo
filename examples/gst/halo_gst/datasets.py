"""Seed splits and row builders for the GRPO prompts, the SFT warm start and the eval set.

Rows carry a seed, never an answer: the environment rebuilds the task from it. Train and eval seed ranges are
disjoint, and gst-env's published held-out range (9000-9999) is kept out of training.
"""

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset
from gst_env.cycle import SUMMARY_TOOL, TOOLS, CycleSession, generate_cycle_task
from gst_env.expert import Expert
from gst_env.generator import generate_task
from gst_env.tools import FilingSession

from halo_gst.cycle_env import CYCLE_ENVIRONMENT_TYPE
from halo_gst.env import ENVIRONMENT_TYPE, SYSTEM_PROMPT, build_registry, registry_from_specs
from halo_gst.golden import golden_turns
from halo_gst.gstr1_env import GSTR1_ENVIRONMENT_TYPE, Gstr1Session, generate_gstr1_task, golden_gstr1, gstr1_notes
from halo_gst.gstr1_env import TOOLS as GSTR1_TOOLS
from halo_gst.import_env import (
    IMPORT_ENVIRONMENT_TYPE,
    ImportSession,
    filing_notes,
    generate_import_task,
    golden_return,
)
from halo_gst.import_env import TOOLS as IMPORT_TOOLS
from halo_gst.law_env import LAW_ENVIRONMENT_TYPE, LawSession, generate_law_task
from halo_gst.law_env import TOOLS as LAW_TOOLS
from halo_gst.prefile_env import (
    PREFILE_ENVIRONMENT_TYPE,
    PrefileSession,
    explain_mutation,
    generate_prefile_task,
    golden_corrections,
)
from halo_gst.prefile_env import TOOLS as PREFILE_TOOLS
from halo_gst.recon_env import (
    RECON_ENVIRONMENT_TYPE,
    ReconSession,
    generate_recon_task,
    golden_reconciliation,
    recon_notes,
)
from halo_gst.recon_env import TOOLS as RECON_TOOLS

TRAIN_SEEDS = [*range(0, 9_000), *range(10_000, 51_000)]  # 50,000 seeds, gst-env's held-out 9000-9999 excluded
SFT_SEEDS = range(0, 5_000)
EVAL_SEEDS = range(1_000_000, 1_000_300)
# The monthly cycle tier: its own seed space (a different generator), gst-env's held-out 9000-9999 kept out.
CYCLE_TRAIN_SEEDS = [*range(0, 9_000), *range(10_000, 20_000)]
CYCLE_SFT_SEEDS = range(0, 2_000)
CYCLE_EVAL_SEEDS = range(1_100_000, 1_100_200)
# The pre-filing review tier is built on the cycle task of the same seed, so its seeds share no books with a cycle split.
PREFILE_TRAIN_SEEDS = range(20_000, 40_000)
PREFILE_SFT_SEEDS = range(20_000, 22_000)
PREFILE_EVAL_SEEDS = range(1_200_000, 1_200_200)
# Filing from real-format exports: also built on the cycle task of the same seed, with books of its own.
IMPORT_TRAIN_SEEDS = range(40_000, 60_000)
IMPORT_SFT_SEEDS = range(40_000, 42_000)
IMPORT_EVAL_SEEDS = range(1_300_000, 1_300_200)
GSTR1_TRAIN_SEEDS = range(60_000, 80_000)
GSTR1_SFT_SEEDS = range(60_000, 62_000)
GSTR1_EVAL_SEEDS = range(1_400_000, 1_400_200)
# GSTR-2B reconciliation: built on the cycle task of the same seed, with books no other cycle-based split uses.
RECON_TRAIN_SEEDS = range(80_000, 100_000)
RECON_SFT_SEEDS = range(80_000, 82_000)
RECON_EVAL_SEEDS = range(1_500_000, 1_500_200)
# GST law questions: templated scenarios with their own generator.
LAW_TRAIN_SEEDS = range(100_000, 120_000)
LAW_SFT_SEEDS = range(100_000, 102_000)
HUB_USER = "akshitgupta9162"
SFT_REPOS = tuple(
    f"{HUB_USER}/{name}-sft"
    for name in ("gst3b", "gst-cycle", "gst-prefile", "gst-import", "gst-gstr1", "gst-recon", "gst-law")
)  # the worked examples of every tier, as data/build.py pushes them
# Law questions repeat across seeds (a few templates), so the eval keeps only questions no train seed asks:
# held_out_law_seeds() derives the list, and the file caches it (deriving it costs seconds).
LAW_EVAL_SEEDS = tuple(json.loads(Path(__file__).with_name("law_eval_seeds.json").read_text()))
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


def _amount(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


def prefile_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [{"prompt": PrefileSession(generate_prefile_task(seed)).instructions(), "seed": seed} for seed in seeds]


_PREFILE_READS = (
    ("get_draft", "First the junior's draft."),
    ("get_sales_register", "Now the sales register, to check 3.1 and 3.2."),
    ("get_purchase_register", "The purchase register, with the client's confirmations, for reverse charge and ITC."),
    ("get_gstr2b", "GSTR-2B, to see which credit is available in 4A(5)."),
    ("get_opening_credit", "The opening credit ledger balance, for the cash in 6.1."),
)


def prefile_sft_row(seed: int) -> dict[str, Any]:
    """The reviewer's episode on ``seed``: read everything, then submit every wrong cell with the check's reason."""
    task = generate_prefile_task(seed)
    session = PrefileSession(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    corrections = golden_corrections(task)
    causes = "\n".join(f"- {explain_mutation(task, kind, doc)}" for kind, doc in task.mutations)
    cells_ = "\n".join(f"- {c['table']} {c['field']}: {_amount(c['value'])}" for c in corrections)
    review = f"What the junior got wrong:\n{causes}\nCells to correct ({len(corrections)}):\n{cells_}"
    steps = [
        *((name, why, {}) for name, why in _PREFILE_READS),
        ("submit_review", review, {"corrections": corrections}),
    ]
    for i, (name, why, args) in enumerate(steps):
        call_id = f"call_{i}"
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call_id))
    if not session.result["passed"]:
        raise AssertionError(f"golden review failed prefile seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Review submitted: {len(corrections)} cell(s) corrected."))
    return {
        "messages": messages,
        "tools": json.dumps(registry_from_specs(PREFILE_TOOLS).to_openai_tools()),
        "seed": seed,
        "task_id": task.task_id,
    }


def import_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [{"prompt": ImportSession(generate_import_task(seed)).instructions(), "seed": seed} for seed in seeds]


_IMPORT_READS = (
    ("gstr1.json", "GSTR-1 first, for 3.1(a), 3.1(c) and 3.2."),
    ("purchases.csv", "The purchase register: ledgers, reverse charge and whether goods were received."),
    ("gstr2b.json", "GSTR-2B, to match each supplier upload against the register."),
    ("credit_ledger.json", "The opening credit balance, for the set-off."),
    ("gstr3b_template.json", "The template to fill."),
)


def import_sft_row(seed: int) -> dict[str, Any]:
    """The filer's episode on ``seed``: list and read every file, write the working, file the true return."""
    task = generate_import_task(seed)
    session = ImportSession(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    steps = [
        ("list_files", "Which files did the client send?", {}),
        *(("read_file", why, {"name": name}) for name, why in _IMPORT_READS),
        ("submit_gstr3b", filing_notes(task), {"gstr3b": golden_return(task)}),
    ]
    for i, (name, why, args) in enumerate(steps):
        call_id = f"call_{i}"
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call_id))
    if not session.result["passed"]:
        raise AssertionError(f"golden filing failed import seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Filed GSTR-3B for {task.books.gstin}."))
    return {
        "messages": messages,
        "tools": json.dumps(registry_from_specs(IMPORT_TOOLS).to_openai_tools()),
        "seed": seed,
        "task_id": task.task_id,
    }


def gstr1_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [{"prompt": Gstr1Session(generate_gstr1_task(seed)).instructions(), "seed": seed} for seed in seeds]


def gstr1_sft_row(seed: int) -> dict[str, Any]:
    """The preparer's episode on ``seed``: read the register, write the working, file the true GSTR-1."""
    task = generate_gstr1_task(seed)
    session = Gstr1Session(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    steps = [
        ("get_sales_register", "The sales register first: every invoice, credit note and cancellation.", {}),
        ("submit_gstr1", gstr1_notes(task), {"gstr1": golden_gstr1(task)}),
    ]
    for i, (name, why, args) in enumerate(steps):
        call_id = f"call_{i}"
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call_id))
    if not session.result["passed"]:
        raise AssertionError(f"golden GSTR-1 failed seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Filed GSTR-1 for {task.gstin}."))
    return {
        "messages": messages,
        "tools": json.dumps(registry_from_specs(GSTR1_TOOLS).to_openai_tools()),
        "seed": seed,
        "task_id": task.task_id,
    }


def recon_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [{"prompt": ReconSession(generate_recon_task(seed)).instructions(), "seed": seed} for seed in seeds]


def recon_sft_row(seed: int) -> dict[str, Any]:
    """The reviewer's episode on ``seed``: read both files, write the working, submit the true reconciliation."""
    task = generate_recon_task(seed)
    session = ReconSession(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    steps = [
        ("read_file", "The purchase register first: ledgers, reverse charge and receipt.", {"name": "purchases.csv"}),
        ("read_file", "Then GSTR-2B, to match each supplier upload.", {"name": "gstr2b.json"}),
        ("submit_reconciliation", recon_notes(task), golden_reconciliation(task)),
    ]
    for i, (name, why, args) in enumerate(steps):
        call_id = f"call_{i}"
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call_id))
    if not session.result["passed"]:
        raise AssertionError(f"golden reconciliation failed seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Reconciled GSTR-2B for {task.books.gstin}."))
    return {
        "messages": messages,
        "tools": json.dumps(registry_from_specs(RECON_TOOLS).to_openai_tools()),
        "seed": seed,
        "task_id": task.task_id,
    }


def law_prompt_rows(seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [{"prompt": LawSession(generate_law_task(seed)).instructions(), "seed": seed} for seed in seeds]


def held_out_law_seeds(n: int = 200, start: int = 1_600_000) -> tuple[int, ...]:
    """The first ``n`` seeds from ``start`` whose question no train seed asks, no two asking the same question."""
    seen = {row["prompt"] for row in law_prompt_rows(LAW_TRAIN_SEEDS)}
    seeds: list[int] = []
    seed = start
    while len(seeds) < n:
        prompt = law_prompt_rows([seed])[0]["prompt"]
        if prompt not in seen:
            seen.add(prompt)
            seeds.append(seed)
        seed += 1
    return tuple(seeds)


def law_sft_row(seed: int) -> dict[str, Any]:
    """The answerer's episode on ``seed``: search, read the deciding provision, state the rule and answer with it."""
    task = generate_law_task(seed)
    session = LawSession(task)
    messages = [_message("system", SYSTEM_PROMPT), _message("user", session.instructions())]
    steps = [
        ("search_gst_law", "Find the provision that decides this.", {"query": task.search_query}),
        ("read_provision", "Read it in full.", {"provision": task.citations[0]}),
        ("submit_answer", task.explanation, {"answer": task.answer, "citations": task.citations[:1]}),
    ]
    for i, (name, why, args) in enumerate(steps):
        call_id = f"call_{i}"
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append(_message("assistant", why, tool_calls=[call]))
        messages.append(_message("tool", json.dumps(session.call(name, args)), tool_call_id=call_id))
    if not session.result["passed"]:
        raise AssertionError(f"golden answer failed law seed {seed}: {session.result}")
    messages.append(_message("assistant", f"Answer: {task.answer} ({task.citations[0]})."))
    return {
        "messages": messages,
        "tools": json.dumps(registry_from_specs(LAW_TOOLS).to_openai_tools()),
        "seed": seed,
        "task_id": task.task_id,
    }


# Each tier's train seeds, eval seeds and prompt rows, for the mixed tier's rows.
TIER_ROWS: dict[str, tuple[Sequence[int], Sequence[int], Callable[[Iterable[int]], list[dict[str, Any]]]]] = {
    ENVIRONMENT_TYPE: (TRAIN_SEEDS, EVAL_SEEDS, prompt_rows),
    CYCLE_ENVIRONMENT_TYPE: (CYCLE_TRAIN_SEEDS, CYCLE_EVAL_SEEDS, cycle_prompt_rows),
    PREFILE_ENVIRONMENT_TYPE: (PREFILE_TRAIN_SEEDS, PREFILE_EVAL_SEEDS, prefile_prompt_rows),
    IMPORT_ENVIRONMENT_TYPE: (IMPORT_TRAIN_SEEDS, IMPORT_EVAL_SEEDS, import_prompt_rows),
    GSTR1_ENVIRONMENT_TYPE: (GSTR1_TRAIN_SEEDS, GSTR1_EVAL_SEEDS, gstr1_prompt_rows),
    RECON_ENVIRONMENT_TYPE: (RECON_TRAIN_SEEDS, RECON_EVAL_SEEDS, recon_prompt_rows),
    LAW_ENVIRONMENT_TYPE: (LAW_TRAIN_SEEDS, LAW_EVAL_SEEDS, law_prompt_rows),
}


def mixed_prompt_rows(per_tier: int, split: str) -> list[dict[str, Any]]:
    """``per_tier`` rows from every tier, each stamped with its tier, in a fixed shuffled order. Train draws seeds at
    random from each tier's train seeds; eval takes the first ``per_tier`` eval seeds, so a larger eval extends a
    smaller one."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be train or eval, got {split!r}")
    rng = random.Random(f"gst-mixed-{split}")
    rows = []
    for tier, (train, ev, build) in TIER_ROWS.items():
        seeds = sorted(rng.sample(list(train), per_tier)) if split == "train" else list(ev)[:per_tier]
        rows += [{**row, "tier": tier} for row in build(seeds)]
    rng.shuffle(rows)
    return rows


def to_dataset(rows: list[dict[str, Any]]) -> Dataset:
    """The rows as a Dataset with every row's columns (``Dataset.from_list`` keeps only the first row's); a row
    without a column gets None in it."""
    columns = list(dict.fromkeys(k for row in rows for k in row))
    return Dataset.from_list([{k: row.get(k) for k in columns} for row in rows])
