"""The expert's call sequence for one task: read every invoice, the ledger and each purchase category, then file."""

from typing import Any

from gst_env.generator import Task
from gst_env.solver import solve
from gst_env.tools import PAGE_SIZE

Call = tuple[str, dict[str, Any]]


def golden_calls(task: Task) -> list[Call]:
    calls: list[Call] = []
    for kind in ("sale", "purchase"):
        ids = [inv.invoice_id for inv in task.invoices if inv.kind == kind]
        pages = max(1, -(-len(ids) // PAGE_SIZE))
        calls += [("list_invoices", {"kind": kind, "page": page}) for page in range(1, pages + 1)]
        calls += [("get_invoice", {"invoice_id": invoice_id}) for invoice_id in ids]
    calls.append(("get_credit_ledger", {}))
    categories = sorted({inv.category for inv in task.invoices if inv.kind == "purchase" and inv.category})
    calls += [("describe_category", {"category": category}) for category in categories]
    calls.append(("submit_return", {"gstr3b": solve(task)}))
    return calls


def golden_turns(task: Task, per_turn: int = 5) -> list[list[Call]]:
    """The same calls batched as a model would make them, ``per_turn`` to a turn; the submit stands alone."""
    *reads, submit = golden_calls(task)
    turns = [reads[i : i + per_turn] for i in range(0, len(reads), per_turn)]
    return [*turns, [submit]]
