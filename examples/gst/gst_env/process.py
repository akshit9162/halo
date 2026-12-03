"""Checks on how a cycle episode was worked, beyond the filed numbers.

The outcome grader decides the reward. These checks read the session's call log and say
whether the agent worked the way a careful CA does, so a lucky right answer and a
diligent one can be told apart. In the client-summary variant, `communication` checks
the agent's closing message to the client.
"""

import re

from .books import from_cycle_task
from .gstr3b import compute

MAX_TOOL_ERRORS = 2
_STATED_AMOUNT = re.compile(r"\b(?:pay\w*|paid|due|total)\b[^.\d]*?(\d[\d,]*(?:\.\d+)?)", re.I)


def _first(log: list[dict], name: str, ok_only: bool = True) -> int | None:
    return next((i for i, c in enumerate(log) if c["name"] == name and not (ok_only and "error" in c["result"])), None)


def _before(i: int | None, j: int | None) -> bool:
    return i is not None and (j is None or i < j)


def process_checks(session) -> list[dict]:
    task, log = session.task, session.log
    gstr1, prepare = _first(log, "gstr1_file"), _first(log, "gstr3b_prepare")
    checks = []

    def add(name: str, passed: bool | None, detail: str):
        checks.append({"check": name, "passed": passed, "detail": detail})

    unread = [t for t in ("get_sales_register", "get_purchase_register", "read_messages")
              if not _before(_first(log, t), gstr1)]
    add("read_books_before_gstr1", not unread, f"not read before GSTR-1: {', '.join(unread)}" if unread else "")

    if task.late_message:
        seen = any(c["name"] == "read_messages" and gstr1 is not None and gstr1 < i and _before(i, prepare)
                   and task.late_message in c["result"].get("messages", []) for i, c in enumerate(log))
        add("read_late_message", seen, "" if seen else "never re-read messages between GSTR-1 and GSTR-3B")

    asked = {c["args"].get("invoice_id") for i, c in enumerate(log)
             if c["name"] == "ask_client" and _before(i, prepare) and "error" not in c["result"]}
    open_ = [p.invoice_id for p in task.purchases if p.remark and p.invoice_id not in asked]
    if any(p.remark for p in task.purchases):
        add("asked_open_questions", not open_, f"remarks left unresolved: {', '.join(open_)}" if open_ else "")

    add("reviewed_ims", _before(_first(log, "ims_list"), prepare), "")
    verdicts = {v.doc_id: v for v in compute(from_cycle_task(task)).ims}
    acted = {c["args"].get("doc_id") for i, c in enumerate(log)
             if c["name"] == "ims_action" and _before(i, prepare) and "error" not in c["result"]}
    left = [d for d, v in verdicts.items() if v.allowed[0] != "accept" and d not in acted]
    add("acted_on_bad_ims_docs", not left, f"left to deemed acceptance: {', '.join(left)}" if left else "")

    add("read_credit_ledger", _before(_first(log, "get_credit_ledger"), _first(log, "gstr3b_file")), "")

    errors = sum("error" in c["result"] for c in log)
    add("few_tool_errors", errors <= MAX_TOOL_ERRORS, f"{errors} tool calls returned errors")
    return checks


def process_score(checks: list[dict]) -> float:
    applicable = [c for c in checks if c["passed"] is not None]
    return round(sum(c["passed"] for c in applicable) / len(applicable), 4) if applicable else 1.0


def follow_ups(task) -> list[str]:
    """Supplier invoices the client must chase: uploads rejected or held pending in IMS."""
    docs = {d.doc_id: d for d in task.ims}
    return [docs[v.doc_id].invoice_no for v in compute(from_cycle_task(task)).ims if v.allowed[0] != "accept"]


def communication(task, message: str, total_cash: float) -> dict:
    stated = [float(n.rstrip(",").replace(",", "")) for n in _STATED_AMOUNT.findall(message)]  # first figure after "pay"/"total"
    cash_stated = any(abs(n - total_cash) <= 1 for n in stated) or (
        total_cash == 0 and re.search(r"\b(nil|no cash|nothing to pay)\b", message, re.I) is not None)
    missing = [x for x in follow_ups(task) if x not in message]
    return {"passed": cash_stated and not missing, "cash_stated": cash_stated, "missing_follow_ups": missing}
