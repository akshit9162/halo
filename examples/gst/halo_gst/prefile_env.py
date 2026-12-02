"""E3 pre-filing review as a Halo environment (``environment_type: gst_prefile``).

A junior has drafted the client's GSTR-3B (official layout) with one to three realistic mistakes. The agent reads the
registers, GSTR-2B and the draft, then submits each cell it finds wrong with the correct value. The truth is gst-env's
pre-filing check against the client's true books; the reward pays for fixing the wrong cells (minus any right cell it
breaks) and for naming exactly the wrong cells.
"""

import copy
import json
import random
from dataclasses import dataclass, field
from typing import Any

from gst_env.books import Books, from_cycle_task
from gst_env.cycle import generate_cycle_task
from gst_env.gstr3b import BY_ID, INTER_STATE_B2C, TABLES, cells, compute, section
from gst_env.prefile import _rs, check
from gst_env.rules import BLOCKED_CATEGORIES, HOME_STATE, STATES

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs

PREFILE_ENVIRONMENT_TYPE = "gst_prefile"
FIX_WEIGHT, FLAG_WEIGHT = 0.6, 0.4
MUTATIONS = (
    "blocked_claimed",  # section 17(5) or personal-use credit left in 4A(5) without the 4B(1) reversal
    "unreceived_claimed",  # credit taken before the goods arrived (section 16(2)(b))
    "sale_omitted",  # an invoice left out of 3.1(a)
    "rcm_missed",  # reverse-charge purchase treated as a normal one: no 3.1(d), no 4A(3)
    "wrong_state",  # place of supply mixed up: IGST charged as CGST+SGST or the reverse
    "value_typo",  # two digits of a sale's taxable value swapped
    "opening_credit_ignored",  # cash computed without the credit ledger's opening balance
)
_SALT = 0x3E3

INSTRUCTIONS = """You review GST returns at a CA firm. A junior has drafted GSTR-3B for client {gstin} ({state}) for
period {period}. Check the draft against the client's sales register, purchase register, GSTR-2B and credit ledger,
then submit every cell that is wrong, with its correct value, using submit_review. Name only cells that are wrong.

How the firm prepares GSTR-3B: a GSTR-2B document gives credit in 4A(5) only when it matches a purchase in the
register (same supplier and invoice number, taxable value within Rs 1) and the goods or services were received this
month; blocked credit (section 17(5) categories, or not for business use) is accepted and then reversed in 4B(1);
reverse-charge purchases go to 3.1(d), are paid in cash and claimed in 4A(3); 4C = 4A - 4B; cash in 6.1 is the
liability left after setting off the opening credit plus 4C as per Rule 88A (IGST credit first), plus the
reverse-charge tax. Cells: table ids 3.1(a), 3.1(c), 3.1(d), 4A(3), 4A(5), 4B(1), 4B(2), 4C, 6.1 with fields txval,
iamt, camt, samt; table 3.2 with field "<place of supply>.txval" or "<place of supply>.iamt".
Blocked categories: {blocked}. State codes: {states}. Amounts are rupees; Rs 1 tolerance."""

_CELL = {
    "type": "object",
    "properties": {"table": {"type": "string"}, "field": {"type": "string"}, "value": {"type": "number"}},
    "required": ["table", "field", "value"],
}
_NO_ARGS = {"type": "object", "properties": {}, "required": []}
TOOLS = [
    {"name": "get_draft", "description": "The junior's draft GSTR-3B (GSTN JSON layout).", "input_schema": _NO_ARGS},
    {"name": "get_sales_register", "description": "The client's sales register.", "input_schema": _NO_ARGS},
    {
        "name": "get_purchase_register",
        "description": "The client's purchase register, with the client's confirmations (received, business use).",
        "input_schema": _NO_ARGS,
    },
    {"name": "get_gstr2b", "description": "Supplier uploads in GSTR-2B for the period.", "input_schema": _NO_ARGS},
    {
        "name": "get_opening_credit",
        "description": "Electronic credit ledger balance at the start of the period.",
        "input_schema": _NO_ARGS,
    },
    {
        "name": "submit_review",
        "description": "Submit every wrong cell with its correct value. Ends the task.",
        "input_schema": {
            "type": "object",
            "properties": {"corrections": {"type": "array", "items": _CELL}},
            "required": ["corrections"],
        },
    },
]


@dataclass
class PrefileTask:
    task_id: str
    books: Books  # the truth
    categories: dict[str, str]  # purchase id -> category
    business_use: dict[str, bool]
    draft: dict
    junior: Books  # the books as the junior read them
    mutations: list[tuple[str, str]] = field(default_factory=list)  # (kind, document or "-")
    wrong_cells: frozenset[tuple[str, str]] = frozenset()


def _failing(books: Books, draft: dict) -> set[tuple[str, str]]:
    return {(r["table"], r["field"]) for r in check(books, draft)["tables"] if r["status"] == "fail"}


def _swap_digits(value: float, rng: random.Random) -> float | None:
    digits = list(str(int(value)))
    pairs = [i for i in range(len(digits) - 1) if digits[i] != digits[i + 1] and (i or digits[i + 1] != "0")]
    if not pairs:
        return None
    i = rng.choice(pairs)
    digits[i], digits[i + 1] = digits[i + 1], digits[i]
    return int("".join(digits))


def _candidates(books: Books) -> list[tuple[str, int]]:
    out = [("blocked_claimed", i) for i, p in enumerate(books.purchases) if p.blocked]
    out += [("unreceived_claimed", i) for i, p in enumerate(books.purchases) if not p.received]
    out += [("rcm_missed", i) for i, p in enumerate(books.purchases) if p.reverse_charge]
    out += [(k, i) for i in range(len(books.sales)) for k in ("sale_omitted", "wrong_state", "value_typo")]
    if any(books.opening_credit.values()):
        out.append(("opening_credit_ignored", -1))
    return out


def _apply(books: Books, kind: str, i: int, rng: random.Random) -> str | None:
    """Mutate the junior's copy of the books in place; the document it touched, or None if it does not apply."""
    if kind == "opening_credit_ignored":
        books.opening_credit = dict.fromkeys(books.opening_credit, 0)
        return "-"
    if kind in ("blocked_claimed", "unreceived_claimed", "rcm_missed"):
        p = books.purchases[i]
        p.blocked, p.received, p.reverse_charge = (
            (False, p.received, p.reverse_charge)
            if kind == "blocked_claimed"
            else (p.blocked, True, p.reverse_charge)
            if kind == "unreceived_claimed"
            else (p.blocked, p.received, False)
        )
        return p.invoice_id
    s = books.sales[i]
    if kind == "sale_omitted":
        del books.sales[i]
    elif kind == "wrong_state":
        s.place_of_supply = (
            rng.choice([c for c in STATES if c != HOME_STATE]) if s.place_of_supply == HOME_STATE else HOME_STATE
        )
    else:
        typo = _swap_digits(s.taxable_value, rng)
        if typo is None:
            return None
        s.taxable_value = typo
    return s.invoice_id


def generate_prefile_task(seed: int) -> PrefileTask:
    cycle = generate_cycle_task(seed)
    books = from_cycle_task(cycle)
    rng = random.Random(seed ^ _SALT)
    junior = copy.deepcopy(books)
    mutations: list[tuple[str, str]] = []
    want = 1 + rng.randrange(3)
    pool: dict[str, list[int]] = {}
    for kind, i in _candidates(books):
        pool.setdefault(kind, []).append(i)
    wrong: set[tuple[str, str]] = set()
    while len(mutations) < want and pool:
        kind = rng.choice(sorted(pool))  # the kind first, so rare legal mistakes are as common as sales slips
        i = pool[kind].pop(rng.randrange(len(pool[kind])))
        if not pool[kind]:
            del pool[kind]
        index = i
        if kind in ("sale_omitted", "wrong_state", "value_typo"):  # sales shift once one is omitted
            invoice = books.sales[i].invoice_id
            ids = [x.invoice_id for x in junior.sales]
            if invoice not in ids or any(m[1] == invoice for m in mutations):
                continue
            index = ids.index(invoice)
        trial = copy.deepcopy(junior)
        doc = _apply(trial, kind, index, rng)
        if doc is None:
            continue
        failing = _failing(books, compute(trial).ret)
        if failing and failing != wrong:
            junior, wrong = trial, failing
            mutations.append((kind, doc))
    return PrefileTask(
        task_id=f"prefile-{seed}",
        books=books,
        categories={p.invoice_id: p.category for p in cycle.purchases},
        business_use={pid: f["business_use"] for pid, f in cycle.client_facts.items()},
        draft=compute(junior).ret,
        junior=junior,
        mutations=mutations,
        wrong_cells=frozenset(wrong),
    )


def explain_mutation(task: PrefileTask, kind: str, doc: str) -> str:
    """What went wrong, in the words a reviewer would use, read off the registers (never off the answer)."""
    if kind == "opening_credit_ignored":
        bal = ", ".join(f"{h.upper()} {_rs(v)}" for h, v in task.books.opening_credit.items() if v)
        return f"The cash in 6.1 ignores the opening credit ledger balance ({bal}), which must be set off first."
    if kind in ("blocked_claimed", "unreceived_claimed", "rcm_missed"):
        if kind == "rcm_missed":
            return (
                f"{doc} is a reverse-charge purchase: its tax belongs in 3.1(d), is paid in cash and is claimed "
                f"in 4A(3); the draft treated it as a normal purchase."
            )
        if kind == "unreceived_claimed":
            return (
                f"{doc} was not received this month, so no credit is available for it yet (section 16(2)(b)); "
                f"it stays pending in IMS and out of 4A(5)."
            )
        why = (
            f"category {task.categories[doc]} is blocked under section 17(5)"
            if task.categories.get(doc) in BLOCKED_CATEGORIES
            else "the client confirmed it is not for business use"
        )
        return f"{doc}: {why}, so its credit must be reversed in 4B(1); the draft kept it as available ITC."
    sale = next(x for x in task.books.sales if x.invoice_id == doc)
    if kind == "sale_omitted":
        return (
            f"{doc} ({_rs(sale.taxable_value)} at {sale.rate:g}%, place of supply {sale.place_of_supply}) "
            f"is in the sales register but missing from the draft."
        )
    junior = next(x for x in task.junior.sales if x.invoice_id == doc)
    if kind == "wrong_state":
        intra = sale.place_of_supply == task.books.home_state
        return (
            f"{doc} is supplied to {sale.place_of_supply} ({STATES[sale.place_of_supply]}), so it is "
            f"{'CGST+SGST' if intra else 'IGST'}, but the draft charged {'IGST' if intra else 'CGST+SGST'}."
        )
    return (
        f"{doc} is {_rs(sale.taxable_value)} in the sales register but the draft used "
        f"{_rs(junior.taxable_value)} (two digits swapped)."
    )


def golden_corrections(task: PrefileTask) -> list[dict[str, Any]]:
    want = cells(compute(task.books).ret)
    return [{"table": t, "field": f, "value": want[t].get(f, 0)} for t, f in sorted(task.wrong_cells)]


def _patch(draft: dict, table: str, field_: str, value: float) -> None:
    if table == INTER_STATE_B2C:
        pos, _, f = field_.partition(".")
        if f not in ("txval", "iamt") or pos not in STATES:
            raise ValueError(f"3.2 fields are '<state code>.txval' or '<state code>.iamt', not {field_!r}")
        rows = draft["inter_sup"]["unreg_details"]
        row = next((r for r in rows if str(r.get("pos")) == pos), None)
        if row is None:
            row = {"pos": pos, "txval": 0, "iamt": 0}
            rows.append(row)
        row[f] = value
        return
    t = BY_ID.get(table)
    if t is None or not t.modelled or field_ not in t.fields:
        valid = ", ".join(x.id for x in TABLES if x.modelled)
        raise ValueError(f"no cell {table} {field_}; tables are {valid}, {INTER_STATE_B2C}")
    section(draft, t.path)[field_] = value


class PrefileSession:
    """Tools return dicts; errors come back as {"error": ...} and do not end the task."""

    def __init__(self, task: PrefileTask):
        self.task = task
        self.log: list[dict] = []
        self.result: dict | None = None

    @property
    def done(self) -> bool:
        return self.result is not None

    def instructions(self) -> str:
        b = self.task.books
        return INSTRUCTIONS.format(
            gstin=b.gstin,
            state=STATES[b.home_state],
            period=b.period,
            blocked=", ".join(BLOCKED_CATEGORIES),
            states=", ".join(f"{k} {v}" for k, v in STATES.items()),
        )

    def call(self, name: str, args: dict | None) -> dict:
        out = self._dispatch(name, args)
        self.log.append({"name": name, "args": args, "result": out})
        return out

    def _dispatch(self, name: str, args: dict | None) -> dict:
        if not isinstance(args, dict):
            return {"error": "arguments were not valid JSON"}
        if self.done:
            return {"error": "the review is already submitted"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return {"error": f"bad arguments: {e}"}

    def _t_get_draft(self) -> dict:
        return {"draft": copy.deepcopy(self.task.draft)}

    def _t_get_sales_register(self) -> dict:
        return {
            "sales": [
                {
                    "invoice_id": s.invoice_id,
                    "customer_gstin": s.customer_gstin,
                    "place_of_supply": s.place_of_supply,
                    "taxable_value": s.taxable_value,
                    "rate": s.rate,
                }
                for s in self.task.books.sales
            ]
        }

    def _t_get_purchase_register(self) -> dict:
        t = self.task
        return {
            "purchases": [
                {
                    "invoice_id": p.invoice_id,
                    "supplier_gstin": p.supplier_gstin,
                    "place_of_supply": p.place_of_supply,
                    "taxable_value": p.taxable_value,
                    "rate": p.rate,
                    "category": t.categories.get(p.invoice_id, ""),
                    "reverse_charge": p.reverse_charge,
                    "received": p.received,
                    "business_use": t.business_use.get(p.invoice_id, True),
                }
                for p in t.books.purchases
            ]
        }

    def _t_get_gstr2b(self) -> dict:
        return {
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "supplier_gstin": d.supplier_gstin,
                    "invoice_no": d.invoice_no,
                    "taxable_value": d.taxable_value,
                    "tax": d.tax,
                }
                for d in self.task.books.gstr2b
                if not d.reverse_charge
            ]
        }

    def _t_get_opening_credit(self) -> dict:
        return {"opening_credit": dict(self.task.books.opening_credit)}

    def _t_submit_review(self, corrections: Any) -> dict:
        if isinstance(corrections, str):
            corrections = json.loads(corrections)
        if not isinstance(corrections, list):
            raise ValueError("corrections must be a list of {table, field, value}")
        corrected = copy.deepcopy(self.task.draft)
        named: dict[tuple[str, str], float] = {}
        for c in corrections:
            key = (str(c["table"]), str(c["field"]))
            value = float(c["value"])
            _patch(corrected, *key, value)
            named[key] = value
        self.result = self._grade(corrected, set(named))
        return {"submitted": True, "passed": self.result["passed"]}

    def _grade(self, corrected: dict, named: set[tuple[str, str]]) -> dict:
        wrong = set(self.task.wrong_cells)
        report = check(self.task.books, corrected)
        still = {(r["table"], r["field"]) for r in report["tables"] if r["status"] == "fail"}
        fixed, broken = len(wrong - still), len(still - wrong)
        fix = max(0.0, (fixed - broken) / len(wrong))
        hit = len(named & wrong)
        f1 = 2 * hit / (len(named) + len(wrong)) if named or wrong else 1.0
        draft_cells, want = cells(self.task.draft), cells(report["expected"])
        fields = {
            f"{t}.{f}": {
                "expected": want.get(t, {}).get(f, 0),
                "draft": draft_cells.get(t, {}).get(f, 0),
                "wrong_in_draft": (t, f) in wrong,
                "named": (t, f) in named,
                "right_after": (t, f) not in still,
            }
            for t, f in sorted(wrong | named | still)
        }
        return {
            "reward": round(FIX_WEIGHT * fix + FLAG_WEIGHT * f1, 6),
            "passed": bool(report["passed"]),
            "fields": fields,
        }


def prefile_row(seed: int) -> dict[str, Any]:
    return {"prompt": PrefileSession(generate_prefile_task(seed)).instructions(), "seed": seed}


class GstPrefileEnvironment(GstEnvironment):
    DEFAULT_MAX_TURNS = 16

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(TOOLS)

    def _new_session(self, context: dict[str, Any]) -> PrefileSession | None:
        seed = self._seed(context)
        return None if seed is None else PrefileSession(generate_prefile_task(seed))


def make_prefile_environment(config: dict[str, Any]) -> GstPrefileEnvironment:
    return GstPrefileEnvironment(**config)
