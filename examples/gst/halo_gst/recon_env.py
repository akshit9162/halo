"""E6 GSTR-2B reconciliation as a Halo environment (``environment_type: gst_recon``).

The agent matches the client's purchase register (Tally CSV) against the GSTR-2B the portal generated, gives every
supplier document a status and its IMS action, and lists the purchases missing from GSTR-2B with the credit they put
at risk. Documents are graded against gst-env's IMS verdicts; only the items that matter count.
"""

import json
from dataclasses import dataclass
from typing import Any

from gst_env.books import Books, Purchase, match_key, split_tax
from gst_env.gstr3b import compute
from gst_env.prefile import _rs
from gst_env.rules import STATES

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs
from halo_gst.import_env import generate_import_task

RECON_ENVIRONMENT_TYPE = "gst_recon"
STATUSES = ("matched", "blocked", "value_mismatch", "not_received", "not_in_books")
ACTIONS = ("accept", "reject", "pending")
TOLERANCE = 1.0

INSTRUCTIONS = """You work for a CA firm and are reconciling GSTR-2B with the purchase register for client {gstin} ({state})
for period {period}, before the client acts in IMS. Read purchases.csv (exported from Tally) and gstr2b.json (from the
GST portal), then submit the reconciliation with submit_reconciliation.

A GSTR-2B document matches a purchase when the supplier GSTIN and invoice number agree, ignoring case and separators
(suppliers write "inv/12" for "INV-12"). Give every GSTR-2B document one status and the IMS action for it:
- matched: taxable value within Rs 1 and the goods or services received; accept.
- blocked: matches, but the purchase is on a ledger where credit is barred by section 17(5) or is not for business
  use; accept (the credit is reversed in GSTR-3B 4B(1)).
- value_mismatch: the supplier's taxable value differs from the register by more than Rs 1; reject, or keep pending
  while the supplier amends it.
- not_received: matches, but the register says not received yet (section 16(2)(b)); pending.
- not_in_books: no matching purchase in the register; reject.
missing_in_gstr2b lists the register's invoice numbers (as the register writes them) that no GSTR-2B document matches;
reverse-charge purchases are never in GSTR-2B and are left out. itc_at_risk is the total tax (IGST + CGST + SGST) on
those missing purchases. Amounts are rupees; Rs 1 tolerance.

submit_reconciliation takes {{"documents": [{{"supplier_gstin", "invoice_no", "status", "ims_action"}}, ...],
"missing_in_gstr2b": [...], "itc_at_risk": number}}."""

_NO_ARGS = {"type": "object", "properties": {}, "required": []}
TOOLS = [
    {
        "name": "list_files",
        "description": "The client's files for the period, with their sizes.",
        "input_schema": _NO_ARGS,
    },
    {
        "name": "read_file",
        "description": "The full text of one file.",
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "submit_reconciliation",
        "description": "Submit the reconciliation. Ends the task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "documents": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "supplier_gstin": {"type": "string"},
                            "invoice_no": {"type": "string"},
                            "status": {"type": "string", "enum": list(STATUSES)},
                            "ims_action": {"type": "string", "enum": list(ACTIONS)},
                        },
                        "required": ["supplier_gstin", "invoice_no", "status", "ims_action"],
                    },
                },
                "missing_in_gstr2b": {"type": "array", "items": {"type": "string"}},
                "itc_at_risk": {"type": "number"},
            },
            "required": ["documents", "missing_in_gstr2b", "itc_at_risk"],
        },
    },
]


@dataclass
class ReconTask:
    task_id: str
    books: Books  # the truth
    files: dict[str, str]
    supplier_spelling: dict[str, str]  # register invoice id -> the supplier's spelling in GSTR-2B
    ledgers: dict[str, str]  # purchase id -> Tally ledger


def generate_recon_task(seed: int) -> ReconTask:
    base = generate_import_task(seed)
    files = {n: base.files[n] for n in ("purchases.csv", "gstr2b.json")}
    return ReconTask(f"recon-{seed}", base.books, files, base.supplier_spelling, base.ledgers)


def _tax_total(p: Purchase, home: str) -> float:
    return sum(split_tax(p.taxable_value, p.rate, p.place_of_supply == home).values())


@dataclass
class _Truth:
    documents: dict[tuple[str, str], tuple[dict, tuple[str, ...], Purchase | None]]  # key -> (row, allowed, purchase)
    missing: list[Purchase]


def _truth(task: ReconTask) -> _Truth:
    b = task.books
    by_key = {match_key(p.supplier_gstin, p.invoice_id): p for p in b.purchases if not p.reverse_charge}
    docs = [d for d in b.gstr2b if not d.reverse_charge]
    out = {}
    for d, v in zip(docs, compute(b).ims, strict=True):
        key = match_key(d.supplier_gstin, d.invoice_no)
        p = by_key.get(key)
        if p is None:
            status = "not_in_books"
        elif abs(d.taxable_value - p.taxable_value) > TOLERANCE:
            status = "value_mismatch"
        elif not p.received:
            status = "not_received"
        else:
            status = "blocked" if p.blocked else "matched"
        row = {
            "supplier_gstin": d.supplier_gstin,
            "invoice_no": d.invoice_no,
            "status": status,
            "ims_action": v.allowed[0],
        }
        out[key] = (row, v.allowed, p)
    missing = [p for k, p in by_key.items() if k not in out]
    return _Truth(out, missing)


def golden_reconciliation(task: ReconTask) -> dict:
    t = _truth(task)
    home = task.books.home_state
    return {
        "documents": [row for row, _, _ in t.documents.values()],
        "missing_in_gstr2b": [p.invoice_id for p in t.missing],
        "itc_at_risk": sum(_tax_total(p, home) for p in t.missing),
    }


def _invoice_key(x: Any) -> str:
    return match_key(None, str(x))[1]


def grade_reconciliation(task: ReconTask, rec: dict) -> dict:
    """Share of the items that matter that are right: every exception document, every document the filing gets wrong
    (including invented and omitted ones), every missing purchase either side names, and the amount at risk."""
    t = _truth(task)
    filed = {match_key(str(d["supplier_gstin"]), str(d["invoice_no"])): d for d in rec["documents"]}
    wrong, right = [], 0
    for key, (row, allowed, _) in t.documents.items():
        got = filed.get(key)
        ok = got is not None and got["status"] == row["status"] and got["ims_action"] in allowed
        if not ok:
            wrong.append(
                f"{row['supplier_gstin']}/{row['invoice_no']}: expected {row['status']}/{allowed[0]}, "
                f"filed {got['status'] + '/' + got['ims_action'] if got else 'nothing'}"
            )
        elif row["status"] != "matched":
            right += 1
    wrong += [
        f"{d['supplier_gstin']}/{d['invoice_no']}: not in GSTR-2B" for k, d in filed.items() if k not in t.documents
    ]
    want = {_invoice_key(p.invoice_id) for p in t.missing}
    named = {_invoice_key(x) for x in rec["missing_in_gstr2b"]}
    right += len(want & named)
    wrong += [f"missing_in_gstr2b: {x}" for x in sorted(want ^ named)]
    risk = sum(_tax_total(p, task.books.home_state) for p in t.missing)
    filed_risk = float(rec.get("itc_at_risk") or 0)
    if abs(filed_risk - risk) > TOLERANCE:
        wrong.append(f"itc_at_risk: expected {risk:g}, filed {filed_risk:g}")
    elif risk:
        right += 1
    items = right + len(wrong)
    return {
        "reward": round(right / items, 6) if items else 1.0,
        "passed": not wrong,
        "fields": {f"wrong.{i}": w for i, w in enumerate(wrong[:40])},
    }


def recon_notes(task: ReconTask) -> str:
    """The working a reviewer would write before submitting, from the files alone."""
    t, home = _truth(task), task.books.home_state
    out = ["Working:"]
    docs = {match_key(d.supplier_gstin, d.invoice_no): d for d in task.books.gstr2b}
    for key, (row, _, p) in t.documents.items():
        d = docs[key]
        spelled = task.supplier_spelling.get(d.invoice_no, d.invoice_no)
        name = f"{spelled} from {d.supplier_gstin}" + (
            f" (register {d.invoice_no})" if spelled != d.invoice_no else ""
        )
        why = {
            "matched": "matches the register: accept",
            "blocked": f"matches, but ledger '{task.ledgers.get(p.invoice_id, '')}' bars the credit under section "
            f"17(5): accept, reverse in 4B(1)"
            if p
            else "",
            "value_mismatch": f"supplier uploaded {_rs(d.taxable_value)}, register says "
            f"{_rs(p.taxable_value) if p else ''}: reject until the supplier amends it",
            "not_received": "register says not received yet (section 16(2)(b)): keep pending, claim next period",
            "not_in_books": "no such purchase in the register: reject and ask the supplier",
        }[row["status"]]
        out.append(f"- {name}: {why}.")
    for p in t.missing:
        out.append(
            f"- {p.invoice_id} from {p.supplier_gstin} is in the register but not in GSTR-2B: "
            f"{_rs(_tax_total(p, home))} of credit at risk until the supplier uploads it."
        )
    if t.missing:
        out.append(f"- Credit at risk in all: {_rs(sum(_tax_total(p, home) for p in t.missing))}.")
    return "\n".join(out)


class ReconSession:
    """Tools return dicts; errors come back as {"error": ...} and do not end the task."""

    def __init__(self, task: ReconTask):
        self.task = task
        self.log: list[dict] = []
        self.result: dict | None = None

    @property
    def done(self) -> bool:
        return self.result is not None

    def instructions(self) -> str:
        b = self.task.books
        return INSTRUCTIONS.format(gstin=b.gstin, state=STATES[b.home_state], period=b.period)

    def call(self, name: str, args: dict | None) -> dict:
        out = self._dispatch(name, args)
        self.log.append({"name": name, "args": args, "result": out})
        return out

    def _dispatch(self, name: str, args: dict | None) -> dict:
        if not isinstance(args, dict):
            return {"error": "arguments were not valid JSON"}
        if self.done:
            return {"error": "the reconciliation is already submitted"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return {"error": f"bad arguments: {e}"}

    def _t_list_files(self) -> dict:
        return {"files": [{"name": n, "bytes": len(t.encode())} for n, t in self.task.files.items()]}

    def _t_read_file(self, name: str) -> dict:
        if name not in self.task.files:
            raise ValueError(f"no file {name!r}; the files are {sorted(self.task.files)}")
        return {"name": name, "text": self.task.files[name]}

    def _t_submit_reconciliation(self, documents: Any, missing_in_gstr2b: Any, itc_at_risk: Any = 0) -> dict:
        documents, missing = (json.loads(x) if isinstance(x, str) else x for x in (documents, missing_in_gstr2b))
        if not isinstance(documents, list) or not isinstance(missing, list):
            raise ValueError("documents and missing_in_gstr2b must be lists")
        for d in documents:
            if d.get("status") not in STATUSES or d.get("ims_action") not in ACTIONS:
                raise ValueError(f"each document needs status in {STATUSES} and ims_action in {ACTIONS}: {d}")
            if not d.get("supplier_gstin") or not d.get("invoice_no"):
                raise ValueError(f"each document needs supplier_gstin and invoice_no: {d}")
        rec = {"documents": documents, "missing_in_gstr2b": missing, "itc_at_risk": float(itc_at_risk or 0)}
        self.result = grade_reconciliation(self.task, rec)
        return {"submitted": True, "passed": self.result["passed"]}


def recon_row(seed: int) -> dict[str, Any]:
    return {"prompt": ReconSession(generate_recon_task(seed)).instructions(), "seed": seed}


class GstReconEnvironment(GstEnvironment):
    DEFAULT_MAX_TURNS = 8

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(TOOLS)

    def _new_session(self, context: dict[str, Any]) -> ReconSession | None:
        seed = self._seed(context)
        return None if seed is None else ReconSession(generate_recon_task(seed))


def make_recon_environment(config: dict[str, Any]) -> GstReconEnvironment:
    return GstReconEnvironment(**config)
