"""E4 filing from real-format exports as a Halo environment (``environment_type: gst_import``).

The month arrives as the files a CA actually has: the portal's GSTR-1 and GSTR-2B JSON downloads, a purchase register
exported from Tally as CSV (header names, number formats and state spellings vary like real exports; suppliers spell
invoice numbers their own way in GSTR-2B), and the credit ledger. The agent reads them and files GSTR-3B in GSTN's
JSON layout. gst-env's importers read these files back to the true books, and its pre-filing check grades the return.
"""

import copy
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from gst_env.books import Books, from_cycle_task, split_tax
from gst_env.cycle import generate_cycle_task
from gst_env.gstr3b import compute, empty_return
from gst_env.imports import COLUMNS, STATE_CODES
from gst_env.prefile import _rs, check
from gst_env.rules import BLOCKED_CATEGORIES, HOME_STATE, STATES

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs

IMPORT_ENVIRONMENT_TYPE = "gst_import"
B2CL_THRESHOLD = 100_000  # inter-state B2C invoices above Rs 1 lakh are reported invoice-wise in B2CL
_SALT = 0x3E4

LEDGERS = {
    "raw_material": "Raw Material Purchases",
    "office_supplies": "Office Supplies",
    "software_subscription": "Software Subscription",
    "freight_courier": "Courier Charges",
    "machinery": "Plant & Machinery",
    "motor_vehicle": "Motor Car (personal transport)",
    "food_catering": "Food & Beverages",
    "club_membership": "Club Membership",
    "personal_use": "Drawings - Personal Use",
    "legal_services": "Legal Fees (Advocate)",
    "goods_transport_agency": "Freight Inward (GTA)",
    "sponsorship": "Sponsorship Expenses",
    "miscellaneous": "Sundry Expenses",
}
# The firm's mapping of the client's Tally ledgers on which credit is barred; gst-env's importer takes the same map.
BLOCKED_LEDGERS = {
    **{LEDGERS[c]: why for c, why in BLOCKED_CATEGORIES.items()},
}

INSTRUCTIONS = """You work for a CA firm and are filing GSTR-3B for client {gstin} ({state}) for period {period}.
The client's month is in files: the GSTR-1 and GSTR-2B JSON downloaded from the GST portal, the purchase register
exported from Tally (CSV) and the electronic credit ledger. List and read them, then file GSTR-3B with
submit_gstr3b in GSTN's JSON layout: start from gstr3b_template.json and include tax_pmt.paid_cash.

How the firm prepares GSTR-3B: 3.1(a) and 3.2 come from GSTR-1, 3.1(c) from its nil-rated and exempt table. A GSTR-2B
document gives credit in 4A(5) only when it matches a purchase in the register (same supplier GSTIN and invoice number,
ignoring case and separators; taxable value within Rs 1) and the register says the goods or services were received;
credit on a ledger barred by section 17(5) or not for business use is taken in 4A(5) and reversed in 4B(1);
reverse-charge purchases go to 3.1(d), are paid in cash and claimed in 4A(3); 4C = 4A - 4B; cash in 6.1 is the
liability left after setting off the opening credit plus 4C as per Rule 88A (IGST credit first), plus the
reverse-charge tax. Amounts are rupees; Rs 1 tolerance."""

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
        "name": "submit_gstr3b",
        "description": "File GSTR-3B (GSTN JSON layout, with tax_pmt.paid_cash). Ends the task.",
        "input_schema": {"type": "object", "properties": {"gstr3b": {"type": "object"}}, "required": ["gstr3b"]},
    },
]


@dataclass
class ImportTask:
    task_id: str
    books: Books  # the truth
    files: dict[str, str]
    supplier_spelling: dict[str, str]  # register invoice id -> the supplier's spelling in GSTR-2B
    ledgers: dict[str, str]  # purchase id -> Tally ledger


def _indian(x: float) -> str:
    """40000 -> '40,000.00' with lakh grouping, as Tally exports it."""
    return _rs(x).removeprefix("Rs ").split(".")[0] + ".00"


def _spelling(invoice_id: str, rng: random.Random) -> str:
    """How a supplier might write the same number: separators and case change, digits never do."""
    head, _, tail = invoice_id.partition("-")
    style = rng.randrange(5)
    if style == 0 or not tail:
        return invoice_id
    return (f"{head}/{tail}", f"{head.lower()}-{tail}", f"{head}{tail}", f"{head} {tail}")[style - 1]


def _gstr1(books: Books) -> dict:
    home = books.home_state
    b2b, b2cl = defaultdict(list), defaultdict(list)
    b2cs: dict[tuple[str, int], dict] = {}
    nil: dict[str, float] = defaultdict(float)
    for s in books.sales:
        intra = s.place_of_supply == home
        if s.rate == 0:
            nil[("INTRA" if intra else "INTER") + ("B2B" if s.customer_gstin else "B2C")] += s.taxable_value
            continue
        tax = split_tax(s.taxable_value, s.rate, intra)
        det = {
            "txval": s.taxable_value,
            "rt": s.rate,
            "iamt": tax["igst"],
            "camt": tax["cgst"],
            "samt": tax["sgst"],
            "csamt": 0,
        }
        inv = {
            "inum": s.invoice_id,
            "idt": "15-09-2026",
            "val": s.taxable_value + sum(tax.values()),
            "pos": s.place_of_supply,
            "rchrg": "N",
            "inv_typ": "R",
            "itms": [{"num": 1, "itm_det": det}],
        }
        if s.customer_gstin:
            b2b[s.customer_gstin].append(inv)
        elif not intra and s.taxable_value > B2CL_THRESHOLD:
            b2cl[s.place_of_supply].append({k: v for k, v in inv.items() if k not in ("rchrg", "inv_typ")})
        else:
            key = (s.place_of_supply, s.rate)
            row = b2cs.setdefault(
                key,
                {
                    "sply_ty": "INTRA" if intra else "INTER",
                    "pos": s.place_of_supply,
                    "typ": "OE",
                    "rt": s.rate,
                    "txval": 0,
                    "iamt": 0,
                    "camt": 0,
                    "samt": 0,
                    "csamt": 0,
                },
            )
            for f in ("txval", "iamt", "camt", "samt"):
                row[f] += det[f]
    out: dict[str, Any] = {"gstin": books.gstin, "fp": books.period[5:] + books.period[:4]}
    if b2b:
        out["b2b"] = [{"ctin": c, "inv": inv} for c, inv in sorted(b2b.items())]
    if b2cl:
        out["b2cl"] = [{"pos": p, "inv": inv} for p, inv in sorted(b2cl.items())]
    if b2cs:
        out["b2cs"] = [b2cs[k] for k in sorted(b2cs)]
    if nil:
        out["nil"] = {
            "inv": [{"sply_ty": t, "nil_amt": v, "expt_amt": 0, "ngsup_amt": 0} for t, v in sorted(nil.items())]
        }
    return out


def _gstr2b(books: Books, spelling: dict[str, str], rng: random.Random) -> dict:
    by_supplier = defaultdict(list)
    for d in books.gstr2b:
        tax = {h: d.tax[h] for h in ("igst", "cgst", "sgst")}
        inv = {
            "inum": spelling.get(d.invoice_no, d.invoice_no),
            "dt": "10-09-2026",
            "val": d.taxable_value + sum(tax.values()),
            "pos": HOME_STATE,
            "rev": "N",
            "itcavl": "Y",
        }
        if rng.random() < 0.5:
            inv.update(txval=d.taxable_value, **tax, cess=0)
        else:
            rate = round(100 * sum(tax.values()) / d.taxable_value) if d.taxable_value else 0
            inv["items"] = [{"num": 1, "rt": rate, "txval": d.taxable_value, **tax, "cess": 0}]
        by_supplier[d.supplier_gstin].append(inv)
    year, month = books.period.split("-")
    return {
        "chksum": "x",
        "data": {
            "gstin": books.gstin,
            "rtnprd": f"{month}{year}",
            "docdata": {
                "b2b": [
                    {"ctin": c, "trdnm": f"Supplier {c[2:7]}", "inv": inv} for c, inv in sorted(by_supplier.items())
                ]
            },
        },
    }


def _purchases_csv(books: Books, ledgers: dict[str, str], rng: random.Random) -> str:
    pick = {
        f: rng.choice([a for a in COLUMNS[f] if a != "GSTIN of Recipient"])
        for f in (
            "invoice_id",
            "gstin",
            "place_of_supply",
            "ledger",
            "taxable_value",
            "rate",
            "igst",
            "cgst",
            "sgst",
            "reverse_charge",
            "received",
        )
    }
    order = [
        "invoice_id",
        "gstin",
        "place_of_supply",
        "ledger",
        "taxable_value",
        "rate",
        "igst",
        "cgst",
        "sgst",
        "reverse_charge",
        "received",
    ]
    lines = [",".join(["Date", "Particulars", *(pick[f] for f in order)])]
    for p in books.purchases:
        tax = split_tax(p.taxable_value, p.rate, p.place_of_supply == books.home_state)
        state = STATE_CODES[p.place_of_supply]
        pos = rng.choice((f"{p.place_of_supply}-{state}", state))
        cells_ = [
            p.invoice_id,
            p.supplier_gstin or "",
            pos,
            ledgers[p.invoice_id],
            _indian(p.taxable_value),
            f"{p.rate:g}%",
            _indian(tax["igst"]),
            _indian(tax["cgst"]),
            _indian(tax["sgst"]),
            "Yes" if p.reverse_charge else "No",
            "Yes" if p.received else "No",
        ]
        party = f"Supplier {(p.supplier_gstin or 'UNREG00')[2:7]}"
        lines.append(",".join(["08-09-2026", party, *(f'"{c}"' if "," in c else c for c in cells_)]))
    return "\n".join(lines) + "\n"


def generate_import_task(seed: int) -> ImportTask:
    cycle = generate_cycle_task(seed)
    books = from_cycle_task(cycle)
    rng = random.Random(seed ^ _SALT)
    facts = cycle.client_facts
    ledgers = {}
    for p in cycle.purchases:
        personal = not facts.get(p.invoice_id, {"business_use": True})["business_use"]
        ledgers[p.invoice_id] = LEDGERS[
            "personal_use" if personal and p.category not in BLOCKED_CATEGORIES else p.category
        ]
    spelling = {d.invoice_no: _spelling(d.invoice_no, rng) for d in books.gstr2b}
    year, month = books.period.split("-")
    files = {
        "gstr1.json": json.dumps(_gstr1(books), indent=1),
        "gstr2b.json": json.dumps(_gstr2b(books, spelling, rng), indent=1),
        "purchases.csv": _purchases_csv(books, ledgers, rng),
        "credit_ledger.json": json.dumps(
            {"gstin": books.gstin, "period": f"{month}{year}", "opening_balance": dict(books.opening_credit)}, indent=1
        ),
        "gstr3b_template.json": json.dumps(empty_return(books.gstin, books.period), indent=1),
    }
    return ImportTask(f"import-{seed}", books, files, spelling, ledgers)


def golden_return(task: ImportTask) -> dict:
    return copy.deepcopy(compute(task.books).ret)


def filing_notes(task: ImportTask) -> str:
    """The working a reviewer would write before filing, from the files alone."""
    b, truth = task.books, compute(task.books)
    out = ["Working:"]
    sup = truth.ret["sup_details"]["osup_det"]
    out.append(
        f"- GSTR-1: {len(b.sales)} outward supplies; 3.1(a) taxable {_rs(sup['txval'])}, IGST {_rs(sup['iamt'])}, "
        f"CGST {_rs(sup['camt'])}, SGST {_rs(sup['samt'])}."
    )
    docs = [d for d in b.gstr2b if not d.reverse_charge]
    for d, v in zip(docs, truth.ims, strict=True):
        spelled = task.supplier_spelling.get(d.invoice_no, d.invoice_no)
        same = f" (register {d.invoice_no})" if spelled != d.invoice_no else ""
        out.append(f"- GSTR-2B {spelled}{same} from {d.supplier_gstin}: {v.reason}.")
    matched = {d.invoice_no for d in docs}
    for p in b.purchases:
        if p.reverse_charge:
            out.append(
                f"- {p.invoice_id} ({task.ledgers[p.invoice_id]}) is reverse charge: tax in 3.1(d), paid in "
                f"cash, claimed in 4A(3)."
            )
        elif p.invoice_id not in matched:
            out.append(f"- {p.invoice_id} is in the register but not in GSTR-2B: no credit this month.")
    if any(b.opening_credit.values()):
        bal = ", ".join(f"{h.upper()} {_rs(v)}" for h, v in b.opening_credit.items() if v)
        out.append(f"- Opening credit {bal} is set off with this month's 4C as per Rule 88A.")
    cash = truth.ret["tax_pmt"]["paid_cash"]
    out.append(f"- Cash in 6.1: IGST {_rs(cash['iamt'])}, CGST {_rs(cash['camt'])}, SGST {_rs(cash['samt'])}.")
    return "\n".join(out)


def grade_return(books: Books, filed: dict) -> dict:
    """Share of the cells that matter (nonzero in the truth, or wrong) that are right; a blank return scores 0. A
    missing cash block counts as wrong, never as skipped."""
    report = check(books, filed)
    rows = [r for r in report["tables"] if r["status"] != "pass" or r["expected"]]
    right = sum(r["status"] == "pass" for r in rows)
    unchecked = any(r["status"] == "unchecked" for r in report["tables"])
    fields = {
        f"{r['table']}.{r['field']}": {"expected": r["expected"], "filed": r["draft"], "status": r["status"]}
        for r in report["tables"]
    }
    return {
        "reward": round(right / len(rows), 6) if rows else 1.0,
        "passed": bool(report["passed"]) and not unchecked,
        "fields": fields,
    }


class ImportSession:
    """Tools return dicts; errors come back as {"error": ...} and do not end the task."""

    def __init__(self, task: ImportTask):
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
            return {"error": "GSTR-3B is already filed"}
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

    def _t_submit_gstr3b(self, gstr3b: Any) -> dict:
        if isinstance(gstr3b, str):
            gstr3b = json.loads(gstr3b)
        if not isinstance(gstr3b, dict):
            raise ValueError("gstr3b must be a JSON object in GSTN's layout")
        self.result = grade_return(self.task.books, gstr3b)
        return {"filed": True, "passed": self.result["passed"]}


def import_row(seed: int) -> dict[str, Any]:
    return {"prompt": ImportSession(generate_import_task(seed)).instructions(), "seed": seed}


class GstImportEnvironment(GstEnvironment):
    DEFAULT_MAX_TURNS = 12

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(TOOLS)

    def _new_session(self, context: dict[str, Any]) -> ImportSession | None:
        seed = self._seed(context)
        return None if seed is None else ImportSession(generate_import_task(seed))


def make_import_environment(config: dict[str, Any]) -> GstImportEnvironment:
    return GstImportEnvironment(**config)
