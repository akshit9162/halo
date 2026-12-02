"""E5 GSTR-1 preparation as a Halo environment (``environment_type: gst_gstr1``).

The agent reads the month's sales register as Tally exports it (invoices, credit notes, cancelled vouchers, GSTINs as
typed) and files GSTR-1 in GSTN's JSON layout: B2B, B2CL, B2CS, CDNR, nil-rated, the HSN summary split into B2B and
B2C, and documents issued. Grading compares every table cell with the true return.
"""

import copy
import csv
import io
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from gst_env.books import split_tax
from gst_env.generator import _gstin
from gst_env.prefile import _rs
from gst_env.rules import HOME_STATE, STATES, VALUE_STEP

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs

GSTR1_ENVIRONMENT_TYPE = "gst_gstr1"
B2CL_THRESHOLD = 100_000  # an inter-state B2C invoice whose invoice value exceeds Rs 1 lakh is reported in B2CL
TOLERANCE = 1.0
_SALT = 0x3E5
PERIOD = "2026-09"

# (HSN/SAC, item, UQC, rate %, unit price in rupees); services carry no quantity.
CATALOGUE = (
    ("8471", "Laptop computer", "NOS", 18, 46_000),
    ("8443", "Laser printer", "NOS", 18, 14_000),
    ("9403", "Office chair", "NOS", 18, 6_400),
    ("6109", "Cotton T-shirt", "NOS", 5, 400),
    ("1006", "Rice, packed and labelled (25 kg bag)", "BAG", 5, 1_600),
    ("2202", "Aerated soft drink (case)", "BOX", 40, 600),
    ("0713", "Toor dal, loose", "KGS", 0, 120),
    ("0401", "Fresh milk", "LTR", 0, 60),
    ("998313", "IT consulting services", "NA", 18, 0),
)
_SERVICE_VALUES = (20_000, 180_000)

INSTRUCTIONS = """You work for a CA firm and are preparing GSTR-1 for client {gstin} ({state}) for period {period}.
Read the sales register with get_sales_register, then file GSTR-1 with submit_gstr1 in GSTN's JSON layout.

How the firm prepares GSTR-1:
- Cancelled invoices are left out of every table; they are counted only in documents issued.
- b2b: every invoice to a buyer with a GSTIN, grouped by ctin (GSTIN in capitals, no spaces): {{"ctin", "inv": [{{"inum",
  "idt", "val", "pos", "rchrg": "N", "inv_typ": "R", "itms": [{{"num", "itm_det": {{"txval", "rt", "iamt", "camt",
  "samt", "csamt"}}}}]}}]}}.
- b2cl: an invoice to an unregistered buyer in another state whose invoice value (taxable value plus tax) exceeds
  Rs 1 lakh, grouped by place of supply: {{"pos", "inv": [{{"inum", "idt", "val", "itms": [...]}}]}}.
- b2cs: every other taxed sale to an unregistered buyer, one row per place of supply and rate, net of credit notes
  issued to unregistered buyers: {{"sply_ty": "INTRA"|"INTER", "pos", "typ": "OE", "rt", "txval", "iamt", "camt",
  "samt", "csamt"}}.
- cdnr: credit notes to registered buyers, grouped by ctin: {{"ctin", "nt": [{{"ntty": "C", "nt_num", "nt_dt", "val",
  "pos", "rchrg": "N", "inv_typ": "R", "itms": [...]}}]}}.
- nil: nil-rated sales, {{"inv": [{{"sply_ty": "INTRAB2B"|"INTRAB2C"|"INTERB2B"|"INTERB2C", "nil_amt", "expt_amt": 0,
  "ngsup_amt": 0}}]}}.
- hsn: {{"hsn_b2b": [...], "hsn_b2c": [...]}}, sales to registered buyers in hsn_b2b and to unregistered buyers in
  hsn_b2c, one row per HSN and rate, net of credit notes (they are price revisions: quantities stay):
  {{"num", "hsn_sc", "desc", "uqc", "qty", "rt", "txval", "iamt", "camt", "samt", "csamt"}}.
- doc_issue: {{"doc_det": [{{"doc_num": 1, "docs": [{{"num": 1, "from", "to", "totnum", "cancel", "net_issue"}}]}}]}}
  with doc_num 1 for invoices and doc_num 5 for credit notes.
Place of supply is the two-digit state code; tax splits into CGST and SGST within {home} and IGST otherwise.
Amounts are rupees; Rs 1 tolerance."""

TOOLS = [
    {
        "name": "get_sales_register",
        "description": "The month's sales register exported from Tally as CSV: sales and credit-note vouchers.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "submit_gstr1",
        "description": "File GSTR-1 in GSTN's JSON layout. Ends the task.",
        "input_schema": {"type": "object", "properties": {"gstr1": {"type": "object"}}, "required": ["gstr1"]},
    },
]


@dataclass
class Voucher:
    """One line of the register: a sales invoice or a credit note."""

    invoice_id: str
    date: str
    party: str
    customer_gstin: str | None  # the true GSTIN; None for an unregistered buyer
    gstin_as_written: str
    pos: str
    hsn: str
    item: str
    uqc: str
    qty: int
    rate: int
    taxable_value: int
    status: str = "Issued"  # or "Cancelled"
    against: str = ""  # a credit note's original invoice

    @property
    def tax(self) -> dict:
        return split_tax(self.taxable_value, self.rate, self.pos == HOME_STATE)

    @property
    def invoice_value(self) -> int:
        return self.taxable_value + sum(self.tax.values())


@dataclass
class Gstr1Task:
    task_id: str
    gstin: str
    period: str
    invoices: list[Voucher]
    notes: list[Voucher]


def _messy(gstin: str, rng: random.Random) -> str:
    """How a GSTIN gets typed into a ledger: case and spacing change, characters never do."""
    style = rng.randrange(4)
    return (gstin, gstin.lower(), f"{gstin[:2]} {gstin[2:12]} {gstin[12:]}", f" {gstin}")[style]


def _line(rng: random.Random, target: int, nil_ok: bool) -> tuple[tuple, int, int]:
    """An item and a quantity whose value is near ``target``; values are multiples of VALUE_STEP."""
    goods = [c for c in CATALOGUE if nil_ok or c[3]]
    entry = rng.choice(goods)
    if entry[0] == "998313":
        return entry, 0, max(VALUE_STEP, round(target / VALUE_STEP) * VALUE_STEP)
    price = entry[4] if entry[3] == 0 else max(VALUE_STEP, round(entry[4] / VALUE_STEP) * VALUE_STEP)
    qty = max(1, round(target / price))
    return entry, qty, qty * price


def generate_gstr1_task(seed: int) -> Gstr1Task:
    rng = random.Random(seed ^ _SALT)
    gstin = _gstin(rng, HOME_STATE)
    others = [s for s in STATES if s != HOME_STATE]
    buyers = [
        (f"{name} Pvt Ltd", _gstin(rng, rng.choice([HOME_STATE, *others])))
        for name in rng.sample(["Arka", "Vela", "Sindhu", "Kaveri", "Tapti", "Indus", "Nila", "Mahi"], 4)
    ]
    start, invoices = rng.randint(100, 900), []
    days = sorted(rng.randint(1, 30) for _ in range(rng.randint(8, 18)))  # serials are issued in date order
    for i, day in enumerate(days):
        kind = rng.choices(["b2b", "b2c_intra", "b2c_inter", "b2c_large"], [45, 25, 15, 15])[0]
        if kind == "b2b":
            party, ctin = rng.choice(buyers)
            pos = ctin[:2]
            entry, qty, value = _line(rng, rng.randint(10_000, 400_000), nil_ok=True)
        else:
            party, ctin = rng.choice(["Cash Sales", "Walk-in Customer", "Retail Customer"]), None
            pos = HOME_STATE if kind == "b2c_intra" else rng.choice(others)
            if kind == "b2c_large":
                entry, qty, value = _large_b2c(rng)
            else:
                entry, qty, value = _line(rng, rng.randint(2_000, 60_000), nil_ok=True)
        invoices.append(
            Voucher(
                f"INV/26-27/{start + i:04d}",
                f"{day:02d}-09-2026",
                party,
                ctin,
                _messy(ctin, rng) if ctin else "",
                pos,
                entry[0],
                entry[1],
                entry[2],
                qty,
                entry[3],
                value,
            )
        )
    if rng.random() < 0.4:
        rng.choice(invoices).status = "Cancelled"
    notes = []
    taxed = [v for v in invoices if v.status == "Issued" and v.rate and not _is_b2cl(v)]
    picked = sorted(rng.sample(taxed, min(len(taxed), rng.choice([0, 1, 1, 2]))), key=lambda v: v.date)
    for k, orig in enumerate(picked):
        value = max(VALUE_STEP, int(orig.taxable_value * rng.uniform(0.05, 0.4)) // VALUE_STEP * VALUE_STEP)
        notes.append(
            Voucher(
                f"CN/26-27/{k + 1:03d}",
                f"{rng.randint(int(orig.date[:2]), 30):02d}-09-2026",
                orig.party,
                orig.customer_gstin,
                orig.gstin_as_written,
                orig.pos,
                orig.hsn,
                orig.item,
                orig.uqc,
                0,
                orig.rate,
                value,
                against=orig.invoice_id,
            )
        )
    return Gstr1Task(f"gstr1-{seed}", gstin, PERIOD, invoices, notes)


def _large_b2c(rng: random.Random) -> tuple[tuple, int, int]:
    """Half clearly over Rs 1 lakh; half with taxable value at or under it but invoice value over it."""
    entry = rng.choice([c for c in CATALOGUE if c[3] in (18, 40) and c[0] != "998313"])
    price = entry[4] // VALUE_STEP * VALUE_STEP
    if rng.random() < 0.5:
        qty = max(1, rng.randint(120_000, 400_000) // price)
    else:
        lo, hi = B2CL_THRESHOLD / (1 + entry[3] / 100), B2CL_THRESHOLD
        fits = [q for q in range(1, hi // price + 1) if lo < q * price <= hi]
        qty = rng.choice(fits) if fits else max(1, rng.randint(120_000, 400_000) // price)
    return entry, qty, qty * price


def _is_b2cl(v: Voucher) -> bool:
    return v.customer_gstin is None and v.pos != HOME_STATE and v.rate > 0 and v.invoice_value > B2CL_THRESHOLD


def _det(v: Voucher, sign: int = 1) -> dict:
    tax = v.tax
    return {
        "txval": sign * v.taxable_value,
        "rt": v.rate,
        "iamt": sign * tax["igst"],
        "camt": sign * tax["cgst"],
        "samt": sign * tax["sgst"],
        "csamt": 0,
    }


def golden_gstr1(task: Gstr1Task) -> dict:
    issued = [v for v in task.invoices if v.status == "Issued"]
    b2b, b2cl, cdnr = defaultdict(list), defaultdict(list), defaultdict(list)
    b2cs: dict[tuple[str, int], dict] = {}
    nil: dict[str, int] = defaultdict(int)
    hsn: dict[tuple[str, str, int], dict] = {}

    def add_hsn(v: Voucher, sign: int) -> None:
        bucket = "hsn_b2b" if v.customer_gstin else "hsn_b2c"
        row = hsn.setdefault(
            (bucket, v.hsn, v.rate),
            {
                "hsn_sc": v.hsn,
                "desc": v.item,
                "uqc": v.uqc,
                "qty": 0,
                "rt": v.rate,
                "txval": 0,
                "iamt": 0,
                "camt": 0,
                "samt": 0,
                "csamt": 0,
            },
        )
        row["qty"] += sign * v.qty
        for f, x in _det(v, sign).items():
            if f not in ("rt", "csamt"):
                row[f] += x

    def add_b2cs(v: Voucher, sign: int) -> None:
        row = b2cs.setdefault(
            (v.pos, v.rate),
            {
                "sply_ty": "INTRA" if v.pos == HOME_STATE else "INTER",
                "pos": v.pos,
                "typ": "OE",
                "rt": v.rate,
                "txval": 0,
                "iamt": 0,
                "camt": 0,
                "samt": 0,
                "csamt": 0,
            },
        )
        for f, x in _det(v, sign).items():
            if f not in ("rt", "csamt"):
                row[f] += x

    for v in issued:
        add_hsn(v, 1)
        if v.rate == 0:
            nil[("INTRA" if v.pos == HOME_STATE else "INTER") + ("B2B" if v.customer_gstin else "B2C")] += (
                v.taxable_value
            )
            continue
        inv = {
            "inum": v.invoice_id,
            "idt": v.date,
            "val": v.invoice_value,
            "pos": v.pos,
            "rchrg": "N",
            "inv_typ": "R",
            "itms": [{"num": 1, "itm_det": _det(v)}],
        }
        if v.customer_gstin:
            b2b[v.customer_gstin].append(inv)
        elif _is_b2cl(v):
            b2cl[v.pos].append({k: x for k, x in inv.items() if k not in ("pos", "rchrg", "inv_typ")})
        else:
            add_b2cs(v, 1)
    for n in task.notes:
        add_hsn(n, -1)
        if n.customer_gstin:
            cdnr[n.customer_gstin].append(
                {
                    "ntty": "C",
                    "nt_num": n.invoice_id,
                    "nt_dt": n.date,
                    "val": n.invoice_value,
                    "pos": n.pos,
                    "rchrg": "N",
                    "inv_typ": "R",
                    "itms": [{"num": 1, "itm_det": _det(n)}],
                }
            )
        else:
            add_b2cs(n, -1)
    year, month = task.period.split("-")
    out: dict[str, Any] = {"gstin": task.gstin, "fp": f"{month}{year}"}
    if b2b:
        out["b2b"] = [{"ctin": c, "inv": inv} for c, inv in sorted(b2b.items())]
    if b2cl:
        out["b2cl"] = [{"pos": p, "inv": inv} for p, inv in sorted(b2cl.items())]
    if b2cs:
        out["b2cs"] = [b2cs[k] for k in sorted(b2cs)]
    if cdnr:
        out["cdnr"] = [{"ctin": c, "nt": nt} for c, nt in sorted(cdnr.items())]
    if nil:
        out["nil"] = {
            "inv": [{"sply_ty": t, "nil_amt": x, "expt_amt": 0, "ngsup_amt": 0} for t, x in sorted(nil.items())]
        }
    out["hsn"] = {
        bucket: [{"num": i + 1, **hsn[k]} for i, k in enumerate(sorted(k for k in hsn if k[0] == bucket))]
        for bucket in ("hsn_b2b", "hsn_b2c")
        if any(k[0] == bucket for k in hsn)
    }
    docs = [{"doc_num": 1, "docs": [_series(task.invoices)]}]
    if task.notes:
        docs.append({"doc_num": 5, "docs": [_series(task.notes)]})
    out["doc_issue"] = {"doc_det": docs}
    return out


def _series(vouchers: list[Voucher]) -> dict:
    cancel = sum(v.status == "Cancelled" for v in vouchers)
    return {
        "num": 1,
        "from": vouchers[0].invoice_id,
        "to": vouchers[-1].invoice_id,
        "totnum": len(vouchers),
        "cancel": cancel,
        "net_issue": len(vouchers) - cancel,
    }


def _key(x: Any) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(x).upper())


def _num(x: Any) -> float:
    try:
        return round(float(x), 2)
    except (TypeError, ValueError):
        return 0.0


def _pos(x: Any) -> str:
    return _key(x).zfill(2)


def _rate(x: Any) -> str:
    return f"{_num(x):g}"


_AMOUNTS = ("txval", "iamt", "camt", "samt")


def gstr1_cells(g: dict) -> dict[tuple, float | str]:
    """GSTR-1 as table cells, so order, case, separators and how rows are split do not matter."""
    cells: dict[tuple, float | str] = defaultdict(float)

    def amounts(prefix: tuple, items: list, fields=_AMOUNTS) -> None:
        for it in items or []:
            det = it.get("itm_det", it) if isinstance(it, dict) else {}
            for f in fields:
                cells[(*prefix, _rate(det.get("rt")), f)] += _num(det.get(f))

    for e in g.get("b2b") or []:
        for inv in e.get("inv") or []:
            k = ("b2b", _key(e.get("ctin")), _key(inv.get("inum")))
            cells[(*k, "pos")] = _pos(inv.get("pos"))
            amounts(k, inv.get("itms"))
    for e in g.get("b2cl") or []:
        for inv in e.get("inv") or []:
            k = ("b2cl", _key(inv.get("inum")))
            cells[(*k, "pos")] = _pos(e.get("pos"))
            amounts(k, inv.get("itms"))
    for row in g.get("b2cs") or []:
        amounts(("b2cs", _key(row.get("sply_ty")), _pos(row.get("pos"))), [row])
    for e in g.get("cdnr") or []:
        for nt in e.get("nt") or []:
            k = ("cdnr", _key(e.get("ctin")), _key(nt.get("nt_num")))
            cells[(*k, "ntty")] = _key(nt.get("ntty"))
            amounts(k, nt.get("itms"))
    for row in (g.get("nil") or {}).get("inv") or []:
        cells[("nil", _key(row.get("sply_ty")))] += _num(row.get("nil_amt"))
    for bucket in ("hsn_b2b", "hsn_b2c"):
        for row in (g.get("hsn") or {}).get(bucket) or []:
            k = ("hsn", bucket, _key(row.get("hsn_sc")))
            cells[(*k, _rate(row.get("rt")), "uqc")] = _key(row.get("uqc"))
            amounts(k, [row], ("qty", *_AMOUNTS))
    for d in (g.get("doc_issue") or {}).get("doc_det") or []:
        for s in d.get("docs") or []:
            k = ("doc", str(d.get("doc_num")))
            cells[(*k, "from")] = _key(s.get("from"))
            cells[(*k, "to")] = _key(s.get("to"))
            for f in ("totnum", "cancel", "net_issue"):
                cells[(*k, f)] += _num(s.get(f))
    return dict(cells)


_COUNTS = ("qty", "totnum", "cancel", "net_issue")  # counts are exact; the Rs 1 tolerance is for amounts


def _same(key: tuple, a: float | str | None, b: float | str | None) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return (a or "") == (b or "")
    return abs((a or 0.0) - (b or 0.0)) <= (0.0 if key[-1] in _COUNTS else TOLERANCE)


def grade_gstr1(truth: dict, filed: dict) -> dict:
    """Share of the cells that matter (set in the truth, or wrong in the filing) that are right."""
    want, got = gstr1_cells(truth), gstr1_cells(filed)
    keys = {k for k, x in want.items() if x} | {k for k in got if not _same(k, got[k], want.get(k))}
    wrong = sorted(k for k in keys if not _same(k, got.get(k), want.get(k)))
    fields = {".".join(k): {"expected": want.get(k, 0), "filed": got.get(k, 0)} for k in wrong[:40]}
    return {
        "reward": round(1 - len(wrong) / len(keys), 6) if keys else 1.0,
        "passed": not wrong,
        "fields": fields,
    }


def gstr1_notes(task: Gstr1Task) -> str:
    """The working a preparer would write before filing, from the register alone."""
    out = ["Working:"]
    for v in task.invoices:
        if v.status == "Cancelled":
            out.append(f"- {v.invoice_id} is cancelled: left out of the tables, counted in documents issued.")
        elif v.rate == 0:
            out.append(f"- {v.invoice_id} ({v.item}) is nil-rated: nil table, and HSN {v.hsn}.")
        elif v.customer_gstin:
            typed = f" (typed '{v.gstin_as_written}')" if v.gstin_as_written != v.customer_gstin else ""
            out.append(f"- {v.invoice_id} to {v.customer_gstin}{typed}: B2B, place of supply {v.pos}.")
        elif _is_b2cl(v):
            out.append(
                f"- {v.invoice_id}: unregistered buyer in {STATES[v.pos]}, invoice value "
                f"{_rs(v.invoice_value)} exceeds Rs 1 lakh: B2CL."
            )
        else:
            out.append(f"- {v.invoice_id}: unregistered buyer, {_rs(v.invoice_value)}: B2CS ({v.pos}, {v.rate}%).")
    for n in task.notes:
        where = f"CDNR for {n.customer_gstin}" if n.customer_gstin else f"nets B2CS ({n.pos}, {n.rate}%)"
        out.append(
            f"- Credit note {n.invoice_id} against {n.against}, {_rs(n.taxable_value)}: {where}, and reduces "
            f"HSN {n.hsn}."
        )
    return "\n".join(out)


def _register_csv(task: Gstr1Task) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "Date",
            "Voucher Type",
            "Voucher No",
            "Against",
            "Party Name",
            "GSTIN/UIN",
            "Place of Supply",
            "HSN/SAC",
            "Item",
            "Qty",
            "UQC",
            "Rate (%)",
            "Taxable Value",
            "IGST",
            "CGST",
            "SGST",
            "Invoice Value",
            "Status",
        ]
    )
    for kind, vouchers in (("Sales", task.invoices), ("Credit Note", task.notes)):
        for v in vouchers:
            tax = v.tax
            w.writerow(
                [
                    v.date,
                    kind,
                    v.invoice_id,
                    v.against,
                    v.party,
                    v.gstin_as_written,
                    f"{v.pos}-{STATES[v.pos]}",
                    v.hsn,
                    v.item,
                    v.qty or "",
                    v.uqc,
                    v.rate,
                    f"{v.taxable_value:.2f}",
                    f"{tax['igst']:.2f}",
                    f"{tax['cgst']:.2f}",
                    f"{tax['sgst']:.2f}",
                    f"{v.invoice_value:.2f}",
                    v.status,
                ]
            )
    return buf.getvalue()


class Gstr1Session:
    """Tools return dicts; errors come back as {"error": ...} and do not end the task."""

    def __init__(self, task: Gstr1Task):
        self.task = task
        self.log: list[dict] = []
        self.result: dict | None = None

    @property
    def done(self) -> bool:
        return self.result is not None

    def instructions(self) -> str:
        return INSTRUCTIONS.format(
            gstin=self.task.gstin,
            state=STATES[HOME_STATE],
            period=self.task.period,
            home=f"{HOME_STATE} ({STATES[HOME_STATE]})",
        )

    def call(self, name: str, args: dict | None) -> dict:
        out = self._dispatch(name, args)
        self.log.append({"name": name, "args": args, "result": out})
        return out

    def _dispatch(self, name: str, args: dict | None) -> dict:
        if not isinstance(args, dict):
            return {"error": "arguments were not valid JSON"}
        if self.done:
            return {"error": "GSTR-1 is already filed"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return {"error": f"bad arguments: {e}"}

    def _t_get_sales_register(self) -> dict:
        return {"csv": _register_csv(self.task)}

    def _t_submit_gstr1(self, gstr1: Any) -> dict:
        if isinstance(gstr1, str):
            gstr1 = json.loads(gstr1)
        if not isinstance(gstr1, dict):
            raise ValueError("gstr1 must be a JSON object in GSTN's layout")
        self.result = grade_gstr1(golden_gstr1(self.task), copy.deepcopy(gstr1))
        return {"filed": True, "passed": self.result["passed"]}


def gstr1_row(seed: int) -> dict[str, Any]:
    return {"prompt": Gstr1Session(generate_gstr1_task(seed)).instructions(), "seed": seed}


class GstGstr1Environment(GstEnvironment):
    DEFAULT_MAX_TURNS = 8

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(TOOLS)

    def _new_session(self, context: dict[str, Any]) -> Gstr1Session | None:
        seed = self._seed(context)
        return None if seed is None else Gstr1Session(generate_gstr1_task(seed))


def make_gstr1_environment(config: dict[str, Any]) -> GstGstr1Environment:
    return GstGstr1Environment(**config)
