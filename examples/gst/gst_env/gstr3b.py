"""GSTR-3B in the official table layout, and the ground truth computed from a client's books.

The return uses the key names of GSTN's GSTR-3B JSON (the format the offline tool and
GSP APIs exchange): `sup_details` for table 3.1, `inter_sup` for 3.2 and `itc_elg` for
table 4. Table 6.1 is not part of that save payload; `tax_pmt.paid_cash` is this
project's own block for the cash paid per head.

`compute` also returns a trace: for every table cell, the documents that make it up and
the documents left out with the reason. The pre-filing check uses the trace to say which
document most likely explains a wrong number.
"""

from collections import defaultdict
from dataclasses import dataclass

from .books import HEADS, Books, match_key, split_tax
from .solver import minimum_cash

AMT = {"igst": "iamt", "cgst": "camt", "sgst": "samt"}
AMTS = tuple(AMT.values())


@dataclass(frozen=True)
class Table:
    id: str
    title: str
    path: tuple[str, ...]  # an upper-case segment selects the `ty` entry of a list
    fields: tuple[str, ...]
    modelled: bool = True


TABLES = (
    Table("3.1(a)", "Outward taxable supplies", ("sup_details", "osup_det"), ("txval", *AMTS)),
    Table("3.1(b)", "Zero-rated supplies", ("sup_details", "osup_zero"), ("txval", "iamt"), modelled=False),
    Table("3.1(c)", "Nil-rated and exempt supplies", ("sup_details", "osup_nil_exmp"), ("txval",)),
    Table("3.1(d)", "Inward supplies liable to reverse charge", ("sup_details", "isup_rev"), ("txval", *AMTS)),
    Table("3.1(e)", "Non-GST outward supplies", ("sup_details", "osup_nongst"), ("txval",), modelled=False),
    Table("4A(1)", "ITC on import of goods", ("itc_elg", "itc_avl", "IMPG"), AMTS, modelled=False),
    Table("4A(2)", "ITC on import of services", ("itc_elg", "itc_avl", "IMPS"), AMTS, modelled=False),
    Table("4A(3)", "ITC on inward supplies liable to reverse charge", ("itc_elg", "itc_avl", "ISRC"), AMTS),
    Table("4A(4)", "ITC from input service distributor", ("itc_elg", "itc_avl", "ISD"), AMTS, modelled=False),
    Table("4A(5)", "All other ITC (GSTR-2B after IMS actions)", ("itc_elg", "itc_avl", "OTH"), AMTS),
    Table("4B(1)", "ITC reversed: rules 38/42/43 and section 17(5)", ("itc_elg", "itc_rev", "RUL"), AMTS),
    Table("4B(2)", "ITC reversed: others", ("itc_elg", "itc_rev", "OTH"), AMTS),
    Table("4C", "Net ITC available", ("itc_elg", "itc_net"), AMTS),
    Table("6.1", "Tax paid in cash", ("tax_pmt", "paid_cash"), AMTS),
)
BY_ID = {t.id: t for t in TABLES}
INTER_STATE_B2C = "3.2"

IMS_ACTIONS = ("accept", "reject", "pending")


def empty_return(gstin: str, period: str) -> dict:
    amounts = lambda: {"txval": 0, **{a: 0 for a in AMTS}, "csamt": 0}  # noqa: E731
    heads = lambda: {**{a: 0 for a in AMTS}, "csamt": 0}  # noqa: E731
    year, month = period.split("-")
    return {
        "gstin": gstin,
        "ret_period": f"{month}{year}",
        "sup_details": {"osup_det": amounts(), "osup_zero": {"txval": 0, "iamt": 0, "csamt": 0},
                        "osup_nil_exmp": {"txval": 0}, "isup_rev": amounts(), "osup_nongst": {"txval": 0}},
        "inter_sup": {"unreg_details": [], "comp_details": [], "uin_details": []},
        "itc_elg": {"itc_avl": [{"ty": ty, **heads()} for ty in ("IMPG", "IMPS", "ISRC", "ISD", "OTH")],
                    "itc_rev": [{"ty": ty, **heads()} for ty in ("RUL", "OTH")],
                    "itc_net": heads(),
                    "itc_inelg": [{"ty": ty, **heads()} for ty in ("RUL", "OTH")]},
        "tax_pmt": {"paid_cash": heads()},
    }


def section(ret: dict, path: tuple[str, ...]) -> dict | None:
    node = ret
    for seg in path:
        if seg.isupper():
            node = next((e for e in node if isinstance(e, dict) and e.get("ty") == seg), None) if isinstance(node, list) else None
        else:
            node = node.get(seg) if isinstance(node, dict) else None
        if node is None:
            return None
    return node


def cells(ret: dict) -> dict[str, dict[str, float]]:
    """Every checked number in a return as {table id: {field: value}}. Missing means 0,
    as on the portal; 3.2 is keyed by place of supply."""
    out = {}
    for t in TABLES:
        node = section(ret, t.path) or {}
        out[t.id] = {f: _num(node.get(f, 0)) for f in t.fields}
    b2c = defaultdict(lambda: {"txval": 0, "iamt": 0})
    for e in (section(ret, ("inter_sup", "unreg_details")) or []):
        for f in ("txval", "iamt"):
            b2c[str(e.get("pos"))][f] += _num(e.get(f, 0))
    out[INTER_STATE_B2C] = {f"{pos}.{f}": v for pos, d in sorted(b2c.items()) for f, v in d.items()}
    return out


def _num(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Line:
    source: str
    amount: float
    note: str
    included: bool


@dataclass
class ImsVerdict:
    doc_id: str
    allowed: tuple[str, ...]  # actions that give the right GSTR-2B; the first is recommended
    reason: str


@dataclass
class Computed:
    ret: dict
    ims: list[ImsVerdict]
    trace: dict[tuple[str, str], list[Line]]


def compute(books: Books) -> Computed:
    home = books.home_state
    ret = empty_return(books.gstin, books.period)
    trace: dict[tuple[str, str], list[Line]] = defaultdict(list)
    sup = ret["sup_details"]

    def put(table: str, node: dict, src: str, value: float | None, tax: dict | None, note: str, included=True):
        if value is not None:
            if included:
                node["txval"] += value
            trace[(table, "txval")].append(Line(src, value, note, included))
        for h, a in AMT.items():
            if tax is not None and tax[h]:
                if included:
                    node[a] += tax[h]
                trace[(table, a)].append(Line(src, tax[h], note, included))

    b2c = defaultdict(lambda: {"txval": 0, "iamt": 0})
    for s in books.sales:
        intra = s.place_of_supply == home
        tax = s.tax or split_tax(s.taxable_value, s.rate, intra)
        where = "intra-state" if intra else f"inter-state to {s.place_of_supply}"
        if s.rate == 0:
            put("3.1(c)", sup["osup_nil_exmp"], s.invoice_id, s.taxable_value, None, "nil-rated or exempt sale")
            continue
        put("3.1(a)", sup["osup_det"], s.invoice_id, s.taxable_value, tax, f"sale at {s.rate:g}%, {where}")
        if s.customer_gstin is None and not intra:
            b2c[s.place_of_supply]["txval"] += s.taxable_value
            b2c[s.place_of_supply]["iamt"] += tax["igst"]
            for f, v in (("txval", s.taxable_value), ("iamt", tax["igst"])):
                trace[(INTER_STATE_B2C, f"{s.place_of_supply}.{f}")].append(Line(s.invoice_id, v, "inter-state B2C sale", True))
    ret["inter_sup"]["unreg_details"] = [{"pos": pos, **v} for pos, v in sorted(b2c.items())]

    avl = {e["ty"]: e for e in ret["itc_elg"]["itc_avl"]}
    rev = {e["ty"]: e for e in ret["itc_elg"]["itc_rev"]}
    net_lines: list[tuple[str, dict, str, bool]] = []  # (source, tax, note, counts towards 4C)

    for p in books.purchases:
        if p.reverse_charge:
            tax = p.tax or split_tax(p.taxable_value, p.rate, p.place_of_supply == home)
            put("3.1(d)", sup["isup_rev"], p.invoice_id, p.taxable_value, tax, "reverse charge: tax paid in cash")
            put("4A(3)", avl["ISRC"], p.invoice_id, None, tax, "ITC on reverse-charge tax paid")
            net_lines.append((p.invoice_id, tax, "ITC on reverse-charge tax paid", True))

    by_key = {match_key(p.supplier_gstin, p.invoice_id): p for p in books.purchases if not p.reverse_charge}
    matched = set()
    verdicts = []
    for d in books.gstr2b:
        if d.reverse_charge:
            continue  # reverse-charge ITC is claimed in 4A(3) after paying the tax, not through IMS
        key = match_key(d.supplier_gstin, d.invoice_no)
        p = by_key.get(key)
        label = f"{d.doc_id} ({d.invoice_no})"
        if p is None:
            v = ImsVerdict(d.doc_id, ("reject",), "not in the purchase register; ask the supplier why it was uploaded")
        elif abs(d.taxable_value - p.taxable_value) > 1:
            matched.add(key)
            v = ImsVerdict(d.doc_id, ("reject", "pending"),
                           f"supplier uploaded Rs {d.taxable_value:,g}, books say Rs {p.taxable_value:,g}; get it amended")
        elif not p.received:
            matched.add(key)
            v = ImsVerdict(d.doc_id, ("pending",), "goods or services not received yet (section 16(2)(b)); claim next period")
        else:
            matched.add(key)
            why = "matches the purchase register"
            if p.blocked:
                why += f"; accept, then reverse the credit in 4B(1): {p.note or 'ITC blocked under section 17(5)'}"
            v = ImsVerdict(d.doc_id, ("accept",), why)
        verdicts.append(v)
        accepted = v.allowed[0] == "accept"
        put("4A(5)", avl["OTH"], label, None, d.tax,
            "accepted in IMS" if accepted else f"should not be accepted in IMS: {v.reason}", included=accepted)
        if not accepted:
            net_lines.append((label, d.tax, f"not in GSTR-2B after IMS: {v.reason}", False))
        elif p.blocked:
            why = p.note or "ITC blocked under section 17(5)"
            put("4B(1)", rev["RUL"], label, None, d.tax, f"must be reversed: {why}")
            net_lines.append((label, d.tax, f"blocked, reverse in 4B(1): {why}", False))
        else:
            net_lines.append((label, d.tax, "eligible ITC", True))

    for key, p in by_key.items():
        if key not in matched:
            tax = p.tax or split_tax(p.taxable_value, p.rate, p.place_of_supply == home)
            note = "in the books but not in GSTR-2B: no credit until the supplier uploads it"
            put("4A(5)", avl["OTH"], p.invoice_id, None, tax, note, included=False)
            net_lines.append((p.invoice_id, tax, note, False))

    for src, tax, note, counts in net_lines:
        put("4C", ret["itc_elg"]["itc_net"], src, None, tax, note, included=counts)

    liability = {h: sup["osup_det"][AMT[h]] for h in HEADS}
    credit = {h: ret["itc_elg"]["itc_net"][AMT[h]] + books.opening_credit[h] for h in HEADS}
    cash = minimum_cash(liability, credit)
    for h in HEADS:
        ret["tax_pmt"]["paid_cash"][AMT[h]] = cash[h] + sup["isup_rev"][AMT[h]]
    return Computed(ret, verdicts, dict(trace))
