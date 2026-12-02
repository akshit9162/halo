"""Read a client's month from the files a CA actually has: the GST portal's GSTR-1 and
GSTR-2B JSON downloads, and sales/purchase registers exported from Tally as CSV.

Portal readers follow GSTN's JSON key names (b2b/ctin/inv/itms/itm_det for GSTR-1;
data.docdata.b2b for GSTR-2B). Register CSVs are matched by header name against the
aliases in COLUMNS, so a different export layout needs only a new alias. Sections the
check does not model (exports, credit notes, amendments) are skipped with a warning.
Every reader returns its records plus a list of warnings.
"""

import csv
import json
import re

from .books import Doc, Purchase, Sale

STATE_CODES = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra", "29": "Karnataka", "30": "Goa",
    "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana", "37": "Andhra Pradesh", "38": "Ladakh",
    "97": "Other Territory",
}
_BY_NAME = {re.sub(r"[^a-z]", "", v.lower()): k for k, v in STATE_CODES.items()}

# Canonical field -> header names seen in register exports, first match wins (case-insensitive).
COLUMNS = {
    "invoice_id": ("Supplier Invoice No.", "Invoice No.", "Voucher No.", "Invoice Number"),
    "gstin": ("GSTIN/UIN", "Party GSTIN/UIN", "GSTIN", "GSTIN of Supplier", "GSTIN of Recipient"),
    "place_of_supply": ("Place of Supply", "State", "Party State"),
    "taxable_value": ("Taxable Value", "Assessable Value", "Taxable Amount"),
    "rate": ("Rate", "GST Rate", "Tax Rate"),
    "igst": ("IGST", "Integrated Tax", "IGST Amount"),
    "cgst": ("CGST", "Central Tax", "CGST Amount"),
    "sgst": ("SGST", "SGST/UTGST", "State Tax", "SGST Amount"),
    "reverse_charge": ("Reverse Charge", "Is Reverse Charge Applicable", "RCM"),
    "ledger": ("Purchase Ledger", "Expense Ledger", "Ledger"),
    "received": ("Goods Received", "Received"),
    "blocked": ("ITC Blocked", "Ineligible ITC"),
}


def amount(x) -> float:
    """'1,23,456.50' -> 123456.5; whole rupees come back as int."""
    if x is None or str(x).strip() in ("", "-"):
        return 0
    v = float(re.sub(r"[^0-9.\-]", "", str(x)))
    return int(v) if v.is_integer() else round(v, 2)


def state_code(x: str) -> str:
    """'36', '36-Telangana' or 'Telangana' -> '36'."""
    s = str(x).strip()
    m = re.match(r"^(\d{1,2})\b", s)
    if m:
        return m.group(1).zfill(2)
    code = _BY_NAME.get(re.sub(r"[^a-z]", "", s.lower()))
    if code is None:
        raise ValueError(f"unknown state {x!r}")
    return code


def _yes(x) -> bool:
    return str(x).strip().lower() in ("y", "yes", "true", "1")


def _tax(row: dict) -> dict | None:
    if not any(k in row for k in ("igst", "cgst", "sgst")):
        return None
    return {h: amount(row.get(h)) for h in ("igst", "cgst", "sgst")}


def read_register_csv(path: str) -> list[dict]:
    """Rows keyed by canonical field; unknown columns dropped, blank rows and Tally's total row skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = {h.strip().lower(): h for h in reader.fieldnames or []}
        cols = {}
        for field, aliases in COLUMNS.items():
            hit = next((header[a.lower()] for a in aliases if a.lower() in header), None)
            if hit:
                cols[field] = hit
        missing = {"invoice_id", "taxable_value"} - set(cols)
        if missing:
            raise ValueError(f"{path}: no column for {sorted(missing)}; headers were {reader.fieldnames}")
        rows = []
        for raw in reader:
            row = {k: (raw.get(c) or "").strip() for k, c in cols.items()}
            if not row["invoice_id"] or row["invoice_id"].lower().startswith("total"):
                continue
            rows.append(row)
    return rows


def _rate(row: dict) -> float:
    if row.get("rate"):
        return amount(row["rate"])
    tax = _tax(row) or {}
    value = amount(row["taxable_value"])
    return round(100 * sum(tax.values()) / value) if value else 0


def _pos(row: dict, fallback: str | None = None) -> str:
    if row.get("place_of_supply"):
        return state_code(row["place_of_supply"])
    if row.get("gstin"):
        return row["gstin"][:2]
    if fallback:
        return fallback
    raise ValueError(f"invoice {row['invoice_id']}: no place of supply or GSTIN")


def read_sales_csv(path: str, filer_gstin: str) -> tuple[list[Sale], list[str]]:
    sales = []
    for row in read_register_csv(path):
        sales.append(Sale(row["invoice_id"], row.get("gstin") or None, _pos(row, filer_gstin[:2]),
                          amount(row["taxable_value"]), _rate(row), _tax(row)))
    return sales, []


def read_purchases_csv(path: str, blocked_ledgers: dict[str, str] | None = None) -> tuple[list[Purchase], list[str]]:
    blocked_ledgers = {k.strip().lower(): v for k, v in (blocked_ledgers or {}).items()}
    out, warnings = [], []
    for row in read_register_csv(path):
        ledger = row.get("ledger", "")
        reason = blocked_ledgers.get(ledger.lower())
        blocked = reason is not None or _yes(row.get("blocked", ""))
        note = reason or ("marked ITC blocked in the register" if blocked else "")
        received = _yes(row["received"]) if row.get("received") else True
        if not row.get("gstin") and not _yes(row.get("reverse_charge", "")):
            warnings.append(f"purchase {row['invoice_id']}: no supplier GSTIN, so it cannot match GSTR-2B")
        out.append(Purchase(row["invoice_id"], row.get("gstin") or None, _pos(row), amount(row["taxable_value"]),
                            _rate(row), reverse_charge=_yes(row.get("reverse_charge", "")), blocked=blocked,
                            received=received, note=note, tax=_tax(row)))
    return out, warnings


def _item_tax(d: dict) -> dict:
    return {"igst": amount(d.get("iamt")), "cgst": amount(d.get("camt")), "sgst": amount(d.get("samt"))}


def read_gstr1_json(path: str) -> tuple[list[Sale], list[str]]:
    with open(path) as f:
        g = json.load(f)
    sales, warnings = [], []

    def invoices(entries, gstin_key):
        for party in entries:
            for inv in party.get("inv", []):
                pos = str(inv.get("pos") or party.get("pos"))
                if inv.get("rchrg") == "Y":
                    warnings.append(f"GSTR-1 {inv['inum']}: reverse-charge outward supply skipped (not modelled)")
                    continue
                items = inv.get("itms", [])
                for it in items:
                    d = it.get("itm_det", it)
                    suffix = f"#{it.get('num', 1)}" if len(items) > 1 else ""
                    sales.append(Sale(f"{inv['inum']}{suffix}", party.get(gstin_key), pos,
                                      amount(d.get("txval")), amount(d.get("rt")), _item_tax(d)))

    invoices(g.get("b2b", []), "ctin")
    invoices(g.get("b2cl", []), None)
    for e in g.get("b2cs", []):
        sales.append(Sale(f"B2CS-{e['pos']}-{e.get('rt')}", None, str(e["pos"]), amount(e.get("txval")),
                          amount(e.get("rt")), _item_tax(e)))
    for e in (g.get("nil") or {}).get("inv", []):
        value = amount(e.get("nil_amt")) + amount(e.get("expt_amt"))
        if value:
            sales.append(Sale(f"NIL-{e.get('sply_ty')}", None, g.get("gstin", "")[:2], value, 0))
        if amount(e.get("ngsup_amt")):
            warnings.append(f"GSTR-1 nil table {e.get('sply_ty')}: non-GST supplies go to 3.1(e), not checked")
    for key in ("exp", "cdnr", "cdnur", "b2ba", "b2cla", "b2csa", "at", "txpd"):
        if g.get(key):
            warnings.append(f"GSTR-1 section {key} skipped (not modelled)")
    return sales, warnings


IMS_CODES = {"A": "accept", "R": "reject", "P": "pending", "N": "accept"}


def read_gstr2b_json(path: str) -> tuple[list[Doc], dict[str, str], list[str]]:
    """Documents, any IMS action recorded on them ('N' = no action = deemed accepted), warnings."""
    with open(path) as f:
        g = json.load(f)
    data = g.get("data", g)
    docdata = data.get("docdata", data)
    docs, actions, warnings = [], {}, []
    for supplier in docdata.get("b2b", []):
        ctin = supplier["ctin"]
        for inv in supplier.get("inv", []):
            items = inv.get("items") or inv.get("itms") or []
            if "txval" in inv:
                value, tax = amount(inv["txval"]), {h: amount(inv.get(h)) for h in ("igst", "cgst", "sgst")}
            else:
                value = sum(amount(i.get("txval")) for i in items)
                tax = {h: sum(amount(i.get(h)) for i in items) for h in ("igst", "cgst", "sgst")}
            doc_id = f"{ctin}/{inv['inum']}"
            docs.append(Doc(doc_id, ctin, inv["inum"], value, tax, reverse_charge=inv.get("rev") == "Y"))
            if inv.get("action"):
                actions[doc_id] = IMS_CODES.get(inv["action"], inv["action"])
    for key in ("cdnr", "b2ba", "cdnra", "isd", "impg", "impgsez"):
        if docdata.get(key):
            warnings.append(f"GSTR-2B section {key} skipped (not modelled)")
    return docs, actions or {}, warnings
