"""A client's books for one tax period: the input the pre-filing check and the cycle
tier's ground truth share.

Amounts are rupees (int or float with paise). A record's `tax` is the tax split as the
source states it (an invoice or a portal download); when absent it is computed from
the taxable value and rate.
"""

import re
from dataclasses import asdict, dataclass, field

HEADS = ("igst", "cgst", "sgst")


@dataclass
class Sale:
    invoice_id: str
    customer_gstin: str | None  # None for B2C
    place_of_supply: str  # two-digit state code
    taxable_value: float
    rate: float
    tax: dict | None = None


@dataclass
class Purchase:
    invoice_id: str  # the supplier's invoice number
    supplier_gstin: str | None  # None for an unregistered supplier
    place_of_supply: str
    taxable_value: float
    rate: float
    reverse_charge: bool = False
    blocked: bool = False  # ITC barred, e.g. section 17(5) or personal use
    received: bool = True  # goods or services received this period (section 16(2)(b))
    note: str = ""
    tax: dict | None = None


@dataclass
class Doc:
    """One supplier-uploaded invoice in GSTR-2B / IMS."""
    doc_id: str
    supplier_gstin: str
    invoice_no: str
    taxable_value: float
    tax: dict
    reverse_charge: bool = False


@dataclass
class Books:
    gstin: str
    period: str  # YYYY-MM
    sales: list[Sale] = field(default_factory=list)
    purchases: list[Purchase] = field(default_factory=list)
    gstr2b: list[Doc] = field(default_factory=list)
    opening_credit: dict = field(default_factory=lambda: {h: 0 for h in HEADS})

    @property
    def home_state(self) -> str:
        return self.gstin[:2]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Books":
        return cls(
            gstin=d["gstin"],
            period=d["period"],
            sales=[Sale(**s) for s in d.get("sales", [])],
            purchases=[Purchase(**p) for p in d.get("purchases", [])],
            gstr2b=[Doc(**x) for x in d.get("gstr2b", [])],
            opening_credit={h: d.get("opening_credit", {}).get(h, 0) for h in HEADS},
        )


def split_tax(value: float, rate: float, intra: bool) -> dict:
    if isinstance(value, int) and isinstance(rate, int):
        tax = value * rate // 100
        half = tax // 2
    else:
        tax = round(value * rate / 100, 2)
        half = round(tax / 2, 2)
    return {"igst": 0, "cgst": half, "sgst": half} if intra else {"igst": tax, "cgst": 0, "sgst": 0}


def match_key(gstin: str | None, invoice_no: str) -> tuple[str, str]:
    """Suppliers and books spell invoice numbers differently ("INV/001" vs "inv-001")."""
    return (gstin or "").strip().upper(), re.sub(r"[^0-9A-Z]", "", invoice_no.upper())


def from_cycle_task(task) -> Books:
    """The books as they truly are, once the client's corrections and answers are known."""
    from .rules import BLOCKED_CATEGORIES

    sales = [Sale(s.invoice_id, s.customer_gstin, s.customer_state,
                  task.corrections.get(s.invoice_id, s.taxable_value), s.rate)
             for s in task.sales if s.invoice_id not in task.cancelled]
    purchases = []
    for p in task.purchases:
        facts = task.client_facts.get(p.invoice_id, {"goods_received": True, "business_use": True})
        blocked = p.category in BLOCKED_CATEGORIES or not facts["business_use"]
        note = (BLOCKED_CATEGORIES.get(p.category, "personal use") if blocked else "")
        purchases.append(Purchase(p.invoice_id, p.supplier_gstin, p.supplier_state, p.taxable_value, p.rate,
                                  reverse_charge=p.reverse_charge, blocked=blocked,
                                  received=facts["goods_received"], note=note))
    docs = [Doc(d.doc_id, d.supplier_gstin, d.invoice_no, d.taxable_value,
                split_tax(d.taxable_value, d.rate, d.supplier_state == task.filer_gstin[:2]))
            for d in task.ims]
    return Books(task.filer_gstin, task.period, sales, purchases, docs, dict(task.opening_credit))
