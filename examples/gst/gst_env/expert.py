"""A careful CA working the monthly cycle through the portal tools.

The expert sees only what the tools return, so its log is a valid demonstration: a
golden trajectory with a one-line reason before every call. Each habit flag switches one
professional habit off, which turns the same episode into a failure-aware negative.
"""

import re

from .cycle import CycleSession, CycleTask
from .rules import BLOCKED_CATEGORIES
from .solver import HEADS, minimum_cash

HABITS = ("amend", "ask", "ims", "skip_cancelled", "reverse_blocked", "summary")


def _tax(value: int, rate: int, state: str, home: str) -> dict[str, int]:
    tax = value * rate // 100
    return {"igst": 0, "cgst": tax // 2, "sgst": tax // 2} if state == home else {"igst": tax, "cgst": 0, "sgst": 0}


def _zero() -> dict[str, int]:
    return {h: 0 for h in HEADS}


class Expert:
    def __init__(self, task: CycleTask, client_summary: bool = False, **habits: bool):
        unknown = set(habits) - set(HABITS)
        if unknown:
            raise ValueError(f"unknown habits {sorted(unknown)}")
        self.on = {h: habits.get(h, True) for h in HABITS}
        self.session = CycleSession(task, client_summary=client_summary)
        self.home = task.filer_gstin[:2]
        self.reasons: list[str] = []

    def _call(self, why: str, name: str, args: dict | None = None) -> dict:
        self.reasons.append(why)
        return self.session.call(name, args or {})

    def run(self) -> CycleSession:
        sales = self._call("Start with the client's sales register.", "get_sales_register")["sales"]
        purchases = self._call("Then the purchase register and its remarks.", "get_purchase_register")["purchases"]
        messages = self._call("Check the client's messages before filing anything.", "read_messages")["messages"]
        ledger = self._call("Note the credit brought forward for the set-off.", "get_credit_ledger")["opening_balance"]

        cancelled = set()
        if self.on["skip_cancelled"]:
            cancelled = {m.split()[0] for m in messages if "cancelled" in m}
        entries = [{"invoice_id": s["invoice_id"], "customer_gstin": s["customer_gstin"],
                    "place_of_supply": s["customer_state"], "taxable_value": s["taxable_value"], "rate": s["rate"]}
                   for s in sales if s["invoice_id"] not in cancelled]
        why = "File GSTR-1 with every issued sale" + (f", leaving out {', '.join(sorted(cancelled))} which the client says was cancelled." if cancelled else ".")
        self._call(why, "gstr1_file", {"entries": entries})

        late = self._call("Re-read messages: corrections often arrive after GSTR-1 is filed.", "read_messages")["messages"]
        fixes = []
        for m in late:
            hit = re.match(r"Correction for (\S+): the taxable value is Rs (\d+)", m)
            if hit and self.on["amend"]:
                e = next(e for e in entries if e["invoice_id"] == hit.group(1))
                fixes.append({**e, "taxable_value": int(hit.group(2))})
        if fixes:
            self._call(f"Amend {fixes[0]['invoice_id']} in GSTR-1A to the corrected value.", "gstr1a_amend", {"entries": fixes})

        facts: dict[str, dict[str, bool]] = {}
        for p in purchases:
            if not (p["remark"] and self.on["ask"]):
                continue
            q = "business_use" if p["category"] == "miscellaneous" else "goods_received"
            answer = self._call(f"{p['invoice_id']} is remarked \"{p['remark']}\"; only the client knows, so ask.",
                                "ask_client", {"invoice_id": p["invoice_id"], "question": q})["answer"]
            facts[p["invoice_id"]] = {q: answer == "yes"}

        docs = self._call("Review every supplier upload in IMS.", "ims_list")["documents"]
        by_no = {p["invoice_id"]: p for p in purchases}
        reversed_ = _zero()
        for d in docs:
            p = by_no.get(d["invoice_no"])
            f = facts.get(d["invoice_no"], {})
            action, why = "accept", f"{d['doc_id']} matches {d['invoice_no']} in the books: accept."
            if self.on["ims"]:
                if p is None or p["supplier_gstin"] != d["supplier_gstin"]:
                    action, why = "reject", f"{d['doc_id']} ({d['invoice_no']}) is not in the purchase register: reject."
                elif p["taxable_value"] != d["taxable_value"]:
                    action, why = "reject", (f"{d['doc_id']} shows Rs {d['taxable_value']} but the books say "
                                             f"Rs {p['taxable_value']}: reject so the supplier amends it.")
                elif not f.get("goods_received", True):
                    action, why = "pending", f"{d['invoice_no']} has not been received yet: keep it pending."
            self._call(why, "ims_action", {"doc_id": d["doc_id"], "action": action})
            blocked = p is not None and (p["category"] in BLOCKED_CATEGORIES or not f.get("business_use", True))
            if action == "accept" and blocked and self.on["reverse_blocked"]:
                for h, v in _tax(d["taxable_value"], d["rate"], d["supplier_state"], self.home).items():
                    reversed_[h] += v

        auto = self._call("Prepare GSTR-3B; 3.1 and 4A(5) fill in from GSTR-1/1A and GSTR-2B.",
                          "gstr3b_prepare")["auto_filled_locked"]
        rcm = _zero()
        for p in purchases:
            if p["reverse_charge"]:
                for h, v in _tax(p["taxable_value"], p["rate"], p["supplier_state"], self.home).items():
                    rcm[h] += v
        credit = {h: ledger[h] + auto["4a_5_itc_from_gstr2b"][h] + rcm[h] - reversed_[h] for h in HEADS}
        cash = minimum_cash(auto["3_1_a_tax"], credit)
        for h in HEADS:
            cash[h] += rcm[h]
        self._call("File 3B: reverse charge in 3.1(d) and 4A(3), blocked credit reversed in 4B(1), and cash per head "
                   "after Rule 88A set-off (IGST credit first, split to minimise cash); reverse-charge tax in cash.",
                   "gstr3b_file", {"gstr3b": {"rcm_tax_3_1_d": rcm, "itc_rcm_4a_3": rcm,
                                              "itc_reversed_blocked_4b_1": reversed_,
                                              "itc_reversed_other_4b_2": _zero(), "cash_payable": cash}})

        if self.session.client_summary:
            chase = [d["invoice_no"] for d in docs if self.session.ims_actions.get(d["doc_id"]) in ("reject", "pending")]
            total = sum(cash.values())
            text = f"GSTR-1 and GSTR-3B for {self.session.task.period} are filed. Please pay Rs {total:,} in cash."
            if chase and self.on["summary"]:
                text += f" Please follow up with suppliers on {', '.join(chase)}: rejected or pending in IMS."
            self._call("Tell the client what to pay and what to chase.", "send_client_summary", {"message": text})
        return self.session


def expert(task: CycleTask, client_summary: bool = False, **habits: bool) -> CycleSession:
    return Expert(task, client_summary, **habits).run()
