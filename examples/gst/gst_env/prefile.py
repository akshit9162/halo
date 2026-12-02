"""Pre-filing check: grade a draft GSTR-3B (official layout) against the client's books.

The same engine that grades RL episodes in the cycle tier computes the correct return
here, so a draft from any agent, tool or person is held to the environment's standard.
Each table cell gets pass/fail with a reason; IMS actions are checked per document.

    python -m gst_env.prefile --case case.json --draft draft.json
    python -m gst_env.prefile --gstin 36... --period 2026-09 --gstr1 gstr1.json \\
        --purchases tally_purchases.csv --gstr2b gstr2b.json --draft draft.json

Exit code 0 when every checked cell passes, 1 otherwise.
"""

import argparse
import json
import math
import sys

from .books import HEADS, Books
from .gstr3b import AMT, BY_ID, INTER_STATE_B2C, TABLES, Computed, cells, compute, section

TOLERANCE = 1  # rupees
UPSTREAM_OF_CASH = ("3.1(a)", "3.1(d)", "4A(3)", "4A(5)", "4B(1)", "4B(2)", "4C")
HEAD_OF = {a: h for h, a in AMT.items()}


def check(books: Books, draft: dict, ims_actions: dict[str, str] | None = None) -> dict:
    truth = compute(books)
    want, got = cells(truth.ret), cells(draft)
    has_payment = section(draft, ("tax_pmt", "paid_cash")) is not None

    rows = []
    for t in TABLES:
        for f in t.fields:
            exp, val = want[t.id][f], got[t.id][f]
            if not t.modelled:
                if val:
                    rows.append(_row(t.id, f, exp, val, "unchecked",
                                     f"{t.title} is not modelled by this check yet; verify by hand"))
                continue
            if t.id == "6.1" and not has_payment:
                rows.append(_row(t.id, f, exp, None, "unchecked", "draft has no tax_pmt.paid_cash block"))
                continue
            ok = _close(val, exp)
            rows.append(_row(t.id, f, exp, val, "pass" if ok else "fail",
                             "" if ok else _explain(t.id, f, exp, val, truth)))
    keys = sorted(set(want[INTER_STATE_B2C]) | set(got[INTER_STATE_B2C]))
    for k in keys:
        exp, val = want[INTER_STATE_B2C].get(k, 0), got[INTER_STATE_B2C].get(k, 0)
        ok = _close(val, exp)
        rows.append(_row(INTER_STATE_B2C, k, exp, val, "pass" if ok else "fail",
                         "" if ok else _explain(INTER_STATE_B2C, k, exp, val, truth)))

    rows += _arithmetic(got)
    _cash_reasons(rows)

    ims = []
    for v in truth.ims:
        row = {"doc_id": v.doc_id, "recommended": v.allowed[0], "allowed": list(v.allowed), "reason": v.reason}
        if ims_actions is not None:
            action = ims_actions.get(v.doc_id, "accept")  # no action = deemed accepted
            row.update(draft=action, status="pass" if action in v.allowed else "fail")
        ims.append(row)

    failed = [r for r in rows if r["status"] == "fail"] + [r for r in ims if r.get("status") == "fail"]
    return {
        "gstin": books.gstin,
        "period": books.period,
        "passed": not failed,
        "failures": len(failed),
        "tables": rows,
        "ims": ims,
        "expected": truth.ret,
    }


def _row(table, field, expected, draft, status, reason) -> dict:
    return {"table": table, "field": field, "expected": _round(expected), "draft": _round(draft),
            "status": status, "reason": reason}


def _round(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return x
    return int(x) if float(x).is_integer() else round(x, 2)


def _close(a: float, b: float) -> bool:
    return not math.isnan(a) and abs(a - b) <= TOLERANCE


def _rs(x: float) -> str:
    """Indian digit grouping: Rs 12,34,567."""
    n = _round(x)
    whole, _, paise = f"{abs(n)}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    while len(head) > 2:
        tail, head = f"{head[-2:]},{tail}", head[:-2]
    grouped = f"{head},{tail}" if head else tail
    return f"Rs {'-' if n < 0 else ''}{grouped}{'.' + paise.ljust(2, '0') if paise else ''}"


def _explain(table: str, field: str, exp: float, val: float, truth: Computed) -> str:
    if math.isnan(val):
        return "draft value is not a number"
    diff = val - exp
    lines = truth.trace.get((table, field), [])
    side = "higher" if diff > 0 else "lower"
    head = f"draft is {_rs(abs(diff))} {side} than expected ({_rs(exp)})."
    # Too high: something left out of the truth went in. Too low: something that belongs is missing.
    pool = [x for x in lines if x.included != (diff > 0)]
    hits = [x for x in pool if abs(x.amount - abs(diff)) <= TOLERANCE]
    if hits:
        x = hits[0]
        verb = "Likely included" if diff > 0 else "Likely missing"
        more = f" (or {len(hits) - 1} other document(s) of the same amount)" if len(hits) > 1 else ""
        return f"{head} {verb}: {x.source}, {_rs(x.amount)}, {x.note}{more}."
    return f"{head} No single document explains it."


def _arithmetic(got: dict) -> list[dict]:
    rows = []
    for a in ("iamt", "camt", "samt"):
        avl = sum(got[t][a] for t in ("4A(1)", "4A(2)", "4A(3)", "4A(4)", "4A(5)"))
        net = avl - got["4B(1)"][a] - got["4B(2)"][a]
        if not _close(got["4C"][a], net):
            rows.append(_row("4C", f"{a} (4A - 4B)", net, got["4C"][a], "fail",
                             f"the draft's own 4C does not equal its 4A minus 4B ({_rs(net)})"))
    return rows


def _cash_reasons(rows: list[dict]) -> None:
    upstream = sorted({r["table"] for r in rows if r["status"] == "fail" and r["table"] in UPSTREAM_OF_CASH})
    for r in rows:
        if r["table"] != "6.1" or r["status"] != "fail":
            continue
        if upstream:
            r["reason"] = (f"follows from the errors in {', '.join(upstream)}; with those fixed, "
                           f"cash payable is {_rs(r['expected'])}")
        elif r["draft"] < r["expected"]:
            r["reason"] = (f"underpays {HEAD_OF[r['field']].upper()} by {_rs(r['expected'] - r['draft'])}; "
                           "the credit available cannot cover it (interest under section 50)")
        else:
            r["reason"] = (f"pays {_rs(r['draft'] - r['expected'])} more {HEAD_OF[r['field']].upper()} cash than needed; "
                           "set off credit in the Rule 88A order (IGST credit first) to minimise cash")


def render(report: dict) -> str:
    out = [f"Pre-filing check  GSTIN {report['gstin']}  period {report['period']}",
           "PASS: every checked cell matches the books." if report["passed"]
           else f"FAIL: {report['failures']} problem(s) found.", ""]
    for r in report["tables"]:
        if r["status"] == "pass":
            continue
        title = BY_ID[r["table"]].title if r["table"] in BY_ID else "Inter-state supplies to unregistered persons"
        out.append(f"[{r['status'].upper()}] {r['table']} {title} / {r['field']}: "
                   f"draft {r['draft']}, expected {r['expected']}")
        out.append(f"    {r['reason']}")
    passed = sum(r["status"] == "pass" for r in report["tables"])
    out.append(f"{passed} table cells pass.")
    if report["ims"]:
        out.append("")
        out.append("IMS")
        for r in report["ims"]:
            status = r.get("status", "advice").upper()
            draft = f" draft={r['draft']}" if "draft" in r else ""
            out.append(f"[{status}] {r['doc_id']}: {r['recommended']}{draft}. {r['reason']}")
    return "\n".join(out)


def _load(path: str):
    with open(path) as f:
        return json.load(f)


def build_books(args) -> tuple[Books, list[str], dict[str, str] | None]:
    from . import imports

    if args.case:
        return Books.from_dict(_load(args.case)), [], None
    if not (args.gstin and args.period):
        raise SystemExit("give --case, or --gstin and --period with the export files")
    books, warnings, actions = Books(args.gstin, args.period), [], None
    blocked = _load(args.blocked_ledgers) if args.blocked_ledgers else {}
    if args.gstr1:
        sales, w = imports.read_gstr1_json(args.gstr1)
        books.sales += sales
        warnings += w
    if args.sales:
        sales, w = imports.read_sales_csv(args.sales, args.gstin)
        books.sales += sales
        warnings += w
    if args.purchases:
        purchases, w = imports.read_purchases_csv(args.purchases, blocked)
        books.purchases += purchases
        warnings += w
    if args.gstr2b:
        docs, actions, w = imports.read_gstr2b_json(args.gstr2b)
        books.gstr2b += docs
        warnings += w
    if args.opening_credit:
        values = [float(x) for x in args.opening_credit.split(",")]
        books.opening_credit = dict(zip(HEADS, values))
    return books, warnings, actions or None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--draft", required=True, help="draft GSTR-3B JSON in the official (GSTN) layout")
    p.add_argument("--case", help="books as one JSON file (gst_env.books.Books)")
    p.add_argument("--gstin")
    p.add_argument("--period", help="YYYY-MM")
    p.add_argument("--gstr1", help="GSTR-1 JSON as downloaded from the portal or offline tool")
    p.add_argument("--sales", help="sales register CSV (Tally-style columns)")
    p.add_argument("--purchases", help="purchase register CSV (Tally-style columns)")
    p.add_argument("--gstr2b", help="GSTR-2B JSON from the portal; IMS actions in it are checked")
    p.add_argument("--blocked-ledgers", help='JSON {"ledger name": "reason ITC is blocked"}')
    p.add_argument("--opening-credit", help="credit ledger balance brought forward: igst,cgst,sgst")
    p.add_argument("--ims-actions", help='JSON {"doc_id": "accept|reject|pending"}')
    p.add_argument("--write-case", help="save the imported books as one case JSON")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = p.parse_args(argv)

    books, warnings, actions_in_2b = build_books(args)
    if args.write_case:
        with open(args.write_case, "w") as f:
            json.dump(books.to_dict(), f, indent=2)
    ims = _load(args.ims_actions) if args.ims_actions else actions_in_2b
    report = check(books, _load(args.draft), ims)
    report["import_warnings"] = warnings
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render(report))
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
