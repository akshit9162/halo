"""E5 GSTR-1 preparation: the month's sales register (invoices, credit notes, cancellations) becomes GSTR-1 in GSTN's
JSON layout. Grading compares table cells: B2B, B2CL, B2CS, CDNR, nil-rated, HSN (B2B and B2C) and documents issued."""

import copy
import json
from collections import Counter

import pytest
from gst_env.imports import read_gstr1_json
from halo_gst.gstr1_env import (
    B2CL_THRESHOLD,
    GSTR1_ENVIRONMENT_TYPE,
    GstGstr1Environment,
    Gstr1Session,
    generate_gstr1_task,
    golden_gstr1,
    gstr1_cells,
    gstr1_notes,
    gstr1_row,
)
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _submit(task, gstr1):
    s = Gstr1Session(task)
    s.call("submit_gstr1", {"gstr1": gstr1})
    return s.result


def _register(task):
    return Gstr1Session(task).call("get_sales_register", {})["csv"]


def test_task_is_deterministic():
    assert golden_gstr1(generate_gstr1_task(5)) == golden_gstr1(generate_gstr1_task(5))
    assert _register(generate_gstr1_task(5)) == _register(generate_gstr1_task(5))


def test_every_table_and_trap_occurs():
    seen = Counter()
    for seed in range(200):
        task = generate_gstr1_task(seed)
        gold = golden_gstr1(task)
        seen.update(k for k in ("b2b", "b2cl", "b2cs", "cdnr", "nil") if gold.get(k))
        seen["hsn_b2c"] += bool(gold["hsn"].get("hsn_b2c"))
        seen["cancelled"] += any(r.status == "Cancelled" for r in task.invoices)
        seen["b2c_credit_note"] += any(n.customer_gstin is None for n in task.notes)
        # taxable value at or under Rs 1 lakh but invoice value over it: still B2CL
        seen["b2cl_by_tax"] += any(
            r.customer_gstin is None and r.pos != "36" and r.taxable_value <= B2CL_THRESHOLD < r.invoice_value
            for r in task.invoices
            if r.status == "Issued"
        )
        seen["messy_gstin"] += any(r.customer_gstin and r.gstin_as_written != r.customer_gstin for r in task.invoices)
    for key in (
        "b2b",
        "b2cl",
        "b2cs",
        "cdnr",
        "nil",
        "hsn_b2c",
        "cancelled",
        "b2c_credit_note",
        "b2cl_by_tax",
        "messy_gstin",
    ):
        assert seen[key] >= 10, (key, seen)


def test_register_hides_the_answer():
    text = _register(generate_gstr1_task(3)).lower()
    for word in ("b2cl", "b2cs", "b2b", "cdnr", "hsn_b2"):
        assert word not in text


@pytest.mark.parametrize("seed", range(40))
def test_golden_gstr1_passes(seed):
    task = generate_gstr1_task(seed)
    result = _submit(task, golden_gstr1(task))
    assert result["passed"] and result["reward"] == 1.0


def test_cancelled_invoice_is_left_out_of_tables_but_counted_in_documents():
    task = next(t for t in map(generate_gstr1_task, range(200)) if any(r.status == "Cancelled" for r in t.invoices))
    gold = golden_gstr1(task)
    cancelled = {r.invoice_id for r in task.invoices if r.status == "Cancelled"}
    reported = {i["inum"] for e in gold.get("b2b", []) + gold.get("b2cl", []) for i in e["inv"]}
    assert not cancelled & reported
    (inv_docs,) = [d for d in gold["doc_issue"]["doc_det"] if d["doc_num"] == 1]
    assert inv_docs["docs"][0]["cancel"] == len(cancelled)


def test_empty_return_scores_zero():
    task = generate_gstr1_task(4)
    result = _submit(task, {"gstin": task.gstin, "fp": golden_gstr1(task)["fp"]})
    assert not result["passed"] and result["reward"] == 0.0


def test_one_wrong_cell_costs_partial_credit():
    task = next(t for t in map(generate_gstr1_task, range(50)) if golden_gstr1(t).get("b2b"))
    gold = golden_gstr1(task)
    gold["b2b"][0]["inv"][0]["itms"][0]["itm_det"]["txval"] += 5_000
    result = _submit(task, gold)
    assert not result["passed"] and 0.8 < result["reward"] < 1.0


def test_invented_row_costs_credit():
    task = generate_gstr1_task(6)
    gold = golden_gstr1(task)
    extra = copy.deepcopy(gold)
    extra.setdefault("b2cs", []).append(
        {
            "sply_ty": "INTER",
            "pos": "07",
            "typ": "OE",
            "rt": 18,
            "txval": 1000,
            "iamt": 180,
            "camt": 0,
            "samt": 0,
            "csamt": 0,
        }
    )
    result = _submit(task, extra)
    assert not result["passed"] and result["reward"] < 1.0


def test_b2c_sale_misfiled_as_b2cs_instead_of_b2cl_fails():
    task = next(t for t in map(generate_gstr1_task, range(200)) if golden_gstr1(t).get("b2cl"))
    gold = golden_gstr1(task)
    moved = copy.deepcopy(gold)
    entry = moved["b2cl"].pop(0)
    if not moved["b2cl"]:
        del moved["b2cl"]
    for inv in entry["inv"]:
        d = inv["itms"][0]["itm_det"]
        moved.setdefault("b2cs", []).append(
            {
                "sply_ty": "INTER",
                "pos": entry["pos"],
                "typ": "OE",
                "rt": d["rt"],
                "txval": d["txval"],
                "iamt": d["iamt"],
                "camt": 0,
                "samt": 0,
                "csamt": 0,
            }
        )
    assert not _submit(task, moved)["passed"]


def test_cells_ignore_order_case_and_row_splits():
    task = next(t for t in map(generate_gstr1_task, range(50)) if len(golden_gstr1(t).get("b2b", [])) > 1)
    gold = golden_gstr1(task)
    shuffled = copy.deepcopy(gold)
    shuffled["b2b"].reverse()
    shuffled["b2b"][0]["ctin"] = shuffled["b2b"][0]["ctin"].lower()
    assert gstr1_cells(shuffled) == gstr1_cells(gold)


def test_text_json_and_errors():
    task = generate_gstr1_task(7)
    s = Gstr1Session(task)
    assert "error" in s.call("submit_gstr1", {"gstr1": "not json"}) and not s.done
    assert "error" in s.call("nope", {})
    s.call("submit_gstr1", {"gstr1": json.dumps(golden_gstr1(task))})
    assert s.result["passed"]
    assert "error" in s.call("submit_gstr1", {"gstr1": golden_gstr1(task)})


def test_notes_explain_the_traps():
    for seed in range(200):
        task = generate_gstr1_task(seed)
        if any(r.status == "Cancelled" for r in task.invoices) and task.notes:
            break
    notes = gstr1_notes(task)
    assert "cancelled" in notes.lower() and "credit note" in notes.lower()
    assert "e+0" not in notes


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_environment_golden_episode():
    register()
    assert isinstance(build_environment(GSTR1_ENVIRONMENT_TYPE, {"max_turns": 8}), GstGstr1Environment)
    task = generate_gstr1_task(8)
    env = GstGstr1Environment()
    row = gstr1_row(8)
    ids, _ = env.reset([row["prompt"]], [{"seed": 8}])
    step = None
    for i, (name, args) in enumerate([("get_sales_register", {}), ("submit_gstr1", {"gstr1": golden_gstr1(task)})]):
        (step,) = env.step(ids, [""], [{"tool_calls": [_call(name, args, i)]}])
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0


@pytest.mark.parametrize("seed", range(40))
def test_gst_env_importer_reads_the_golden_return_back_to_the_register(seed, tmp_path):
    task = generate_gstr1_task(seed)
    path = tmp_path / "gstr1.json"
    path.write_text(json.dumps(golden_gstr1(task)))
    sales, _ = read_gstr1_json(str(path))
    totals = Counter()
    for s in sales:  # the nil table carries no place of supply, so nil-rated sales compare as one total
        totals[(s.place_of_supply, s.rate) if s.rate else "nil"] += s.taxable_value
    want = Counter()
    for v in task.invoices:
        if v.status == "Issued":
            want[(v.pos, v.rate) if v.rate else "nil"] += v.taxable_value
    for n in task.notes:
        if n.customer_gstin is None:  # B2C credit notes are netted into B2CS; CDNR is outside the importer
            want[(n.pos, n.rate)] -= n.taxable_value
    assert +totals == +want


def test_dates_follow_serials_and_notes_follow_their_invoice():
    for seed in range(100):
        task = generate_gstr1_task(seed)
        days = [int(v.date[:2]) for v in task.invoices]
        assert days == sorted(days), seed
        by_id = {v.invoice_id: v for v in task.invoices}
        for n in task.notes:
            assert int(n.date[:2]) >= int(by_id[n.against].date[:2]), seed
