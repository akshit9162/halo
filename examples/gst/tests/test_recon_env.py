"""E6 GSTR-2B reconciliation: match the client's purchase register (Tally CSV) against the portal's GSTR-2B JSON, give
each supplier document a status and its IMS action, list purchases missing from GSTR-2B and the credit they put at
risk. The truth for every document is gst-env's own IMS verdict."""

import copy
import json
from collections import Counter

import pytest
from gst_env.gstr3b import compute
from halo_gst.recon_env import (
    RECON_ENVIRONMENT_TYPE,
    STATUSES,
    GstReconEnvironment,
    ReconSession,
    generate_recon_task,
    golden_reconciliation,
    recon_notes,
    recon_row,
)
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _submit(task, rec):
    s = ReconSession(task)
    s.call("submit_reconciliation", rec)
    return s.result


def test_files_are_the_register_and_gstr2b_only():
    task = generate_recon_task(80_001)
    assert set(task.files) == {"purchases.csv", "gstr2b.json"}
    text = "".join(task.files.values()).lower()
    assert "blocked" not in text and "ineligible" not in text


def test_every_status_occurs():
    seen = Counter()
    for seed in range(80_000, 80_200):
        rec = golden_reconciliation(generate_recon_task(seed))
        seen.update(d["status"] for d in rec["documents"])
        seen["missing"] += bool(rec["missing_in_gstr2b"])
    assert set(STATUSES) <= set(seen) and all(seen[s] >= 20 for s in STATUSES), seen
    assert seen["missing"] >= 20


def test_statuses_agree_with_gst_env_ims_verdicts():
    for seed in range(80_000, 80_060):
        task = generate_recon_task(seed)
        verdicts = compute(task.books).ims
        docs = golden_reconciliation(task)["documents"]
        assert len(docs) == len(verdicts)
        for d, v in zip(docs, verdicts, strict=True):
            assert d["ims_action"] in v.allowed
            if d["status"] == "blocked":
                assert "4B(1)" in v.reason
            if d["status"] == "matched":
                assert v.reason == "matches the purchase register"


@pytest.mark.parametrize("seed", range(80_000, 80_040))
def test_golden_reconciliation_passes(seed):
    task = generate_recon_task(seed)
    result = _submit(task, golden_reconciliation(task))
    assert result["passed"] and result["reward"] == 1.0


def test_accepting_everything_scores_zero_when_there_are_exceptions():
    task = next(
        t
        for t in map(generate_recon_task, range(80_000, 80_200))
        if any(d["status"] != "matched" for d in golden_reconciliation(t)["documents"])
        and golden_reconciliation(t)["missing_in_gstr2b"]
    )
    gold = golden_reconciliation(task)
    lazy = {
        "documents": [{**d, "status": "matched", "ims_action": "accept"} for d in gold["documents"]],
        "missing_in_gstr2b": [],
        "itc_at_risk": 0,
    }
    result = _submit(task, lazy)
    assert not result["passed"] and result["reward"] == 0.0


def test_supplier_spelling_of_invoice_numbers_is_accepted():
    task = next(
        t
        for t in map(generate_recon_task, range(80_000, 80_100))
        if any(a != b for a, b in t.supplier_spelling.items())
    )
    gold = golden_reconciliation(task)
    respelled = copy.deepcopy(gold)
    for d in respelled["documents"]:
        d["invoice_no"] = task.supplier_spelling.get(d["invoice_no"], d["invoice_no"])
        d["supplier_gstin"] = d["supplier_gstin"].lower()
    assert _submit(task, respelled)["passed"]


def test_wrong_ims_action_on_an_exception_costs_credit():
    task = next(
        t
        for t in map(generate_recon_task, range(80_000, 80_200))
        if any(d["status"] == "not_received" for d in golden_reconciliation(t)["documents"])
    )
    gold = golden_reconciliation(task)
    bad = copy.deepcopy(gold)
    next(d for d in bad["documents"] if d["status"] == "not_received")["ims_action"] = "accept"
    result = _submit(task, bad)
    assert not result["passed"] and 0.0 < result["reward"] < 1.0


def test_flagging_a_clean_document_costs_credit():
    task = generate_recon_task(80_003)
    gold = golden_reconciliation(task)
    bad = copy.deepcopy(gold)
    clean = next(d for d in bad["documents"] if d["status"] == "matched")
    clean.update(status="not_in_books", ims_action="reject")
    assert _submit(task, bad)["reward"] < 1.0


def test_reverse_charge_purchases_are_not_missing():
    task = next(
        t for t in map(generate_recon_task, range(80_000, 80_200)) if any(p.reverse_charge for p in t.books.purchases)
    )
    missing = set(golden_reconciliation(task)["missing_in_gstr2b"])
    assert not missing & {p.invoice_id for p in task.books.purchases if p.reverse_charge}


def test_wrong_risk_amount_fails():
    task = next(
        t for t in map(generate_recon_task, range(80_000, 80_200)) if golden_reconciliation(t)["missing_in_gstr2b"]
    )
    gold = golden_reconciliation(task)
    assert gold["itc_at_risk"] > 0
    result = _submit(task, {**gold, "itc_at_risk": gold["itc_at_risk"] + 500})
    assert not result["passed"] and result["reward"] < 1.0


def test_errors_do_not_end_the_task():
    task = generate_recon_task(80_007)
    s = ReconSession(task)
    assert "error" in s.call("read_file", {"name": "gstr3b.json"})
    bad = s.call("submit_reconciliation", {"documents": [{"status": "fine"}], "missing_in_gstr2b": []})
    assert "error" in bad and not s.done
    s.call("submit_reconciliation", golden_reconciliation(task))
    assert s.result["passed"]
    assert "error" in s.call("submit_reconciliation", golden_reconciliation(task))


def test_notes_explain_each_exception():
    task = next(
        t
        for t in map(generate_recon_task, range(80_000, 80_200))
        if {d["status"] for d in golden_reconciliation(t)["documents"]} >= {"value_mismatch", "not_received"}
    )
    notes = recon_notes(task)
    assert "16(2)(b)" in notes and "amend" in notes and "e+0" not in notes


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_environment_golden_episode():
    register()
    assert isinstance(build_environment(RECON_ENVIRONMENT_TYPE, {"max_turns": 8}), GstReconEnvironment)
    seed = 80_008
    task = generate_recon_task(seed)
    env = GstReconEnvironment()
    ids, _ = env.reset([recon_row(seed)["prompt"]], [{"seed": seed}])
    calls = [("read_file", {"name": "gstr2b.json"}), ("submit_reconciliation", golden_reconciliation(task))]
    step = None
    for i, (name, args) in enumerate(calls):
        (step,) = env.step(ids, [""], [{"tool_calls": [_call(name, args, i)]}])
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0
