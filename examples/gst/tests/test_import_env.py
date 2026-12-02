"""E4 filing from real-format exports: GSTR-1 and GSTR-2B portal JSON, a Tally purchase register CSV and the credit
ledger. gst-env's own importers must read the rendered files back to the true books, so the files are faithful."""

import json
from collections import Counter

import pytest
from gst_env.books import HEADS, Books
from gst_env.gstr3b import cells, compute, empty_return
from gst_env.imports import read_gstr1_json, read_gstr2b_json, read_purchases_csv
from halo_gst.import_env import (
    BLOCKED_LEDGERS,
    IMPORT_ENVIRONMENT_TYPE,
    GstImportEnvironment,
    ImportSession,
    generate_import_task,
    golden_return,
    import_row,
)
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _reimport(task, tmp_path) -> Books:
    for name, text in task.files.items():
        (tmp_path / name).write_text(text)
    sales, _ = read_gstr1_json(str(tmp_path / "gstr1.json"))
    purchases, _ = read_purchases_csv(str(tmp_path / "purchases.csv"), BLOCKED_LEDGERS)
    docs, _, _ = read_gstr2b_json(str(tmp_path / "gstr2b.json"))
    ledger = json.loads(task.files["credit_ledger.json"])["opening_balance"]
    return Books(task.books.gstin, task.books.period, sales, purchases, docs, {h: ledger[h] for h in HEADS})


@pytest.mark.parametrize("seed", range(60))
def test_importers_rebuild_the_true_return(seed, tmp_path):
    task = generate_import_task(seed)
    assert cells(compute(_reimport(task, tmp_path)).ret) == cells(compute(task.books).ret)


def test_files_vary_like_real_exports():
    headers, spelled_differently, b2cs = Counter(), 0, 0
    for seed in range(40):
        task = generate_import_task(seed)
        headers[task.files["purchases.csv"].splitlines()[0]] += 1
        register_ids = {line.split(",")[2] for line in task.files["purchases.csv"].splitlines()[1:]}
        inums = {
            inv["inum"] for s in json.loads(task.files["gstr2b.json"])["data"]["docdata"]["b2b"] for inv in s["inv"]
        }
        spelled_differently += bool(inums - register_ids)
        b2cs += bool(json.loads(task.files["gstr1.json"]).get("b2cs"))
    assert len(headers) > 3  # Tally export layouts differ by header names
    assert spelled_differently > 20  # suppliers spell invoice numbers their own way
    assert b2cs > 10


def test_files_hide_the_answer():
    task = generate_import_task(3)
    text = "".join(task.files.values())
    assert "blocked" not in text.lower() and "ineligible" not in text.lower()
    assert json.loads(task.files["gstr3b_template.json"]) == empty_return(task.books.gstin, task.books.period)


def test_golden_filing_passes():
    for seed in range(30):
        task = generate_import_task(seed)
        s = ImportSession(task)
        s.call("submit_gstr3b", {"gstr3b": golden_return(task)})
        assert s.result["passed"] and s.result["reward"] == 1.0, seed


def test_blank_template_scores_zero():
    task = generate_import_task(4)
    s = ImportSession(task)
    s.call("submit_gstr3b", {"gstr3b": json.loads(task.files["gstr3b_template.json"])})
    assert not s.result["passed"] and s.result["reward"] == 0.0


def test_leaving_out_the_cash_block_cannot_pass():
    task = generate_import_task(5)
    gold = golden_return(task)
    del gold["tax_pmt"]
    s = ImportSession(task)
    s.call("submit_gstr3b", {"gstr3b": gold})
    assert not s.result["passed"] and s.result["reward"] < 1.0


def test_one_wrong_cell_costs_partial_credit():
    task = generate_import_task(6)
    gold = golden_return(task)
    gold["sup_details"]["osup_det"]["txval"] += 10_000
    s = ImportSession(task)
    s.call("submit_gstr3b", {"gstr3b": json.dumps(gold)})  # JSON text is accepted too
    assert not s.result["passed"] and 0.5 < s.result["reward"] < 1.0


def test_reading_tools_and_errors():
    task = generate_import_task(7)
    s = ImportSession(task)
    names = {f["name"] for f in s.call("list_files", {})["files"]}
    assert names == set(task.files)
    assert s.call("read_file", {"name": "purchases.csv"})["text"] == task.files["purchases.csv"]
    assert "error" in s.call("read_file", {"name": "../secrets"})
    assert "error" in s.call("submit_gstr3b", {"gstr3b": "not json"}) and not s.done
    s.call("submit_gstr3b", {"gstr3b": golden_return(task)})
    assert "error" in s.call("submit_gstr3b", {"gstr3b": golden_return(task)})


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_environment_golden_episode():
    register()
    assert isinstance(build_environment(IMPORT_ENVIRONMENT_TYPE, {"max_turns": 12}), GstImportEnvironment)
    task = generate_import_task(8)
    env = GstImportEnvironment()
    row = import_row(8)
    ids, _ = env.reset([row["prompt"]], [{"seed": 8}])
    step = None
    calls = [
        ("list_files", {}),
        ("read_file", {"name": "gstr2b.json"}),
        ("submit_gstr3b", {"gstr3b": golden_return(task)}),
    ]
    for i, (name, args) in enumerate(calls):
        (step,) = env.step(ids, [""], [{"tool_calls": [_call(name, args, i)]}])
        if name == "read_file":  # a tool parameter called "name" reaches the tool
            reply = json.loads([m.content for m in step.trajectory.messages if m.role == "tool"][-1])
            assert reply["text"] == task.files["gstr2b.json"]
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0
