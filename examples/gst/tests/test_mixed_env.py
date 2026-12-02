"""E8 one environment for every GST tier, so a single RL run trains on all of them. The row names its tier; the union
of the tiers' tools is the run's one tool schema; the trainer's metrics split by tier through the episode slice."""

import json

import pytest
from halo_gst.datasets import TIER_ROWS, mixed_prompt_rows, rows_digest, to_dataset
from halo_gst.gstr1_env import generate_gstr1_task, golden_gstr1
from halo_gst.mixed_env import MIXED_ENVIRONMENT_TYPE, TIERS, GstMixedEnvironment, union_tool_specs
from halo_gst.recon_env import generate_recon_task, golden_reconciliation
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY, REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _episode(env, row, calls):
    ids, _ = env.reset([row["prompt"]], [{k: v for k, v in row.items() if k != "prompt"}])
    step = None
    for i, (name, args) in enumerate(calls):
        (step,) = env.step(ids, [""], [{"tool_calls": [_call(name, args, i)]}])
    return step


def test_union_has_every_tier_tool_once_and_shared_names_agree():
    specs = union_tool_specs()
    names = [s["name"] for s in specs]
    assert len(names) == len(set(names))
    assert {
        "submit_gstr1",
        "submit_reconciliation",
        "submit_review",
        "submit_gstr3b",
        "read_file",
        "submit_answer",
    } <= set(names)


def test_union_holds_every_tiers_own_tools():
    union = {s["name"] for s in union_tool_specs()}
    for name, cls in TIERS.items():
        assert set(cls().registry.names()) <= union, name


def test_registered_and_tools_cover_every_tier():
    register()
    env = build_environment(MIXED_ENVIRONMENT_TYPE, {"max_turns": 40})
    assert isinstance(env, GstMixedEnvironment)
    assert set(env.registry.names()) == {s["name"] for s in union_tool_specs()}


def test_rows_route_to_their_tier_and_are_sliced():
    env = GstMixedEnvironment()
    rows = {r["tier"]: r for r in mixed_prompt_rows(per_tier=2, split="eval")}
    assert set(rows) == set(TIERS)
    seed = rows["gst_gstr1"]["seed"]
    step = _episode(env, rows["gst_gstr1"], [("submit_gstr1", {"gstr1": golden_gstr1(generate_gstr1_task(seed))})])
    assert step.done and step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0
    assert step.trajectory.info[EPISODE_SLICES_KEY]["tier"] == "gst_gstr1"


def test_another_tiers_tool_is_an_error_not_a_crash():
    env = GstMixedEnvironment()
    row = next(r for r in mixed_prompt_rows(per_tier=1, split="eval") if r["tier"] == "gst_recon")
    task = generate_recon_task(row["seed"])
    step = _episode(
        env, row, [("submit_gstr1", {"gstr1": {}}), ("submit_reconciliation", golden_reconciliation(task))]
    )
    replies = [m.content for m in step.trajectory.messages if m.role == "tool"]
    assert "unknown tool" in replies[0]
    assert step.done and step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0


def test_cycle_rows_keep_their_client_summary_flag():
    env = GstMixedEnvironment()
    rows = [r for r in mixed_prompt_rows(per_tier=4, split="eval") if r["tier"] == "gst_cycle"]
    assert {r["client_summary"] for r in rows} == {True, False}
    for r in rows:
        ids, _ = env.reset([r["prompt"]], [{k: v for k, v in r.items() if k != "prompt"}])
        (step,) = env.step(ids, [""], [{"tool_calls": [_call("get_credit_ledger", {}, 0)]}])
        assert step.trajectory.info["_gst_session"].client_summary is r["client_summary"]


def test_unknown_tier_grades_invalid():
    env = GstMixedEnvironment()
    step = _episode(env, {"prompt": "x", "seed": 1, "tier": "gst_nope"}, [("read_file", {"name": "a"})])
    assert "gst" not in step.trajectory.info or not step.trajectory.info["gst"].get("passed")
    assert EPISODE_SLICES_KEY not in step.trajectory.info


@pytest.mark.parametrize("split", ["train", "eval"])
def test_mixed_rows_are_balanced_deterministic_and_use_each_tiers_own_seeds(split):
    rows = mixed_prompt_rows(per_tier=5, split=split)
    assert rows == mixed_prompt_rows(per_tier=5, split=split)
    assert sorted({r["tier"] for r in rows}) == sorted(TIERS)
    assert all(sum(r["tier"] == t for r in rows) == 5 for t in TIERS)
    assert set(TIER_ROWS) == set(TIERS)
    for r in rows:
        train, ev, _ = TIER_ROWS[r["tier"]]
        assert r["seed"] in (train if split == "train" else ev)


MIXED_EVAL_DIGEST = "3d7615581f80bcc4d30f935f131d8e6d815e460f7e3219d6ed9fe5d7b5bb0ab1"


def test_mixed_eval_split_fixed():
    assert rows_digest(mixed_prompt_rows(per_tier=50, split="eval")) == MIXED_EVAL_DIGEST


def test_built_dataset_keeps_every_rows_columns():
    """Dataset.from_list takes its columns from the first row: a cycle row's client_summary must survive a
    non-cycle first row in the published split."""
    rows = sorted(mixed_prompt_rows(per_tier=4, split="eval"), key=lambda r: r["tier"] == "gst_cycle")
    assert "client_summary" not in rows[0]
    ds = to_dataset(rows)
    assert "client_summary" in ds.column_names
    cycle = [r for r in ds if r["tier"] == "gst_cycle"]
    assert {r["client_summary"] for r in cycle} == {True, False}
    assert all(r["client_summary"] is None for r in ds if r["tier"] != "gst_cycle")
