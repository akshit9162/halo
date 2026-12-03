"""GstCycleEnvironment: gst-env's monthly cycle tier (GSTR-1, IMS, GSTR-3B, client summary) inside Halo."""

import json
import pickle

import pytest
from gst_env.cycle import SUMMARY_TOOL, TOOLS, generate_cycle_task
from gst_env.expert import expert
from gst_env.process import communication
from halo_gst.cycle_env import GstCycleEnvironment, cycle_row
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    REWARD_COMPONENTS_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _start(env, seed):
    row = cycle_row(seed)
    ids, _ = env.reset([row["prompt"]], [{"seed": row["seed"]}])
    return ids[0]


def _replay(env, eid, log):
    step = None
    for i, entry in enumerate(log):
        (step,) = env.step([eid], [""], [{"tool_calls": [_call(entry["name"], entry["args"] or {}, i)]}])
        got = json.loads([m.content for m in step.trajectory.messages if m.role == "tool"][-1])
        assert got == entry["result"], entry["name"]
    return step


def _objective(step):
    return step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]


def test_tools_match_gst_env_cycle_tier():
    assert sorted(GstCycleEnvironment().registry.names()) == sorted(t["name"] for t in TOOLS)
    with_summary = GstCycleEnvironment(client_summary=True).registry.names()
    assert SUMMARY_TOOL["name"] in with_summary


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_expert_episode_scores_one(seed):
    env = GstCycleEnvironment()
    eid = _start(env, seed)
    step = _replay(env, eid, expert(generate_cycle_task(seed)).log)
    assert step.done
    assert _objective(step) == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)["outcome/process_score"] == 1.0


def test_client_summary_variant_ends_only_after_summary():
    env = GstCycleEnvironment(client_summary=True)
    eid = _start(env, 6)
    log = expert(generate_cycle_task(6), client_summary=True).log
    assert log[-1]["name"] == "send_client_summary"
    step = _replay(env, eid, log[:-1])
    assert not step.done  # GSTR-3B filed, summary still owed
    step = _replay(env, eid, log[-1:])
    assert step.done
    assert _objective(step) == 1.0


def test_client_summary_variant_fails_an_episode_that_never_sends_the_summary():
    env = GstCycleEnvironment(client_summary=True)
    eid = _start(env, 6)
    log = expert(generate_cycle_task(6), client_summary=True).log
    _replay(env, eid, log[:-1])  # a correct GSTR-3B, then the episode ends on plain text
    (step,) = env.step([eid], ["Filed. All done."], [{"content": "Filed. All done."}])
    assert step.done
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
    assert _objective(step) < 1.0


@pytest.mark.parametrize(
    ("message", "stated"),
    [
        ("Please pay Rs 12,345 in cash.", True),
        ("Cash payable: Rs 12,345 (IGST 2,345, CGST 5,000, SGST 5,000).", True),
        ("IGST 2,345 and CGST 5,000; the total is Rs 12,345.", True),
        ("Please pay Rs 1, 2, 3, 12,345, 99,999 in cash.", False),  # the right figure buried in a list
        ("Figures: 12,345 and 678.", False),  # never said what to pay
    ],
)
def test_client_message_states_the_cash_to_pay_not_just_mentions_it(message, stated):
    task = generate_cycle_task(6)
    assert communication(task, message, 12345)["cash_stated"] is stated


def test_filing_zero_cash_scores_below_one():
    env = GstCycleEnvironment()
    eid = _start(env, 9)
    log = expert(generate_cycle_task(9)).log
    *before, last = log
    _replay(env, eid, before)
    bad = json.loads(json.dumps(last["args"]))
    bad["gstr3b"]["cash_payable"] = {"igst": 0, "cgst": 0, "sgst": 0}
    (step,) = env.step([eid], [""], [{"tool_calls": [_call("gstr3b_file", bad, 99)]}])
    assert step.done
    assert _objective(step) < 1.0


def test_parallel_cycle_episodes_isolated():
    env = GstCycleEnvironment()
    seeds = [20, 21, 22, 23]
    ids = [_start(env, s) for s in seeds]
    steps = env.step(ids, [""] * len(ids), [{"tool_calls": [_call("get_sales_register", {}, 0)]}] * len(ids))
    for s, step in zip(seeds, steps, strict=True):
        got = json.loads([m.content for m in step.trajectory.messages if m.role == "tool"][-1])
        assert [x["invoice_id"] for x in got["sales"]] == [x.invoice_id for x in generate_cycle_task(s).sales]


def test_missing_seed_is_invalid():
    env = GstCycleEnvironment(max_turns=1)
    ids, _ = env.reset(["file"], [{}])
    (step,) = env.step(ids, [""], [{"tool_calls": [_call("get_credit_ledger", {}, 0)]}])
    assert step.done
    assert step.trajectory.info[EPISODE_INVALID_KEY] is True


def test_cycle_registered_and_pickles():
    register()
    env = build_environment("gst_cycle", {"max_turns": 40})
    assert isinstance(env, GstCycleEnvironment)
    _start(env, 1)
    pickle.loads(pickle.dumps(env))


def test_cycle_row_has_no_answer():
    assert set(cycle_row(5)) == {"prompt", "seed"}
