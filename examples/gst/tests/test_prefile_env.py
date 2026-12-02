"""E3 pre-filing review: a junior's draft GSTR-3B with realistic mistakes; the agent names each wrong cell and its
correct value. The truth is gst-env's own pre-filing check against the client's books."""

import json
from collections import Counter

import pytest
from gst_env.gstr3b import cells, compute
from halo_gst.prefile_env import (
    MUTATIONS,
    PREFILE_ENVIRONMENT_TYPE,
    GstPrefileEnvironment,
    PrefileSession,
    generate_prefile_task,
    golden_corrections,
    prefile_row,
)
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _submit(session, corrections):
    return session.call("submit_review", {"corrections": corrections})


def test_task_is_deterministic_and_has_wrong_cells():
    a, b = generate_prefile_task(7), generate_prefile_task(7)
    assert a.draft == b.draft and a.mutations == b.mutations
    assert a.wrong_cells
    assert cells(a.draft) != cells(compute(a.books).ret)


def test_every_mutation_kind_occurs_and_every_task_has_an_error():
    kinds = Counter()
    for seed in range(300):
        task = generate_prefile_task(seed)
        assert task.wrong_cells, seed
        kinds.update(kind for kind, _ in task.mutations)
    assert set(kinds) == set(MUTATIONS)


def test_registers_hide_the_answer():
    task = generate_prefile_task(11)
    s = PrefileSession(task)
    text = json.dumps(
        [s.call(n, {}) for n in ("get_sales_register", "get_purchase_register", "get_gstr2b", "get_opening_credit")]
    )
    assert '"blocked"' not in text and '"note"' not in text
    assert "expected" not in json.dumps(s.call("get_draft", {}))


@pytest.mark.parametrize("seed", range(40))
def test_golden_review_passes(seed):
    task = generate_prefile_task(seed)
    s = PrefileSession(task)
    out = _submit(s, golden_corrections(task))
    assert s.done and out["passed"]
    assert s.result["passed"] and s.result["reward"] == pytest.approx(1.0)


def test_no_corrections_scores_zero():
    s = PrefileSession(generate_prefile_task(3))
    _submit(s, [])
    assert not s.result["passed"] and s.result["reward"] == 0.0


def test_right_cell_flagged_with_wrong_value_gets_flag_credit_only():
    task = generate_prefile_task(5)
    wrong = [{**c, "value": c["value"] + 1000} for c in golden_corrections(task)]
    s = PrefileSession(task)
    _submit(s, wrong)
    assert not s.result["passed"]
    assert 0.0 < s.result["reward"] <= 0.4 + 1e-9  # full flag F1, no fix credit


def test_breaking_a_correct_cell_costs_more_than_naming_it():
    task = generate_prefile_task(9)
    gold = golden_corrections(task)
    right = cells(task.draft)["3.1(c)"]["txval"]
    assert ("3.1(c)", "txval") not in task.wrong_cells

    def reward(value):
        s = PrefileSession(task)
        _submit(s, [*gold, {"table": "3.1(c)", "field": "txval", "value": value}])
        return s.result

    named, broken = reward(right), reward(right + 5000)
    assert named["passed"] and not broken["passed"]
    assert broken["reward"] < named["reward"] < 1.0


def test_unknown_cell_is_an_error_and_does_not_end():
    s = PrefileSession(generate_prefile_task(1))
    out = _submit(s, [{"table": "9.9", "field": "txval", "value": 1}])
    assert "error" in out and not s.done


def test_second_submit_refused():
    task = generate_prefile_task(2)
    s = PrefileSession(task)
    _submit(s, golden_corrections(task))
    assert "error" in _submit(s, [])


def test_corrections_sent_as_json_text_are_accepted():
    task = generate_prefile_task(4)
    s = PrefileSession(task)
    _submit(s, json.dumps(golden_corrections(task)))
    assert s.result["passed"]


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _episode(seed, calls):
    env = GstPrefileEnvironment()
    row = prefile_row(seed)
    ids, _ = env.reset([row["prompt"]], [{"seed": row["seed"]}])
    step = None
    for i, (name, args) in enumerate(calls):
        (step,) = env.step([ids[0]], [""], [{"tool_calls": [_call(name, args, i)]}])
    return env, step


def test_environment_is_registered_with_the_review_tools():
    register()
    env = build_environment(PREFILE_ENVIRONMENT_TYPE, {"max_turns": 16})
    assert isinstance(env, GstPrefileEnvironment)
    assert {"get_draft", "submit_review", "get_purchase_register"} <= set(env.registry.names())
    row = prefile_row(21)
    assert "draft" in row["prompt"].lower() and row["seed"] == 21


def test_golden_episode_scores_one_and_solves():
    task = generate_prefile_task(13)
    env, step = _episode(13, [("get_draft", {}), ("submit_review", {"corrections": golden_corrections(task)})])
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0


def test_episode_without_submit_scores_zero():
    env, step = _episode(13, [("get_draft", {})])
    assert not step.done
