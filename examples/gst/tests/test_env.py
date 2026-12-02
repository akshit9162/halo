"""GstFilingEnvironment: gst-env's GSTR-3B tools and grade inside Halo's native tool-use protocol."""

import json
import pickle

import pytest
from gst_env.generator import generate_task
from gst_env.solver import solve
from gst_env.tools import FilingSession
from halo_gst.env import ENVIRONMENT_TYPE, GstFilingEnvironment, build_registry, row_for_seed
from halo_gst.golden import golden_calls, golden_turns
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    REWARD_COMPONENTS_KEY,
    SOLVE_RATE_KEY,
    solve_verdict,
)
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _call(name: str, args: dict, i: int) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _act(env, eid, name, args, i=0):
    (step,) = env.step([eid], [""], [{"tool_calls": [_call(name, args, i)]}])
    return step


def _objective(step) -> float:
    return step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY]


def _start(env, seed=7, difficulty="medium"):
    row = row_for_seed(seed, difficulty)
    ids, _ = env.reset([row["prompt"]], [{"seed": row["seed"], "difficulty": row["difficulty"]}])
    return ids[0]


def test_registry_exposes_the_five_filing_tools():
    assert sorted(build_registry().names()) == [
        "describe_category",
        "get_credit_ledger",
        "get_invoice",
        "list_invoices",
        "submit_return",
    ]


def test_golden_episode_scores_one():
    env = GstFilingEnvironment()
    eid = _start(env)
    step = None
    for t, turn in enumerate(golden_turns(generate_task(7, "medium"))):
        calls = [_call(name, args, f"{t}_{i}") for i, (name, args) in enumerate(turn)]
        (step,) = env.step([eid], [""], [{"tool_calls": calls}])
    assert step.done
    assert _objective(step) == 1.0
    assert step.trajectory.info["gst"]["passed"] is True


@pytest.mark.parametrize("seed", [9001, 9002, 9003])
def test_golden_fits_in_default_turns_on_hard(seed):
    task = generate_task(seed, "hard")
    assert len(golden_turns(task)) <= GstFilingEnvironment.DEFAULT_MAX_TURNS
    assert golden_calls(task)[-1][0] == "submit_return"


def test_bad_submission_grades_zero():
    env = GstFilingEnvironment()
    eid = _start(env)
    step = _act(env, eid, "submit_return", {"gstr3b": {"total_cash_payable": "1,23,456"}})
    assert step.done
    assert _objective(step) == 0.0


def test_second_submit_refused():
    env = GstFilingEnvironment()
    eid = _start(env)
    truth = solve(generate_task(7, "medium"))
    (step,) = env.step(
        [eid],
        [""],
        [{"tool_calls": [_call("submit_return", {"gstr3b": truth}, 0), _call("submit_return", {"gstr3b": {}}, 1)]}],
    )
    results = [m.content for m in step.trajectory.messages if m.role == "tool"]
    assert "error" in results[1]
    assert _objective(step) == 1.0


def test_no_submit_grades_zero():
    env = GstFilingEnvironment(max_turns=2)
    eid = _start(env)
    _act(env, eid, "get_credit_ledger", {}, 0)
    step = _act(env, eid, "get_credit_ledger", {}, 1)
    assert step.done
    assert _objective(step) == 0.0
    assert step.trajectory.info[REWARD_COMPONENTS_KEY]["reward/submitted"] == 0.0


def test_parallel_episodes_isolated():
    env = GstFilingEnvironment()
    seeds = list(range(100, 108))
    rows = [row_for_seed(s, "hard") for s in seeds]
    ids, _ = env.reset([r["prompt"] for r in rows], [{"seed": r["seed"], "difficulty": r["difficulty"]} for r in rows])
    first = {s: generate_task(s, "hard").invoices[0] for s in seeds}
    steps = env.step(
        ids,
        [""] * len(ids),
        [{"tool_calls": [_call("get_invoice", {"invoice_id": first[s].invoice_id}, 0)]} for s in seeds],
    )
    for s, step in zip(seeds, steps, strict=True):
        got = json.loads([m.content for m in step.trajectory.messages if m.role == "tool"][-1])
        assert got["counterparty_gstin"] == first[s].counterparty_gstin
        assert got["taxable_value"] == first[s].taxable_value


def test_missing_seed_marks_episode_invalid():
    env = GstFilingEnvironment()
    ids, _ = env.reset(["file the return"], [{}])
    step = _act(env, ids[0], "get_credit_ledger", {})
    assert "error" in [m.content for m in step.trajectory.messages if m.role == "tool"][-1]


def test_environment_pickles_for_ray():
    env = GstFilingEnvironment()
    _start(env)
    pickle.loads(pickle.dumps(env))


def test_browsing_without_filing_earns_nothing():
    env = GstFilingEnvironment(max_turns=3)
    eid = _start(env)
    for i in range(3):
        step = _act(env, eid, "list_invoices", {"kind": "sale"}, i)
    assert step.done
    assert step.trajectory.total_reward == 0.0


def test_missing_seed_grades_invalid_not_zero():

    env = GstFilingEnvironment(max_turns=1)
    ids, _ = env.reset(["file the return"], [{}])
    step = _act(env, ids[0], "get_credit_ledger", {})
    assert step.done
    assert step.trajectory.info[EPISODE_INVALID_KEY] is True


def test_submit_as_json_text_is_graded():
    env = GstFilingEnvironment()
    eid = _start(env)
    step = _act(env, eid, "submit_return", {"gstr3b": json.dumps(solve(generate_task(7, "medium")))})
    assert step.done
    assert _objective(step) == 1.0


def test_session_dropped_after_grading():
    env = GstFilingEnvironment()
    eid = _start(env)
    step = _act(env, eid, "submit_return", {"gstr3b": {}})
    assert step.done

    assert not any(isinstance(v, FilingSession) for v in step.trajectory.info.values())


def test_builds_from_registry():

    register()
    register()  # idempotent: the wrapper and a Ray worker may both import it
    # EnvironmentConfig imports triton (GPU only); this is what its to_env_config() forwards for these settings.
    env = build_environment(ENVIRONMENT_TYPE.upper(), {"max_turns": 20, "system_prompt": None})
    assert isinstance(env, GstFilingEnvironment)
    assert env.max_turns == 20
    assert env.system_prompt


def test_rollout_metrics_report_pass_verdict():
    env = GstFilingEnvironment()
    eid = _start(env)
    step = _act(env, eid, "submit_return", {"gstr3b": solve(generate_task(7, "medium"))})
    metrics = env.rollout_metrics(step.trajectory)
    assert solve_verdict(metrics) is True
    assert metrics["outcome/gst_reward"] == 1.0
    eid = _start(env, seed=8)
    step = _act(env, eid, "submit_return", {"gstr3b": {}})
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 0.0
