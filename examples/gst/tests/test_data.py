"""The train, SFT and eval splits: disjoint, replayable to full marks, and frozen."""

import json
from collections import Counter

import pytest
from halo_gst.cycle_env import GstCycleEnvironment
from halo_gst.datasets import (
    CYCLE_EVAL_SEEDS,
    CYCLE_SFT_SEEDS,
    CYCLE_TRAIN_SEEDS,
    EVAL_SEEDS,
    SFT_SEEDS,
    TRAIN_SEEDS,
    cycle_prompt_rows,
    cycle_sft_row,
    difficulty_for,
    prompt_rows,
    rows_digest,
    sft_row,
    task_fingerprint,
)
from halo_gst.env import GstFilingEnvironment

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.rewards.terms import OBJECTIVE_REWARD_KEY

# Written after the first build; a change to the generator or the split moves it, and the eval set must never move.
EVAL_DIGEST = "7cdb1a2047daa15c9b85241a010f31134ad398ecd56232b0fdb154f080266189"


def test_no_eval_seed_in_train_data():
    train, sft, ev = set(TRAIN_SEEDS), set(SFT_SEEDS), set(EVAL_SEEDS)
    assert sft <= train
    assert not ev & train
    assert not set(range(9000, 10000)) & train  # gst-env's published held-out seeds


def test_no_eval_task_content_in_train():
    eval_prints = {task_fingerprint(r["seed"], r["difficulty"]) for r in prompt_rows(EVAL_SEEDS)}
    train_prints = {task_fingerprint(s, difficulty_for(s)) for s in TRAIN_SEEDS}
    assert len(eval_prints) == len(EVAL_SEEDS)
    assert not eval_prints & train_prints


def test_difficulty_mix_is_20_40_40():
    counts = Counter(difficulty_for(s) for s in TRAIN_SEEDS)
    total = sum(counts.values())
    assert abs(counts["easy"] / total - 0.2) < 0.01
    assert abs(counts["medium"] / total - 0.4) < 0.01
    assert abs(counts["hard"] / total - 0.4) < 0.01


def test_prompt_rows_carry_no_answer():
    (row,) = prompt_rows([123])
    assert set(row) == {"prompt", "seed", "difficulty"}


@pytest.mark.parametrize("seed", list(SFT_SEEDS)[:50])
def test_sft_rows_replay_to_full_marks(seed):
    row = sft_row(seed)
    messages = row["messages"]
    assert [m["role"] for m in messages[:2]] == ["system", "user"]
    env = GstFilingEnvironment(max_turns=64)
    ids, _ = env.reset([messages[1]["content"]], [{"seed": row["seed"], "difficulty": row["difficulty"]}])
    step = None
    replies = iter(m for m in messages if m["role"] == "tool")
    for m in messages[2:]:
        if m["role"] != "assistant" or not m["tool_calls"]:
            continue
        (step,) = env.step(ids, [m["content"]], [{"tool_calls": m["tool_calls"]}])
        got = [x.content for x in step.trajectory.messages if x.role == "tool"][-len(m["tool_calls"]) :]
        assert got == [next(replies)["content"] for _ in m["tool_calls"]]
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0


def test_sft_row_tools_match_environment():
    row = sft_row(0)
    assert json.loads(row["tools"]) == GstFilingEnvironment().get_tools_schema()


def test_sft_rows_have_uniform_keys_for_arrow():
    keys = {tuple(sorted(m)) for m in sft_row(5)["messages"]}
    assert len(keys) == 1


def test_eval_split_fixed():
    assert rows_digest(prompt_rows(EVAL_SEEDS)) == EVAL_DIGEST


@pytest.mark.parametrize("seed", list(CYCLE_SFT_SEEDS)[:10])
def test_cycle_sft_rows_replay_to_full_marks(seed):
    row = cycle_sft_row(seed)
    messages = row["messages"]
    env = GstCycleEnvironment(client_summary=row["client_summary"], max_turns=64)
    ids, _ = env.reset([messages[1]["content"]], [{"seed": row["seed"]}])
    replies = iter(m for m in messages if m["role"] == "tool")
    step = None
    for m in messages[2:]:
        if m["role"] != "assistant" or not m["tool_calls"]:
            continue
        (step,) = env.step(ids, [m["content"]], [{"tool_calls": m["tool_calls"]}])
        got = [x.content for x in step.trajectory.messages if x.role == "tool"][-len(m["tool_calls"]) :]
        assert got == [next(replies)["content"] for _ in m["tool_calls"]]
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0


def test_cycle_splits_disjoint_and_skip_gst_env_held_out():
    train, ev = set(CYCLE_TRAIN_SEEDS), set(CYCLE_EVAL_SEEDS)
    assert set(CYCLE_SFT_SEEDS) <= train
    assert not train & ev
    assert not set(range(9000, 10000)) & (train | ev)


def test_cycle_rows_alternate_client_summary():
    rows = cycle_prompt_rows(range(4))
    assert [r["client_summary"] for r in rows] == [True, False, True, False]
    assert set(rows[0]) == {"prompt", "seed", "client_summary"}
