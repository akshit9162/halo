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
    GSTR1_EVAL_SEEDS,
    GSTR1_SFT_SEEDS,
    GSTR1_TRAIN_SEEDS,
    IMPORT_EVAL_SEEDS,
    IMPORT_SFT_SEEDS,
    IMPORT_TRAIN_SEEDS,
    LAW_EVAL_SEEDS,
    LAW_SFT_SEEDS,
    LAW_TRAIN_SEEDS,
    PREFILE_EVAL_SEEDS,
    PREFILE_SFT_SEEDS,
    PREFILE_TRAIN_SEEDS,
    RECON_EVAL_SEEDS,
    RECON_SFT_SEEDS,
    RECON_TRAIN_SEEDS,
    SFT_SEEDS,
    TRAIN_SEEDS,
    cycle_prompt_rows,
    cycle_sft_row,
    difficulty_for,
    gstr1_prompt_rows,
    gstr1_sft_row,
    held_out_law_seeds,
    import_prompt_rows,
    import_sft_row,
    law_prompt_rows,
    law_sft_row,
    prefile_prompt_rows,
    prefile_sft_row,
    prompt_rows,
    recon_prompt_rows,
    recon_sft_row,
    rows_digest,
    sft_row,
    task_fingerprint,
)
from halo_gst.env import GstFilingEnvironment
from halo_gst.gstr1_env import GstGstr1Environment, generate_gstr1_task, golden_gstr1
from halo_gst.import_env import GstImportEnvironment, generate_import_task
from halo_gst.law_env import GstLawEnvironment, generate_law_task
from halo_gst.prefile_env import GstPrefileEnvironment, generate_prefile_task
from halo_gst.recon_env import GstReconEnvironment, generate_recon_task, golden_reconciliation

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


@pytest.mark.parametrize("seed", list(PREFILE_SFT_SEEDS)[:10])
def test_prefile_sft_rows_replay_to_full_marks(seed):
    row = prefile_sft_row(seed)
    messages = row["messages"]
    env = GstPrefileEnvironment(max_turns=16)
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
    assert sorted(t["function"]["name"] for t in json.loads(row["tools"])) == sorted(env.registry.names())


def test_prefile_sft_row_explains_each_wrong_cell():
    row = prefile_sft_row(list(PREFILE_SFT_SEEDS)[0])
    review = [m for m in row["messages"] if m["tool_calls"]][-1]
    assert review["tool_calls"][0]["function"]["name"] == "submit_review"
    corrections = json.loads(review["tool_calls"][0]["function"]["arguments"])["corrections"]
    assert corrections
    for cell in corrections:
        assert f"{cell['table']} {cell['field']}" in review["content"]


def test_prefile_splits_disjoint_from_each_other_and_from_cycle_books():
    train, ev = set(PREFILE_TRAIN_SEEDS), set(PREFILE_EVAL_SEEDS)
    assert set(PREFILE_SFT_SEEDS) <= train and not train & ev
    # a prefile task is built on the cycle task of the same seed: no prefile seed may share books with a cycle split
    cycle = set(CYCLE_TRAIN_SEEDS) | set(CYCLE_EVAL_SEEDS)
    assert not (train | ev) & cycle
    assert not set(range(9000, 10000)) & (train | ev)
    assert set(prefile_prompt_rows(range(2))[0]) == {"prompt", "seed"}


# The prefile eval set's prompts and its hidden tasks (each draft and its wrong cells); neither may move.
PREFILE_EVAL_DIGEST = "589622ef2fe70343109a3ae4dcd8ce4f4a4235e455b9568ac2a808d1b8131386"
PREFILE_EVAL_TASK_DIGEST = "a04910a0bac528406d7f7a8ed281249333bdb628b562763829779dbab67c3089"


def test_prefile_eval_split_fixed():
    assert rows_digest(prefile_prompt_rows(PREFILE_EVAL_SEEDS)) == PREFILE_EVAL_DIGEST
    tasks = []
    for seed in PREFILE_EVAL_SEEDS:
        t = generate_prefile_task(seed)
        tasks.append({"seed": seed, "draft": t.draft, "wrong": sorted(map(list, t.wrong_cells))})
    assert rows_digest(tasks) == PREFILE_EVAL_TASK_DIGEST


@pytest.mark.parametrize("seed", list(IMPORT_SFT_SEEDS)[:8])
def test_import_sft_rows_replay_to_full_marks(seed):
    row = import_sft_row(seed)
    messages = row["messages"]
    env = GstImportEnvironment(max_turns=12)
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
    assert sorted(t["function"]["name"] for t in json.loads(row["tools"])) == sorted(env.registry.names())


def test_import_splits_share_no_books_with_other_tiers():
    train, ev = set(IMPORT_TRAIN_SEEDS), set(IMPORT_EVAL_SEEDS)
    assert set(IMPORT_SFT_SEEDS) <= train and not train & ev
    others = set(CYCLE_TRAIN_SEEDS) | set(CYCLE_EVAL_SEEDS) | set(PREFILE_TRAIN_SEEDS) | set(PREFILE_EVAL_SEEDS)
    assert not (train | ev) & others


IMPORT_EVAL_DIGEST = "fd3e0dc7d7a636b2464408506d6eeb51928fa28213b274533444ad55e4f517ee"
IMPORT_EVAL_FILES_DIGEST = "42d2ec8de61050cd5baa7f89a5d69b7c470f39995269ebef27013c2758571587"


def test_import_eval_split_fixed():
    assert rows_digest(import_prompt_rows(IMPORT_EVAL_SEEDS)) == IMPORT_EVAL_DIGEST
    files = [{"seed": s, "files": generate_import_task(s).files} for s in IMPORT_EVAL_SEEDS]
    assert rows_digest(files) == IMPORT_EVAL_FILES_DIGEST


@pytest.mark.parametrize("seed", list(GSTR1_SFT_SEEDS)[:8])
def test_gstr1_sft_rows_replay_to_full_marks(seed):
    row = gstr1_sft_row(seed)
    messages = row["messages"]
    env = GstGstr1Environment(max_turns=8)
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
    assert sorted(t["function"]["name"] for t in json.loads(row["tools"])) == sorted(env.registry.names())
    assert "Working:" in messages[-3]["content"]


def test_gstr1_splits_share_no_seeds_with_other_tiers():
    train, ev = set(GSTR1_TRAIN_SEEDS), set(GSTR1_EVAL_SEEDS)
    assert set(GSTR1_SFT_SEEDS) <= train and not train & ev
    others = (
        set(CYCLE_TRAIN_SEEDS)
        | set(CYCLE_EVAL_SEEDS)
        | set(PREFILE_TRAIN_SEEDS)
        | set(PREFILE_EVAL_SEEDS)
        | set(IMPORT_TRAIN_SEEDS)
        | set(IMPORT_EVAL_SEEDS)
    )
    assert not (train | ev) & others


GSTR1_EVAL_DIGEST = "9f604ef5b231d48a8ac08b16cc820659f1f70149ec7bc8179ed61828894cce03"
GSTR1_EVAL_TASK_DIGEST = "c1815450770f717e13214065174eb518c2b7e2f3b0d3f103d9ff663b75ddbf20"


def test_gstr1_eval_split_fixed():
    assert rows_digest(gstr1_prompt_rows(GSTR1_EVAL_SEEDS)) == GSTR1_EVAL_DIGEST
    tasks = [{"seed": s, "gstr1": golden_gstr1(generate_gstr1_task(s))} for s in GSTR1_EVAL_SEEDS]
    assert rows_digest(tasks) == GSTR1_EVAL_TASK_DIGEST


@pytest.mark.parametrize("seed", list(RECON_SFT_SEEDS)[:8])
def test_recon_sft_rows_replay_to_full_marks(seed):
    row = recon_sft_row(seed)
    messages = row["messages"]
    env = GstReconEnvironment(max_turns=8)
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
    assert sorted(t["function"]["name"] for t in json.loads(row["tools"])) == sorted(env.registry.names())
    assert "Working:" in messages[-3]["content"]


def test_recon_splits_share_no_books_with_other_tiers():
    train, ev = set(RECON_TRAIN_SEEDS), set(RECON_EVAL_SEEDS)
    assert set(RECON_SFT_SEEDS) <= train and not train & ev
    others = (
        set(CYCLE_TRAIN_SEEDS)
        | set(CYCLE_EVAL_SEEDS)
        | set(PREFILE_TRAIN_SEEDS)
        | set(PREFILE_EVAL_SEEDS)
        | set(IMPORT_TRAIN_SEEDS)
        | set(IMPORT_EVAL_SEEDS)
    )
    assert not (train | ev) & others


RECON_EVAL_DIGEST = "8e19b2382d02a2d6b776e2c9229b0e7f04dce0247449c691db1c043803e9ecf8"
RECON_EVAL_TASK_DIGEST = "50b10281eeb5a3bf7d384b8dc62cdff15da9d097ddaa36607b96dc267a097c45"


def test_recon_eval_split_fixed():
    assert rows_digest(recon_prompt_rows(RECON_EVAL_SEEDS)) == RECON_EVAL_DIGEST
    tasks = [
        {"seed": s, "files": generate_recon_task(s).files, "truth": golden_reconciliation(generate_recon_task(s))}
        for s in RECON_EVAL_SEEDS
    ]
    assert rows_digest(tasks) == RECON_EVAL_TASK_DIGEST


@pytest.mark.parametrize("seed", list(LAW_SFT_SEEDS)[:8])
def test_law_sft_rows_replay_to_full_marks(seed):
    row = law_sft_row(seed)
    messages = row["messages"]
    env = GstLawEnvironment(max_turns=8)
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
    assert sorted(t["function"]["name"] for t in json.loads(row["tools"])) == sorted(env.registry.names())


def test_law_splits_are_disjoint():
    train, ev = set(LAW_TRAIN_SEEDS), set(LAW_EVAL_SEEDS)
    assert set(LAW_SFT_SEEDS) <= train and not train & ev


def _law_prompts(seeds):
    return [row["prompt"] for row in law_prompt_rows(seeds)]


def test_no_law_eval_question_appears_in_training():
    # law questions come from a few templates, so disjoint seeds still repeat questions word for word
    eval_prompts = _law_prompts(LAW_EVAL_SEEDS)
    assert len(eval_prompts) == len(set(eval_prompts)) == 200
    assert not set(eval_prompts) & set(_law_prompts(LAW_TRAIN_SEEDS))


def test_law_eval_seeds_file_is_its_derivation():
    assert held_out_law_seeds() == LAW_EVAL_SEEDS


LAW_EVAL_DIGEST = "4504ab6653385f2d4a31745df7c57c816c38f50918b788b7aaa339ec52826e09"
LAW_EVAL_TASK_DIGEST = "cf6427b4ce3fc1fed45c24df9500d740c085aeb5a2ca0cb4e754c136f5682ff5"


def test_law_eval_split_fixed():
    assert rows_digest(law_prompt_rows(LAW_EVAL_SEEDS)) == LAW_EVAL_DIGEST
    tasks = [
        {"seed": s, "answer": generate_law_task(s).answer, "citations": generate_law_task(s).citations}
        for s in LAW_EVAL_SEEDS
    ]
    assert rows_digest(tasks) == LAW_EVAL_TASK_DIGEST
