"""E7 GST law questions with citations: a client scenario with fixed options; the agent searches the corpus of current
provisions (CBIC's consolidated text), answers and cites the provision. Every template's answer is pinned to a phrase
in the cited provision, so a change in the law text fails a test instead of silently mis-grading."""

import json
import re
from collections import Counter

import pytest
from halo_gst.law_env import (
    CORPUS,
    LAW_ENVIRONMENT_TYPE,
    TEMPLATES,
    GstLawEnvironment,
    LawSession,
    citation_key,
    generate_law_task,
    law_row,
)
from halo_gst.registry import register

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _submit(task, answer, citations):
    s = LawSession(task)
    s.call("submit_answer", {"answer": answer, "citations": citations})
    return s.result


def test_corpus_is_the_current_text():
    assert len(CORPUS) >= 25
    assert "Finance Act (No. 7) Act, 2025" in CORPUS[citation_key("CGST Act s.17")]["text"]


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("CGST Act s.17(5)(a)", ("CGST Act", "17")),
        ("Section 16(2)(b) of the CGST Act, 2017", ("CGST Act", "16")),
        ("rule 88A of the CGST Rules", ("CGST Rules", "88A")),
        ("CGST Rules r.37", ("CGST Rules", "37")),
        ("IGST Act s.10(1)(a)", ("IGST Act", "10")),
        ("section 7 of the Integrated Goods and Services Tax Act", ("IGST Act", "7")),
    ],
)
def test_citations_normalise(text, key):
    assert citation_key(text) == key


def test_every_template_is_grounded_in_the_text_it_cites():
    for seed in range(400):
        task = generate_law_task(seed)
        assert task.answer in task.options
        for cite in task.citations:
            assert citation_key(cite) in CORPUS, cite
        text = " ".join(CORPUS[citation_key(c)]["text"] for c in task.citations)
        assert re.search(task.grounding, re.sub(r"\s+", " ", text)), (task.template, task.grounding)


def test_templates_and_answers_are_varied():
    seen, answers = Counter(), Counter()
    for seed in range(400):
        task = generate_law_task(seed)
        seen[task.template] += 1
        answers[(task.template, task.answer)] += 1
    assert set(seen) == set(TEMPLATES) and min(seen.values()) >= 15
    for name in TEMPLATES:  # no template always has the same answer, so guessing its usual answer is not enough
        assert len([a for (t, a) in answers if t == name]) >= 2, name


def test_right_answer_and_citation_passes():
    task = generate_law_task(3)
    result = _submit(task, task.answer, [task.citations[0]])
    assert result["passed"] and result["reward"] == 1.0


def test_right_answer_without_the_citation_gets_partial_credit():
    task = generate_law_task(4)
    wrong_cite = next(
        k for k in ("CGST Act s.31", "IGST Act s.12") if citation_key(k) not in map(citation_key, task.citations)
    )
    result = _submit(task, task.answer, [wrong_cite])
    assert not result["passed"] and result["reward"] == pytest.approx(0.7)


def test_wrong_answer_with_the_citation_gets_citation_credit_only():
    task = generate_law_task(5)
    wrong = next(o for o in task.options if o != task.answer)
    result = _submit(task, wrong, task.citations[:1])
    assert not result["passed"] and result["reward"] == pytest.approx(0.3)


def test_answer_matching_ignores_case_and_spacing():
    task = generate_law_task(6)
    assert _submit(task, f"  {task.answer.upper()} ", task.citations[:1])["passed"]


def test_citing_everything_is_refused():
    task = generate_law_task(7)
    s = LawSession(task)
    out = s.call("submit_answer", {"answer": task.answer, "citations": [f"CGST Act s.{n}" for n in (7, 9, 16, 17)]})
    assert "error" in out and not s.done


def test_option_outside_the_list_is_an_error():
    task = generate_law_task(8)
    s = LawSession(task)
    assert "error" in s.call("submit_answer", {"answer": "maybe", "citations": []}) and not s.done


def test_search_finds_the_cited_provision():
    hits = 0
    for seed in range(60):
        task = generate_law_task(seed)
        s = LawSession(task)
        results = s.call("search_gst_law", {"query": task.search_query})["results"]
        assert len(results) <= 5 and all(set(r) == {"provision", "text"} for r in results)
        gold = set(map(citation_key, task.citations))
        hits += any(citation_key(r["provision"]) in gold for r in results)
    assert hits >= 54  # the worked examples' queries reach the provision they cite


def test_read_provision_and_errors():
    s = LawSession(generate_law_task(9))
    assert (
        "input tax credit shall not be available"
        in s.call("read_provision", {"provision": "section 17 CGST Act"})["text"]
    )
    assert "error" in s.call("read_provision", {"provision": "CGST Act s.999"})
    assert "error" in s.call("search_gst_law", {"query": "  "})


def test_notes_state_the_rule_and_cite_it():
    for seed in range(40):
        task = generate_law_task(seed)
        assert any(c in task.explanation for c in task.citations), task.template


def _call(name, args, i):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_environment_golden_episode():
    register()
    assert isinstance(build_environment(LAW_ENVIRONMENT_TYPE, {"max_turns": 8}), GstLawEnvironment)
    task = generate_law_task(10)
    env = GstLawEnvironment()
    ids, _ = env.reset([law_row(10)["prompt"]], [{"seed": 10}])
    calls = [
        ("search_gst_law", {"query": task.search_query}),
        ("submit_answer", {"answer": task.answer, "citations": task.citations[:1]}),
    ]
    step = None
    for i, (name, args) in enumerate(calls):
        (step,) = env.step(ids, [""], [{"tool_calls": [_call(name, args, i)]}])
    assert step.done
    assert step.trajectory.info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 1.0
    assert env.rollout_metrics(step.trajectory)[SOLVE_RATE_KEY] == 1.0
