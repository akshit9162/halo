"""E7 GST law questions with citations as a Halo environment (``environment_type: gst_law_qa``).

A client scenario with fixed options. The agent searches a snapshot of the current provisions (CBIC's consolidated
text of the CGST Act, IGST Act and CGST Rules, ``corpus/gst_law.jsonl``), answers and cites the provision. Each
template pins its answer to a phrase in the provision it cites. Reward: 0.7 for the answer, 0.3 for the citation.
"""

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gst_env.rules import HOME_STATE, STATES

from halo.environments.tools.definitions import NativeToolRegistry
from halo_gst.env import GstEnvironment, registry_from_specs

LAW_ENVIRONMENT_TYPE = "gst_law_qa"
CORPUS_PATH = Path(__file__).resolve().parents[1] / "corpus" / "gst_law.jsonl"
ANSWER_WEIGHT, CITATION_WEIGHT = 0.7, 0.3
MAX_CITATIONS = 3
SEARCH_RESULTS = 5
_SALT = 0x3E7


def citation_key(text: str) -> tuple[str, str] | None:
    """("CGST Act" | "IGST Act" | "CGST Rules", number) for any common way of writing a citation; None without one."""
    t = re.sub(r"\b(?:19|20)\d\d\b", " ", str(text))
    low = t.lower()
    if re.search(r"\brules?\b|\br\.\s*\d", low):
        act = "CGST Rules"
    elif "igst" in low or "integrated" in low:
        act = "IGST Act"
    else:
        act = "CGST Act"
    m = re.search(r"(\d+)([A-Za-z])?(?![A-Za-z])", t)
    return (act, m.group(1) + (m.group(2) or "").upper()) if m else None


def _load_corpus() -> dict[tuple[str, str], dict[str, str]]:
    rows = [json.loads(line) for line in CORPUS_PATH.read_text().splitlines() if line.strip()]
    return {citation_key(r["id"]): r for r in rows}


CORPUS = _load_corpus()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunks() -> list[tuple[str, str]]:
    """(provision id, passage) pieces of about 800 characters, cut at paragraph breaks."""
    out = []
    for row in CORPUS.values():
        buf = ""
        for para in row["text"].split("\n\n"):
            if buf and len(buf) + len(para) > 800:
                out.append((row["id"], buf))
                buf = ""
            buf = f"{buf}\n\n{para}" if buf else para
        if buf:
            out.append((row["id"], buf))
    return out


class _Bm25:
    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tfs = [Counter(_tokens(f"{pid} {text}")) for pid, text in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / len(self.lens)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        q = set(_tokens(query))
        scores = []
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
            if s > 0:
                scores.append((s, i))
        return [self.docs[i] for _, i in sorted(scores, key=lambda x: (-x[0], x[1]))[:k]]


_INDEX = _Bm25(_chunks())

INSTRUCTIONS = """You work for a CA firm. A client asks:

{question}

Answer with exactly one of these options: {options}.
Search the law with search_gst_law, read a provision in full with read_provision, then call submit_answer with your
option and up to three citations of the provisions that decide it, written like "CGST Act s.17", "IGST Act s.10" or
"CGST Rules r.88A"."""

TOOLS = [
    {
        "name": "search_gst_law",
        "description": "Search the current text of the CGST Act, IGST Act and CGST Rules. Returns matching passages.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "read_provision",
        "description": 'The full current text of one provision, e.g. "CGST Act s.16" or "CGST Rules r.88A".',
        "input_schema": {"type": "object", "properties": {"provision": {"type": "string"}}, "required": ["provision"]},
    },
    {
        "name": "submit_answer",
        "description": "Submit one option and the provisions that decide it (at most three). Ends the task.",
        "input_schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
            "required": ["answer", "citations"],
        },
    },
]


@dataclass
class LawTask:
    task_id: str
    template: str
    question: str
    options: list[str]
    answer: str
    citations: list[str]  # any one of them earns the citation credit
    grounding: str  # a regex the cited text must contain for the answer to hold
    search_query: str  # what the worked example searches
    explanation: str


_BUSINESSES = (
    "a textile trader",
    "a software company",
    "a pharmaceutical distributor",
    "an auto-parts manufacturer",
    "a chartered accountancy firm",
    "a furniture maker",
)
_MONTHS = ("April", "May", "June", "July", "August", "September", "October", "November", "December")
_YES_NO = ["yes", "no"]


def _motor_vehicle(rng: random.Random) -> dict:
    seats = rng.choice((5, 7, 8, 13, 15, 20, 26))
    use, exempt = rng.choice(
        (
            ("the director's daily travel", False),
            ("taking staff to client sites", False),
            ("a taxi service carrying passengers", True),
            ("resale, as the client is a car dealer", True),
            ("training learners at the client's driving school", True),
        )
    )
    ok = seats > 13 or exempt
    why = "more than thirteen seats" if seats > 13 else ("an excepted use" if exempt else "no excepted use")
    return {
        "question": f"The client buys a motor vehicle with an approved seating capacity of {seats} (including the "
        f"driver), used for {use}. Can the client take input tax credit of the GST paid on it?",
        "options": _YES_NO,
        "answer": "yes" if ok else "no",
        "citations": ["CGST Act s.17"],
        "grounding": r"motor vehicles for transportation of persons having approved seating capacity of not more "
        r"than thirteen persons",
        "search_query": "input tax credit not available motor vehicles seating capacity thirteen persons",
        "explanation": f"CGST Act s.17 (sub-section (5)(a)) bars credit on motor vehicles carrying persons with "
        f"seating of not more than thirteen, except for further supply, passenger transport or driving training. "
        f"Here: {seats} seats, used for {use}: {why}, so credit is {'available' if ok else 'blocked'}.",
    }


_BLOCKED = (
    (
        "food and beverages for the staff Diwali party",
        False,
        r"food and beverages, outdoor catering",
        "food beverages outdoor catering",
    ),
    (
        "outdoor catering for the company's annual day",
        False,
        r"food and beverages, outdoor catering",
        "food beverages outdoor catering",
    ),
    (
        "a health and fitness centre membership for the managing director",
        False,
        r"membership of a club, health and fitness centre",
        "membership club health fitness centre",
    ),
    (
        "club membership for senior staff",
        False,
        r"membership of a club, health and fitness centre",
        "membership club health fitness centre",
    ),
    (
        "leave travel concession tickets for employees going on vacation",
        False,
        r"travel benefits extended to employees on vacation",
        "travel benefits employees vacation leave concession",
    ),
    (
        "gift hampers given free to customers at Diwali",
        False,
        r"disposed of by way of gift or free samples",
        "goods disposed gift free samples",
    ),
    (
        "goods given away as free samples",
        False,
        r"disposed of by way of gift or free samples",
        "goods disposed gift free samples",
    ),
    (
        "stock destroyed in a warehouse fire",
        False,
        r"goods lost, stolen, destroyed, written off",
        "goods lost stolen destroyed written off",
    ),
    ("groceries for the proprietor's home", False, r"used for personal consumption", "personal consumption"),
    (
        "cement and steel for constructing its own office building",
        False,
        r"construction of an immovable property \(other than \d*\[?plant and machinery\]?\) on his own account",
        "construction immovable property own account",
    ),
    (
        "outdoor catering bought by a caterer to serve its own catering contract",
        True,
        r"outward taxable supply of the same category",
        "outdoor catering outward taxable supply same category",
    ),
    (
        "plant and machinery installed in its factory",
        True,
        r"other than \d*\[?plant and machinery",
        "construction immovable property other than plant and machinery",
    ),
)


def _blocked_credit(rng: random.Random) -> dict:
    allowed = [b for b in _BLOCKED if b[1]]
    item, ok, grounding, words = rng.choice(allowed if rng.random() < 0.3 else [b for b in _BLOCKED if not b[1]])
    biz = rng.choice(_BUSINESSES)
    return {
        "question": f"The client, {biz}, paid GST on {item}. Can it take input tax credit of that GST?",
        "options": _YES_NO,
        "answer": "yes" if ok else "no",
        "citations": ["CGST Act s.17"],
        "grounding": grounding,
        "search_query": f"input tax credit not available {words}",
        "explanation": f"CGST Act s.17 (sub-section (5)) lists the credits that are blocked; {item} "
        f"{'falls within an exception to it, so credit is available' if ok else 'is blocked by it'}.",
    }


def _receipt_and_gstr2b(rng: random.Random) -> dict:
    case = rng.choice(("ok", "ok", "not_received", "not_reported"))
    facts = {
        "ok": "the goods were delivered this month and the supplier's invoice appears in the client's GSTR-2B",
        "not_received": "the supplier's invoice appears in the client's GSTR-2B, but the goods are still in transit",
        "not_reported": "the goods were delivered this month, but the supplier has not reported the invoice in its "
        "GSTR-1, so it is not in the client's GSTR-2B",
    }[case]
    grounding, words = {
        "ok": (r"entitled to take credit of input tax", "entitled to take credit input tax conditions"),
        "not_received": (r"he has received the goods or services or both", "credit input tax received the goods"),
        "not_reported": (
            r"furnished by the supplier in the statement of outward supplies",
            "invoice furnished by supplier statement of outward supplies communicated recipient",
        ),
    }[case]
    ok = case == "ok"
    return {
        "question": f"The client holds a valid tax invoice for raw material; {facts}. Can it take the input tax credit "
        f"in this month's GSTR-3B?",
        "options": _YES_NO,
        "answer": "yes" if ok else "no",
        "citations": ["CGST Act s.16"],
        "grounding": grounding,
        "search_query": words,
        "explanation": f"CGST Act s.16 (sub-section (2)) allows the credit only with the invoice, the supplier's "
        f"details furnished and communicated, and the goods received. Here {facts}: "
        f"{'all conditions hold' if ok else 'a condition fails, so not this month'}.",
    }


_PAY_OPTIONS = [
    "no action is needed yet",
    "pay an amount equal to the credit availed, with interest",
    "pay an amount equal to the credit availed, without interest",
]


def _unpaid_supplier(rng: random.Random) -> dict:
    days = rng.choice((60, 120, 175, 185, 200, 270))
    late = days > 180
    return {
        "question": f"The client took input tax credit on a supplier's invoice but has not paid the supplier; "
        f"{days} days have passed since the invoice was issued. What must the client do about that credit?",
        "options": _PAY_OPTIONS,
        "answer": _PAY_OPTIONS[1] if late else _PAY_OPTIONS[0],
        "citations": ["CGST Act s.16", "CGST Rules r.37"],
        "grounding": r"one hundred and eighty days from the date of issue of invoice",
        "search_query": "recipient fails to pay supplier one hundred and eighty days input tax credit interest",
        "explanation": f"CGST Act s.16 (second proviso to sub-section (2)) and CGST Rules r.37: unpaid after 180 days, "
        f"the credit availed is paid back with interest. {days} days have passed: "
        f"{'pay it with interest' if late else 'nothing is due yet'}.",
    }


def _claim_dates(rng: random.Random) -> tuple[str, str, str, bool]:
    """(financial year, event date in it, filing date, filed in time) against the 30 November limit."""
    start = rng.choice((2023, 2024))
    fy = f"{start}-{str(start + 1)[2:]}"
    event = f"{rng.randint(1, 28)} {rng.choice(_MONTHS)} {start}"
    day, month, year, ok = rng.choice(
        (
            (15, "October", start + 1, True),
            (20, "November", start + 1, True),
            (30, "November", start + 1, True),
            (5, "December", start + 1, False),
            (20, "January", start + 2, False),
        )
    )
    return fy, event, f"{day} {month} {year}", ok


def _credit_time_limit(rng: random.Random) -> dict:
    fy, event, filed, ok = _claim_dates(rng)
    return {
        "question": f"An invoice dated {event} (financial year {fy}) was missed, and the client first claims its "
        f"input tax credit in a GSTR-3B filed on {filed}. The annual return for {fy} is filed on 31 December "
        f"{int(fy[:4]) + 1}. Is the credit allowed?",
        "options": _YES_NO,
        "answer": "yes" if ok else "no",
        "citations": ["CGST Act s.16"],
        "grounding": r"thirtieth day of November\]? following the end of financial year",
        "search_query": "input tax credit invoice thirtieth day of November following end of financial year",
        "explanation": f"CGST Act s.16 (sub-section (4)): credit for {fy} must be taken by 30 November after the year "
        f"ends or the annual return, whichever is earlier. Filed on {filed}: {'in time' if ok else 'too late'}.",
    }


def _credit_note_limit(rng: random.Random) -> dict:
    fy, event, filed, ok = _claim_dates(rng)
    return {
        "question": f"The client supplied goods on {event} (financial year {fy}) and later issued a credit note for a "
        f"price reduction; the buyer has reversed the matching credit. The client declares the credit note in a "
        f"return filed on {filed}; the annual return for {fy} is filed on 31 December {int(fy[:4]) + 1}. Can the "
        f"client reduce its output tax by the credit note?",
        "options": _YES_NO,
        "answer": "yes" if ok else "no",
        "citations": ["CGST Act s.34"],
        "grounding": r"thirtieth day of November\]? following the end of the financial year in which such supply was "
        r"made",
        "search_query": "credit note declared thirtieth day of November following end of financial year supply made",
        "explanation": f"CGST Act s.34 (sub-section (2)): a credit note must be declared by 30 November after the year "
        f"of supply or the annual return, whichever is earlier. Filed on {filed}: {'in time' if ok else 'too late'}.",
    }


def _utilisation(rng: random.Random) -> dict:
    x, y, z = (rng.randint(20, 90) * 1_000 for _ in range(3))
    variants = (
        (
            "Can the client use its CGST credit to pay its SGST liability?",
            _YES_NO,
            "no",
            r"central tax shall first be utilised towards payment of central tax and the amount remaining, if any, may "
            r"be utilised towards the payment of integrated tax",
            "central tax credit utilised payment",
        ),
        (
            "Can the client use its SGST credit to pay its CGST liability?",
            _YES_NO,
            "no",
            r"State tax shall first be utilised towards payment of State tax and the amount remaining, if any, may be "
            r"utilised towards payment of integrated tax",
            "State tax credit utilised payment",
        ),
        (
            f"The client has IGST credit of Rs {x + z:,} and CGST credit of Rs {y:,}, and owes IGST of Rs {z:,}. Which "
            f"credit must pay the IGST first?",
            ["IGST credit", "CGST credit", "either, in any order"],
            "IGST credit",
            r"integrated tax shall first be utilised towards payment of integrated tax",
            "integrated tax credit first utilised order of utilisation",
        ),
        (
            f"After paying all its IGST, the client still has IGST credit of Rs {x:,}, and owes CGST and SGST. Can it use "
            f"that IGST credit for them?",
            _YES_NO,
            "yes",
            r"may be utilised towards the payment of central tax and State tax",
            "integrated tax credit remaining utilised central tax State tax",
        ),
        (
            f"The client owes IGST of Rs {x + y:,} but has IGST credit of only Rs {y:,}; it has both CGST and SGST credit. "
            f"Which credit must pay the rest of the IGST first?",
            ["CGST credit", "SGST credit", "either, in any order"],
            "CGST credit",
            r"State tax shall be utilised towards payment of integrated tax only where the balance of the "
            r"input tax credit on account of central tax is not available",
            "State tax credit integrated tax only where central tax balance not available",
        ),
    )
    question, options, answer, grounding, words = rng.choice(variants)
    return {
        "question": question,
        "options": options,
        "answer": answer,
        "citations": ["CGST Act s.49", "CGST Rules r.88A"],
        "grounding": grounding,
        "search_query": words,
        "explanation": f"CGST Act s.49 (sub-section (5)) and CGST Rules r.88A fix the order in which credit pays tax: "
        f"the answer is {answer}.",
    }


_INTEREST_OPTIONS = ["interest is payable", "no interest is payable"]


def _interest_on_wrong_credit(rng: random.Random) -> dict:
    used = rng.random() < 0.5
    amount = rng.randint(10, 90) * 1_000
    state = "used it to pay tax that month" if used else "it has stayed unused in the electronic credit ledger"
    return {
        "question": f"The client wrongly availed Rs {amount:,} of input tax credit and {state}. It reverses the credit "
        f"now. Is interest payable on that credit?",
        "options": _INTEREST_OPTIONS,
        "answer": _INTEREST_OPTIONS[0] if used else _INTEREST_OPTIONS[1],
        "citations": ["CGST Act s.50"],
        "grounding": r"wrongly availed and utilised, the registered person shall pay interest",
        "search_query": "interest input tax credit wrongly availed and utilised",
        "explanation": f"CGST Act s.50 (sub-section (3)) charges interest only on credit wrongly availed and utilised. "
        f"Here the client {state}: {'interest is due' if used else 'no interest'}.",
    }


_TAX_OPTIONS = ["IGST", "CGST and SGST"]


def _interstate(rng: random.Random) -> dict:
    home = STATES[HOME_STATE]
    other = STATES[rng.choice([s for s in STATES if s != HOME_STATE])]
    to = rng.choice((home, other))
    inter = to != home
    if rng.random() < 0.5:
        question = (
            f"The client, registered in {home}, sells goods and delivers them to a buyer in {to}. Which tax applies?"
        )
        citations = ["IGST Act s.7", "IGST Act s.8", "IGST Act s.10"]
        words = "place of supply goods movement terminates location delivery"
    else:
        question = (
            f"The client, registered in {home}, supplies consulting services to a business registered in "
            f"{to}. Which tax applies?"
        )
        citations = ["IGST Act s.12", "IGST Act s.7", "IGST Act s.8"]
        words = "place of supply of services made to a registered person location of such person"
    grounding = (
        r"location of the supplier and the place of supply are in- \(a\) two different States"
        if inter
        else r"location of the supplier and the place of supply (?:of goods )?are in the same State"
    )
    return {
        "question": question,
        "options": _TAX_OPTIONS,
        "answer": "IGST" if inter else "CGST and SGST",
        "citations": citations,
        "grounding": grounding,
        "search_query": words,
        "explanation": f"The place of supply is {to} (IGST Act s.10 for goods, s.12 for services); the supplier is in "
        f"{home}, so it is an {'inter' if inter else 'intra'}-State supply (IGST Act s.7 and s.8): "
        f"{'IGST' if inter else 'CGST and SGST'}.",
    }


TEMPLATES: dict[str, Callable[[random.Random], dict]] = {
    "motor_vehicle": _motor_vehicle,
    "blocked_credit": _blocked_credit,
    "receipt_and_gstr2b": _receipt_and_gstr2b,
    "unpaid_supplier": _unpaid_supplier,
    "credit_time_limit": _credit_time_limit,
    "credit_note_limit": _credit_note_limit,
    "utilisation": _utilisation,
    "interest_on_wrong_credit": _interest_on_wrong_credit,
    "interstate": _interstate,
}


def generate_law_task(seed: int) -> LawTask:
    rng = random.Random(seed ^ _SALT)
    name = rng.choice(sorted(TEMPLATES))
    return LawTask(task_id=f"law-{seed}", template=name, **TEMPLATES[name](rng))


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().casefold()


def grade_answer(task: LawTask, answer: str, citations: list[str]) -> dict:
    answer_ok = _norm(answer) == _norm(task.answer)
    gold = {citation_key(c) for c in task.citations}
    cite_ok = any(citation_key(c) in gold for c in citations)
    return {
        "reward": round(ANSWER_WEIGHT * answer_ok + CITATION_WEIGHT * cite_ok, 6),
        "passed": answer_ok and cite_ok,
        "fields": {
            "answer": {"expected": task.answer, "filed": answer, "status": "pass" if answer_ok else "fail"},
            "citation": {"expected": task.citations, "filed": citations, "status": "pass" if cite_ok else "fail"},
        },
    }


class LawSession:
    """Tools return dicts; errors come back as {"error": ...} and do not end the task."""

    def __init__(self, task: LawTask):
        self.task = task
        self.log: list[dict] = []
        self.result: dict | None = None

    @property
    def done(self) -> bool:
        return self.result is not None

    def instructions(self) -> str:
        return INSTRUCTIONS.format(question=self.task.question, options=" | ".join(self.task.options))

    def call(self, name: str, args: dict | None) -> dict:
        out = self._dispatch(name, args)
        self.log.append({"name": name, "args": args, "result": out})
        return out

    def _dispatch(self, name: str, args: dict | None) -> dict:
        if not isinstance(args, dict):
            return {"error": "arguments were not valid JSON"}
        if self.done:
            return {"error": "the answer is already submitted"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return {"error": f"bad arguments: {e}"}

    def _t_search_gst_law(self, query: str) -> dict:
        if not str(query).strip():
            raise ValueError("query is empty")
        return {"results": [{"provision": pid, "text": text} for pid, text in _INDEX.search(query, SEARCH_RESULTS)]}

    def _t_read_provision(self, provision: str) -> dict:
        row = CORPUS.get(citation_key(provision))
        if row is None:
            raise ValueError(
                f"no provision {provision!r}; the corpus holds {', '.join(r['id'] for r in CORPUS.values())}"
            )
        return {"provision": row["id"], "text": row["text"]}

    def _t_submit_answer(self, answer: Any, citations: Any) -> dict:
        if isinstance(citations, str):
            citations = json.loads(citations) if citations.strip().startswith("[") else [citations]
        if not isinstance(citations, list) or len(citations) > MAX_CITATIONS:
            raise ValueError(f"citations must be a list of at most {MAX_CITATIONS} provisions")
        if _norm(answer) not in {_norm(o) for o in self.task.options}:
            raise ValueError(f"answer must be one of {self.task.options}")
        self.result = grade_answer(self.task, str(answer), [str(c) for c in citations])
        return {"submitted": True}


def law_row(seed: int) -> dict[str, Any]:
    return {"prompt": LawSession(generate_law_task(seed)).instructions(), "seed": seed}


class GstLawEnvironment(GstEnvironment):
    DEFAULT_MAX_TURNS = 8

    def _build_registry(self) -> NativeToolRegistry:
        return registry_from_specs(TOOLS)

    def _new_session(self, context: dict[str, Any]) -> LawSession | None:
        seed = self._seed(context)
        return None if seed is None else LawSession(generate_law_task(seed))


def make_law_environment(config: dict[str, Any]) -> GstLawEnvironment:
    return GstLawEnvironment(**config)
