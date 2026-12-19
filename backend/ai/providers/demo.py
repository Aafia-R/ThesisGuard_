"""
Keyless demo provider: answers every ThesisGuard task offline, without an API key.

Select it with AI_DEFAULT_MODEL=demo/sample in .env. It sends nothing anywhere.

How it answers (it reads the request exactly as a model would: the task from
the output schema's title, the thesis from the DATA block):
  * sample thesis (docs/sample_thesis): pre-written analysis items and viva
    questions from backend/ai/demo_content.py, each used only when all of its
    quotes are in the excerpts this call received;
  * any other thesis: simple keyword-based items and template questions built
    from sentences of the excerpts, so the whole workflow still runs;
  * answer evaluation: a word-overlap heuristic against the expected answer
    points. It is NOT a real judgement of the answer; the feedback says so.

The output goes through the normal validation and grounding, like any model's.
"""

import json
import re

from backend.ai.demo_content import ANALYSIS, QUESTIONS
from backend.ai.types import AIRequest, AIResponse, Usage
from backend.modules.thesis_analysis.aspects import ASPECTS
from backend.modules.viva_questions.categories import ASPECT_QUESTIONS

DEMO_NOTE = "Demo mode: this feedback comes from a simple word-matching check, not a real AI model."

_DATA = re.compile(r"<<DATA-([0-9a-f]+)>>\n(.*)\n<</DATA-\1>>", re.DOTALL)
_BLOCK_HEADER = re.compile(r"^\[(source|field|work): ([^|\]]+?)(?: \| ([^\]]*))?\]$", re.MULTILINE)
_SENTENCE = re.compile(r"[^.?!]*[.?!]")
_WORD = re.compile(r"[a-z][a-z'\-]+")
_STOP = set("""a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having
he her here hers him his how i if in into is it its itself just me more most my no nor not now of off on once
only or other our out over own same she should so some such than that the their them then there these they this
those through to too under until up very was we were what when where which while who whom why will with would
you your yours yourself""".split())

_ANALYSIS_TITLES = {"".join(p.title() for p in key.split("_")) + "Analysis": key for key in ASPECTS}
_QUESTION_TITLES = {"".join(p.title() for p in key.split("_")) + "Questions": key for key in ASPECT_QUESTIONS}


def _norm(text: str) -> str:
    return " ".join(text.split())


def _prose(text: str) -> str:
    """Page text without headings, running headers and page numbers (short lines with no full stop)."""
    lines = [line.strip() for line in text.splitlines()]
    kept = [line for line in lines if line and (len(line.split()) >= 8 or line[-1] in ".?!:;,")]
    return " ".join(" ".join(kept).split())


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


class _Data:
    """The DATA block of a request: thesis pages (label, page, text) and named fields."""

    def __init__(self, user_text: str):
        self.pages: list[tuple[str, int, str]] = []
        self.fields: dict[str, list[str]] = {}
        match = _DATA.search(user_text)
        if not match:
            return
        body = match.group(2)
        headers = list(_BLOCK_HEADER.finditer(body))
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
            content = body[header.end():end].strip("\n")
            kind, name, rest = header.group(1), header.group(2).strip(), header.group(3) or ""
            if kind == "source":
                page = re.search(r"page: (\d+)", rest)
                if page:
                    self.pages.append((name, int(page.group(1)), content))
            elif kind == "field":
                self.fields.setdefault(name, []).append(content)

    def find(self, quote: str) -> tuple[str, int] | None:
        wanted = _norm(quote)
        for label, page, text in self.pages:
            if wanted in _norm(text):
                return label, page
        return None

    def evidence(self, quotes: list[str], needed: int = 1) -> list[dict] | None:
        """Evidence for the quotes found in the supplied pages, or None if fewer than `needed` are."""
        found = []
        for quote in quotes:
            where = self.find(quote)
            if where is not None:
                found.append({"source": where[0], "page_number": where[1], "quote": quote})
        return found if len(found) >= max(needed, 1) else None

    def sentences(self, keywords: set[str], limit: int) -> list[tuple[str, int, str]]:
        """Up to `limit` sentences (label, page, sentence) that share the most keywords."""
        scored = []
        for label, page, text in self.pages:
            for raw in _SENTENCE.findall(_prose(text)):
                sentence = raw.strip()
                if not 6 <= len(sentence.split()) <= 45 or not sentence[0].isupper():
                    continue
                score = len(_words(sentence) & keywords)
                if score:
                    scored.append((score, label, page, sentence))
        scored.sort(key=lambda item: -item[0])
        seen, picked = set(), []
        for _, label, page, sentence in scored:
            if sentence not in seen:
                seen.add(sentence)
                picked.append((label, page, sentence))
            if len(picked) == limit:
                break
        return picked


def _analysis(aspect_key: str, data: _Data) -> dict:
    aspect = ASPECTS[aspect_key]
    items = []
    for kind, status, statement, quotes, reasoning in ANALYSIS.get(aspect_key, []):
        # A contradiction needs both sides; anything else needs at least one located quote.
        evidence = data.evidence(quotes, needed=2 if status == "contradictory" else 1)
        if evidence:
            items.append({"kind": kind, "statement": statement, "status": status, "evidence": evidence,
                          "reasoning": reasoning, "model_confidence": "high"})
    if not items:                                   # not the sample thesis: keyword fallback
        for label, page, sentence in data.sentences(_words(aspect.query), 3):
            items.append({
                "kind": aspect.kinds[0], "status": "stated",
                "statement": f"Demo summary: {sentence[:560]}",
                "evidence": [{"source": label, "page_number": page, "quote": sentence}],
                "reasoning": None, "model_confidence": "low",
            })
    if not items:
        items.append({"kind": aspect.kinds[0], "status": "missing", "evidence": [], "reasoning": None,
                      "statement": f"The supplied excerpts do not discuss {aspect.focus}.",
                      "model_confidence": "low"})
    return {"items": items[:12]}


def _questions(aspect_key: str, data: _Data) -> dict:
    categories, examiners = ASPECT_QUESTIONS[aspect_key]
    candidates = []
    for q in QUESTIONS.get(aspect_key, []):
        evidence = data.evidence(q["quotes"])
        if not evidence:
            continue
        strong, adequate, weak = q["rubric"]
        candidates.append({
            "text": q["text"], "category": q["category"], "difficulty": q["difficulty"],
            "examiner": q["examiner"], "thesis_evidence": evidence, "external_evidence": [],
            "examiner_reasoning": q["reasoning"], "literature_link": None,
            "expected_answer_points": q["points"],
            "rubric": {"strong": strong, "adequate": adequate, "weak": weak},
            "follow_ups": q["follow_ups"],
        })
    if not candidates:                              # not the sample thesis: template questions
        templates = (
            ("justify", "You write that {s} Why did you make that choice, and what alternatives did you consider?"),
            ("challenge", "Suppose an examiner doubts this part of your work: {s} What evidence would you give "
                          "to convince them?"),
        )
        for (difficulty, template), (label, page, sentence) in zip(
                templates, data.sentences(_words(ASPECTS[aspect_key].query), 2)):
            short = sentence if len(sentence) <= 220 else sentence[:217].rsplit(" ", 1)[0] + "."
            short = short[0].lower() + short[1:] if short[:2] != short[:2].upper() else short
            candidates.append({
                "text": template.format(s=short)[:400], "category": categories[0], "difficulty": difficulty,
                "examiner": examiners[0],
                "thesis_evidence": [{"source": label, "page_number": page, "quote": sentence}],
                "external_evidence": [], "literature_link": None,
                "examiner_reasoning": "Demo question built from a sentence of your thesis.",
                "expected_answer_points": ["Explains the reasoning behind this part of the work",
                                           "Names at least one alternative or limitation",
                                           "Supports the answer with evidence from the study"],
                "rubric": {"strong": "Clear reasoning, an alternative and supporting evidence.",
                           "adequate": "Some reasoning but little evidence or no alternative.",
                           "weak": "Restates the sentence without explaining it."},
                "follow_ups": ["What would you do differently if you started again?"],
            })
    return {"candidates": candidates[:6]}


_LIMITATION = re.compile(r"\b(limitation|i accept|i admit|should have|did not|didn't|couldn't|could not|"
                         r"weakness|bias|not able|cannot rule out|can't rule out)\b", re.IGNORECASE)


def _evaluate(data: _Data) -> dict:
    answer = " ".join(data.fields.get("answer", []))
    points = data.fields.get("expected_points", [])
    answer_words = _words(answer)
    addressed = []
    for index, point in enumerate(points[:5]):
        point_words = _words(point)
        overlap = len(point_words & answer_words)
        if point_words and (overlap >= 2 or overlap / len(point_words) >= 0.4):
            addressed.append(index)
    length = len(answer.split())
    if length >= 25 and points and len(addressed) >= max(1, (len(points) + 1) // 2):
        outcome = "strong"
    elif length >= 10 and (addressed or length >= 40):
        outcome = "partial"
    else:
        outcome = "weak"
    missed = [points[i] for i in range(min(len(points), 5)) if i not in addressed]
    if outcome == "strong":
        feedback = "You covered most of the points an examiner would look for."
    elif addressed:
        feedback = "You touched on some key points, but not all of them."
    elif outcome == "partial":
        feedback = "Your answer has some substance, but it did not clearly cover the main points."
    else:
        feedback = "Your answer did not yet address the main points behind this question."
    honest = bool(_LIMITATION.search(answer))
    if honest:
        feedback += " Being open about a limitation is a good sign in a viva."
    if missed:
        feedback += f" Consider also: {missed[0].rstrip('.')}."
    feedback = f"{feedback} {DEMO_NOTE}"[:600]
    return {"outcome": outcome, "addressed_points": addressed, "feedback": feedback,
            "acknowledged_limitation": honest}


def _selfcheck(data: _Data) -> dict:
    label, page, text = data.pages[0]
    quote = data.sentences(_words(text), 1)[0][2] if data.sentences(_words(text), 1) else text
    return {"items": [{"question": "What does this diagnostic page describe?",
                       "evidence": [{"source": label, "page_number": page, "quote": quote}], "note": None}]}


class DemoProvider:
    name = "demo"

    def generate(self, request: AIRequest) -> AIResponse:
        title = (request.json_schema or {}).get("title", "")
        data = _Data(request.messages[-1].content)
        if title in _ANALYSIS_TITLES:
            output = _analysis(_ANALYSIS_TITLES[title], data)
        elif title in _QUESTION_TITLES:
            output = _questions(_QUESTION_TITLES[title], data)
        elif title == "EvaluationOutput":
            output = _evaluate(data)
        elif title == "DiagnosticOutput" and data.pages:
            output = _selfcheck(data)
        else:
            output = {}
        text = json.dumps(output)
        return AIResponse(text=text, model=request.model,
                          usage=Usage(len(request.messages[-1].content) // 4, len(text) // 4))
