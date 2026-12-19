"""
Search terms: planned LOCALLY and DETERMINISTICALLY, approved by the student.

The plan (no network): for each aspect with a current analysis, the most
distinctive words of that aspect's analysis statements, scored as
    count in the aspect's statements x log(1 + pages / pages containing the word)
over the thesis's own page text (stopwords and words shorter than 4 letters
dropped; ties broken alphabetically). At most PLAN_WORDS words per query.
Planning also skips (PLANNING ONLY; a student may still type any of these):
  * number words ("three", "twelve", "first") and tokens containing digits;
  * GENERIC_WORDS, research vocabulary that says nothing about the topic.
Tokenising (words(), used by planning AND the verbatim check) first maps the
Unicode hyphens U+2010 and U+2011 to "-" and removes soft hyphens (U+00AD):
AI models often write "post‑test" with a non-breaking hyphen, which used to
split it into the fragments "post" and "test".

Approval rules (validate_queries), applied to whatever the student submits:
  * 1-MAX_QUERIES queries, each 1-MAX_WORDS words of letters, digits and
    hyphens, at most MAX_QUERY_CHARS characters; duplicates removed;
  * a query may not contain VERBATIM_WORDS or more consecutive words that
    occur in the thesis text: search terms are keywords, never sentences.

Even keywords can reveal an unpublished research topic: TOPIC_WARNING is
shown with every plan and must be acknowledged before any search.
"""

import math
import re
from collections import Counter

from backend.modules.retrieval.bm25 import STOPWORDS

MAX_QUERIES = 7
MAX_WORDS = 8
PLAN_WORDS = 5
TOPIC_WORDS = 4      # the topic query
ANCHOR_WORDS = 2     # topic words that start every aspect query
MAX_QUERY_CHARS = 120
VERBATIM_WORDS = 5

TOPIC_WARNING = (
    "These search terms will be sent to OpenAlex and Crossref, external services outside ThesisGuard. "
    "Even keywords can reveal your research topic before publication. Only the exact terms you approve "
    "are sent: never sentences from your thesis, your name or your email. Remove anything you do not "
    "want to disclose.")

_WORD = re.compile(r"[^\W_][\w-]*", re.UNICODE)
_QUERY_WORD = re.compile(r"^[^\W_][\w-]{0,39}$", re.UNICODE)
# U+2010 HYPHEN and U+2011 NON-BREAKING HYPHEN -> "-"; U+00AD SOFT HYPHEN removed.
# (Dashes such as U+2013 are NOT hyphens: "pages 1–5" stays two tokens.)
_HYPHENS = str.maketrans({"‐": "-", "‑": "-", "­": None})

NUMBER_WORDS = frozenset((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred "
    "thousand million billion first second third fourth fifth sixth seventh eighth ninth tenth "
    "single double triple dozen").split())

GENERIC_WORDS = frozenset((
    "thesis study studies research author authors paper chapter section work report reports reported "
    "reporting result results finding findings data analysis analyses method methods approach use used "
    "uses using based shows showed show shown suggests suggest indicates indicate states stated "
    "describes described assess assessed assesses measure measured change changes changed actual "
    "overall total also various different specific particular however although potential possible "
    "likely "
    # Research-method vocabulary: on its own it matches papers from every field (nursing, air quality, ...).
    "qualitative quantitative descriptive content mixed case cases evaluation evaluate evaluated evaluates "
    "aspect aspects general context limited limitation limitations validity external internal reliability "
    "sample samples sampling participant participants survey surveys interview interviews questionnaire "
    "statement statements claim claims claimed provide provides provided include includes included "
    "focus focuses process processes observed observation observations metric metrics indicator indicators "
    "number numbers rate rates time times real level levels quality issue issues problem problems "
    "question questions objective objectives future clear unclear lack lacks "
    "consist consists consisting instrument instruments assume assumes assumed assumption assumptions "
    "sufficient insufficient domain domains contexts represent represents representative omit omits omitting "
    "single small large multiple average iteration iterations implementation statistics statistical completion "
    "comparative themselves study studies method methods design designs analysis analyses approach approaches "
    "performance project projects mock review reviews research researcher researchers evaluating assessing examining exploring without within whether").split())

# Short technical words the planner may use although they have fewer than four letters.
SHORT_TERMS = frozenset("web api apis app apps iot llm llms gpt sql nlp gpu cpu erp crm ehr gis bim dna rna mri ecg eeg".split())


class InvalidSearchTerms(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def relevant(query: str, title: str, abstract: str | None) -> bool:
    """
    Does a found work share enough of the query's meaningful words? Search engines (Crossref above all)
    also return works that match a single common word; those are dropped. A third of the query's content
    words, and at least two, must appear in the title or abstract (Crossref often has no abstract).
    """
    wanted = {w for w in words(query) if len(w) >= 3 and w not in STOPWORDS}
    if not wanted:
        return True
    have = set(words(f"{title} {abstract or ''}"))
    have |= {part for w in have for part in w.split("-") if part}
    matched = sum(1 for w in wanted if w in have or any(part in have for part in w.split("-") if part))
    return matched >= min(len(wanted), max(2, math.ceil(len(wanted) / 3)))


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall((text or "").translate(_HYPHENS))]


def plannable(word: str) -> bool:
    """May the automatic planner propose this (lower-case) word? Never applied to approved queries."""
    if (len(word) < 4 and word not in SHORT_TERMS) or word in STOPWORDS or word in GENERIC_WORDS:
        return False
    if any(ch.isdigit() for ch in word):                       # "2024", "t1", "covid-19"
        return False
    parts = [part for part in word.split("-") if part]
    return not (word in NUMBER_WORDS or (parts and all(part in NUMBER_WORDS for part in parts)))  # "twenty-five"


def topic_terms(statements_by_aspect: dict[str, list[str]], pages: list[set[str]]) -> list[str]:
    """
    The thesis's topic words: words that appear in the statements of SEVERAL aspects (the subject runs
    through the whole analysis; method words stay in one aspect). A word also on the first page (the
    title page) counts as one more aspect. Scored spread x log(1 + count); ties alphabetical.
    A part of a hyphenated word ("assisted" of "ai-assisted") is dropped when the whole word is as common.
    """
    title_page = pages[0] if pages else set()
    title_parts = {part for w in title_page for part in w.split("-")}
    spread, counts = Counter(), Counter()
    for statements in statements_by_aspect.values():
        # "web-application" also counts as "web" and "application", so the subject is found however it is written.
        aspect_words = [w for statement in statements for word in words(statement)
                        for w in dict.fromkeys([word, *word.split("-")]) if w and plannable(w)]
        counts.update(aspect_words)
        spread.update(set(aspect_words))
    candidates = {w for w in counts if spread[w] >= 2}
    redundant = {part for w in candidates if "-" in w for part in w.split("-")
                 if part in candidates and spread[part] == spread[w] and counts[part] == counts[w]}
    scored = sorted((((spread[w] + (w in title_page or w in title_parts)) * math.log(1 + counts[w])), w)
                    for w in candidates - redundant)
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [w for _, w in scored[:TOPIC_WORDS]]


def plan_queries(statements_by_aspect: dict[str, list[str]], page_texts: list[str]) -> list[dict]:
    pages = [set(words(text)) for text in page_texts]
    total = max(1, len(pages))
    topic = topic_terms(statements_by_aspect, pages)
    plans = []
    if topic:
        plans.append({"aspect": "topic", "query": " ".join(topic), "terms": topic})
    anchors = topic[:ANCHOR_WORDS]
    for aspect, statements in statements_by_aspect.items():
        counts = Counter(w for statement in statements for w in words(statement) if plannable(w))
        scored = sorted(((count * math.log(1 + total / max(1, sum(1 for p in pages if w in p))), w)
                         for w, count in counts.items() if w not in anchors),
                        key=lambda pair: (-pair[0], pair[1]))
        # Every query keeps the thesis's topic in it, so an aspect query cannot drift into another field.
        chosen = anchors + [w for _, w in scored[:PLAN_WORDS - len(anchors)]]
        if len(chosen) > len(anchors):
            plans.append({"aspect": aspect, "query": " ".join(chosen), "terms": chosen})
    seen, unique = set(), []
    for plan in plans:
        if plan["query"] not in seen:
            seen.add(plan["query"])
            unique.append(plan)
    return unique[:MAX_QUERIES]


def validate_queries(queries: list[str], page_texts: list[str]) -> list[str]:
    cleaned = []
    for query in queries:
        query_words = (query or "").split()
        if not query_words or len(query_words) > MAX_WORDS:
            raise InvalidSearchTerms("SEARCH_TERMS_INVALID", f"each query must have 1-{MAX_WORDS} words")
        if any(not _QUERY_WORD.match(w) for w in query_words):
            raise InvalidSearchTerms("SEARCH_TERMS_INVALID", "queries may contain only words (letters, digits, hyphens)")
        text = " ".join(query_words)
        if len(text) > MAX_QUERY_CHARS:
            raise InvalidSearchTerms("SEARCH_TERMS_INVALID", f"each query may have at most {MAX_QUERY_CHARS} characters")
        if text.lower() not in (c.lower() for c in cleaned):
            cleaned.append(text)
    if not 1 <= len(cleaned) <= MAX_QUERIES:
        raise InvalidSearchTerms("SEARCH_TERMS_INVALID", f"approve between 1 and {MAX_QUERIES} queries")
    thesis_ngrams = set()
    for page in page_texts:
        tokens = words(page)
        thesis_ngrams.update(tuple(tokens[i:i + VERBATIM_WORDS]) for i in range(len(tokens) - VERBATIM_WORDS + 1))
    for query in cleaned:
        tokens = [w.lower() for w in query.split()]
        if any(tuple(tokens[i:i + VERBATIM_WORDS]) in thesis_ngrams
               for i in range(len(tokens) - VERBATIM_WORDS + 1)):
            raise InvalidSearchTerms("SEARCH_TERMS_VERBATIM",
                                     f"a query repeats {VERBATIM_WORDS} or more consecutive words of the thesis; "
                                     "use keywords, not sentences")
    return cleaned


MAX_WORKS = 20          # papers kept per search, best first
DISTINCTIVE_SHARE = 0.5  # a word in more than half of the found papers does not tell them apart
MIN_SHARE_OF_BEST = 0.35  # papers scoring below this share of the best paper's score are dropped


def _stem(word: str) -> str:
    """Crude, deterministic stem: 'code'/'coding', 'developer'/'development', 'tools'/'tool' match."""
    word = word.lower()
    for suffix in ("ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:5]


def _content_stems(text: str) -> set[str]:
    stems = set()
    for word in words(text):
        for part in [word, *word.split("-")]:
            if len(part) >= 3 and part not in STOPWORDS and part not in GENERIC_WORDS:
                stems.add(_stem(part))
    return stems


def rank_works(queries: list[str], texts: list[str], limit: int = MAX_WORKS) -> list[int]:
    """
    Which found papers to keep, best first (indexes into `texts`, each a paper's title + abstract).

    The search words of ALL queries together describe the thesis; the CORE words are those of the first
    query (the planner's topic query) and any word used in two or more queries (the topic anchors).
    A paper scores the words it shares with them, each weighted by how rare it is among the found
    papers, core words double: words nearly every result contains (they were in every query) count
    little, words that set the thesis apart count a lot. A paper is kept only if it shares at least
    two DISTINCTIVE words (in at most half of the found papers), one of them a core word. Papers far
    below the best are dropped, and at most `limit` are kept.
    """
    if not queries or not texts:
        return list(range(min(len(texts), limit)))
    per_query = [_content_stems(q) for q in queries]
    profile = set().union(*per_query)
    used = Counter(w for stems in per_query for w in stems)
    core = per_query[0] | {w for w, n in used.items() if n >= 2}
    papers = [_content_stems(text) & profile for text in texts]
    total = len(papers)
    share = {w: sum(1 for p in papers if w in p) / total for w in profile}
    weight = {w: math.log(1 + 1 / max(share[w], 1 / total)) * (2 if w in core else 1) for w in profile}
    scored = []
    for index, matched in enumerate(papers):
        distinctive = {w for w in matched if share[w] <= DISTINCTIVE_SHARE or total < 4}
        if len(matched) < min(2, len(profile)) or not distinctive & core \
                or len(distinctive) < min(2, len(profile)):
            continue
        scored.append((sum(weight[w] for w in matched), index))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    kept = sorted(((s, i) for s, i in scored if s >= MIN_SHARE_OF_BEST * best), key=lambda pair: (-pair[0], pair[1]))
    return [index for _, index in kept[:limit]]


# Aspects that describe what the thesis is about, in the order used for the semantic description.
# Limitations are left out: they often name side details ("a Finnish air-quality tracker").
DESCRIPTION_ASPECTS = ("research_problem", "contributions", "technical_design", "methodology", "results",
                       "literature_gap")
DESCRIPTION_CHARS = 1400


def thesis_description(statements_by_aspect: dict[str, list[str]], limit: int = DESCRIPTION_CHARS) -> str:
    """A short plain-text description of the thesis (analysis statements) for OpenAlex semantic search."""
    parts, size = [], 0
    for aspect in DESCRIPTION_ASPECTS:
        for statement in statements_by_aspect.get(aspect, []):
            statement = " ".join(statement.split())
            if statement and size + len(statement) + 1 <= limit:
                parts.append(statement)
                size += len(statement) + 1
    return " ".join(parts)
