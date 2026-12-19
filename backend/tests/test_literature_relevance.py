"""Literature search terms stay on the thesis topic, and off-topic results are dropped."""

import pytest

from backend.modules.literature import runner
from backend.modules.literature.records import Work
from backend.modules.literature.terms import plan_queries, rank_works, relevant, topic_terms, words

STATEMENTS = {
    "research_problem": ["Developers struggle to integrate language models into web applications reliably."],
    "methodology": ["A qualitative descriptive content analysis of web applications that integrate language models."],
    "results": ["Language models in web applications reduced development time in the observed projects."],
    "limitations": ["The sample of web applications was small and limited to one framework."],
}
PAGES = ["Building web applications with language models", "Web applications and language models in practice", "Integration patterns", "Evaluation of results",
         "A survey of nursing students", "Chapter on data"]


def test_topic_terms_are_words_shared_by_several_aspects():
    topic = topic_terms(STATEMENTS, [set(words(p)) for p in PAGES])
    assert {"applications", "language", "models"} & set(topic)
    assert "qualitative" not in topic and "descriptive" not in topic


def test_every_aspect_query_carries_the_topic_and_no_method_jargon():
    plans = plan_queries(STATEMENTS, PAGES)
    assert plans[0]["aspect"] == "topic"
    anchors = plans[0]["terms"][:2]
    for plan in plans:
        assert plan["terms"][:2] == anchors or plan["aspect"] == "topic"
        assert not {"qualitative", "descriptive", "content", "sample", "limited"} & set(plan["terms"])


def test_relevant_drops_works_that_share_only_one_word():
    query = "language models web applications integration"
    assert relevant(query, "Integrating large language models into web applications", None)
    assert not relevant(query, "Qualitative research in nursing education", "A study of nursing students.")
    assert not relevant(query, "Air quality models for urban areas", None)          # one shared word only
    assert relevant(query, "Untitled", "We study web-based applications of language models.")  # abstract counts


def test_hyphenated_words_match_their_parts():
    assert relevant("machine learning", "Machine-learning methods", None)


def test_a_query_without_content_words_keeps_everything():
    assert relevant("of the", "Anything at all", None)


NOISY = [
    "Evaluating AI-assisted code generation tools: performance, code quality and developer confidence",
    "Empirical Evaluation of AI-Assisted Code Generation on Full-Stack Web Development Performance",
    "The Impact of AI-Assisted Coding Tools on Agile Software Development Practices",
    "AI-assisted feedback and reflection in vocal music training",
    "Understanding the Performance Impact of AI-Assisted Design Tools on Fashion Designers",
    "Using AI-assisted tools to enhance secondary students' writing performance",
    "Privacy-Preserving Digital Payments: AI and Big Data Integration for Secure Biometric Authentication",
    "AI-Assisted Development of Sustainable Mechanical Systems",
    "Exploring AI-Assisted Language Learning for EFL Learners' Speaking Development",
    "Figure 12: AI-assisted framework of integrated air pollution monitoring model",
]
QUERIES = ["development web tools ai-assisted", "development web tools chatgpt cursor",
           "development web apis authentication ai-assisted", "development web air-quality assistants code"]


def test_rank_keeps_papers_about_the_thesis_and_drops_the_rest():
    kept = [NOISY[i] for i in rank_works(QUERIES, NOISY)]
    assert kept[0].startswith("Empirical Evaluation of AI-Assisted Code Generation on Full-Stack Web")
    assert set(kept) == set(NOISY[:3])


def test_rank_caps_the_list():
    texts = [f"AI-assisted web code tools study {n}" for n in range(30)] + ["unrelated"] * 30
    assert len(rank_works(QUERIES, texts, limit=20)) == 20


def test_planner_uses_the_title_page_and_short_technical_words():
    statements = {"technical_design": ["Mock data is used for evaluating AI-assisted web development tools."],
                  "limitations": ["Only a single small web-application project was built."]}
    topic = topic_terms(statements, [set(words("Building Web Applications with AI"))])
    assert topic[0] == "web" and "assisted" not in topic


def test_collect_drops_off_topic_results(monkeypatch):
    def work(n, title):
        return Work(source="openalex", doi=None, openalex_id=f"W{n}", title=title, year=2026, authors=(),
                    venue=None, work_type=None, url=None, abstract=None, abstract_source=None, retracted=False)

    found = [work(n, title) for n, title in enumerate(NOISY)]
    monkeypatch.setattr(runner.clients, "openalex_search", lambda client, query: found)
    monkeypatch.setattr(runner, "trust_sources", lambda: True)          # no Crossref lookups
    results, hits, _ = runner.collect(object(), QUERIES, ["openalex"])
    assert {w.title for w, _ in results} == set(NOISY[:3])
    assert {merged for merged, *_ in hits} == set(range(len(results)))


def test_thesis_description_uses_what_the_thesis_is_about_and_skips_limitations():
    from backend.modules.literature.terms import thesis_description
    text = thesis_description({"limitations": ["The case study is a Finnish air-quality tracker."],
                               "methodology": ["Three AI coding tools   were compared."],
                               "research_problem": ["How well do AI tools build web applications?"]})
    assert text == "How well do AI tools build web applications? Three AI coding tools were compared."
    assert len(thesis_description({"research_problem": ["x" * 900, "y" * 900]})) <= 1400


def test_collect_searches_by_meaning_when_a_description_is_given(monkeypatch):
    def work(n, title):
        return Work(source="openalex", doi=None, openalex_id=f"S{n}", title=title, year=2026, authors=(),
                    venue=None, work_type=None, url=None, abstract=None, abstract_source=None, retracted=False)

    calls = []
    monkeypatch.setattr(runner.clients, "openalex_semantic_search",
                        lambda client, text: calls.append(text) or [work(n, f"Paper {n}") for n in range(30)])
    monkeypatch.setattr(runner.clients, "openalex_search", lambda client, query: pytest.fail("keyword search"))
    monkeypatch.setattr(runner.clients, "crossref_search", lambda client, query: pytest.fail("keyword search"))
    monkeypatch.setattr(runner, "trust_sources", lambda: True)
    results, hits, _ = runner.collect(object(), QUERIES, ["openalex", "crossref"], "A thesis about AI web apps.")
    assert calls == ["A thesis about AI web apps."]
    assert [w.title for w, _ in results] == [f"Paper {n}" for n in range(20)]     # most similar first, top 20
    assert len(hits) == 20


def test_collect_falls_back_to_keywords_when_semantic_search_fails(monkeypatch):
    from backend.modules.literature.http import LiteratureSourceError

    def failing(client, text):
        raise LiteratureSourceError("bad_request")

    monkeypatch.setattr(runner.clients, "openalex_semantic_search", failing)
    monkeypatch.setattr(runner.clients, "openalex_search", lambda client, query: [])
    monkeypatch.setattr(runner, "trust_sources", lambda: True)
    results, _, _ = runner.collect(object(), QUERIES, ["openalex"], "A thesis about AI web apps.")
    assert results == []


def test_semantic_results_skip_datasets_and_repeated_titles(monkeypatch):
    def work(n, title, kind="article"):
        return Work(source="openalex", doi=None, openalex_id=f"D{n}", title=title, year=2026, authors=(),
                    venue=None, work_type=kind, url=None, abstract=None, abstract_source=None, retracted=False)

    found = [work(1, "AI Assistance Variants"), work(2, "AI assistance variants."), work(3, "Replication package", "dataset"),
             work(4, "Another paper")]
    monkeypatch.setattr(runner.clients, "openalex_semantic_search", lambda client, text: found)
    monkeypatch.setattr(runner, "trust_sources", lambda: True)
    results, _, _ = runner.collect(object(), QUERIES, ["openalex"], "A thesis.")
    assert [w.title for w, _ in results] == ["AI Assistance Variants", "Another paper"]
