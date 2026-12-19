"""
Synthetic retrieval evaluation (CP7 stage D). Runs the real extraction,
structure detection, chunking and BM25 code on three synthetic theses and
the frozen gold set (retrieval_gold.py).

Gates, fixed before any result was seen:
  keyword queries  Recall@3 >= 0.90 and Recall@10 >= 0.95
Paraphrase and section metrics are REPORTED, not gated. None of this says
anything about real theses (README: quality gate G1).

Hybrid search (2026-12-18): the same gold set is also ranked by embeddings
alone ("dense") and by BM25 + embeddings merged with RRF ("hybrid"), using the
local model in storage/models (skipped if it is not there). The keyword gate
applies to hybrid too, since hybrid is what the app uses. Nothing (RRF K, the
dense list length, the model, the query prefix) was tuned on this set.
"""

import json
import tempfile
from pathlib import Path

import pytest

from backend.modules.documents import processing_service
from backend.modules.documents.processors import pdf_processor
from backend.modules.retrieval.evaluation import gains_for, mrr_at, ndcg_at, recall_at, summarise
from backend.modules.retrieval.index_builder import derive_index
from backend.modules.retrieval import embeddings
from backend.modules.retrieval.service import DEFAULT_KINDS, assemble_index, ranked
from backend.tests.retrieval_gold import GOLD, GOLD_VERSION
from backend.tests.thesis_fixtures import ALL_THESES

REPORT = {}


def test_metric_definitions():
    assert recall_at([0, 1, 2], 2) == 0.0 and recall_at([0, 1, 2], 3) == 1.0
    assert mrr_at([0, 2, 2], 10) == 0.5 and mrr_at([0, 0], 10) == 0.0
    assert ndcg_at([2, 0], [2, 0], 10) == 1.0
    assert ndcg_at([0, 2], [2, 0], 10) == pytest.approx(1 / 1.58496, rel=1e-3)
    assert ndcg_at([0, 0], [0, 0], 10) == 0.0


@pytest.fixture(scope="module")
def indexes():
    pdf_processor_resolve = pdf_processor.resolve_tesseract_cmd
    pdf_processor.resolve_tesseract_cmd = lambda configured: None
    built = {}
    try:
        for thesis in ALL_THESES:
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "t.pdf"
                source.write_bytes(thesis.pdf())
                result = pdf_processor.process_pdf(file_path=source, output_dir=Path(folder) / "out")
            sections, version = processing_service._detect_sections_safely(1, result)
            pages = processing_service._page_rows(result)
            derived = derive_index(1, pages, sections, version)
            assert derived.status == "built"
            texts = {page.page_number: page.text for page in pages}
            index = assemble_index(1, derived.content_fingerprint, derived.structure_fingerprint,
                                   derived.chunks, texts, {})
            built[thesis.name] = (index, thesis, texts)
    finally:
        pdf_processor.resolve_tesseract_cmd = pdf_processor_resolve
    return built


def gold_spans(thesis, texts, keys):
    spans = []
    for key in keys:
        sentence = thesis.facts[key]
        found = [(page, text.index(sentence), text.index(sentence) + len(sentence))
                 for page, text in texts.items() if sentence in text]
        assert len(found) == 1, f"gold fact {key!r} must occur exactly once"
        spans += found
    return spans


def evaluate(indexes, mode: str):
    rows = []
    for thesis_name, category, query, keys in GOLD:
        index, thesis, texts = indexes[thesis_name]
        eligible = [chunk for chunk in index.chunks if chunk.kind in DEFAULT_KINDS]
        all_gains = gains_for(eligible, gold_spans(thesis, texts, keys))
        hits = ranked(index, query, DEFAULT_KINDS, mode=mode)
        ranked_gains = gains_for([chunk for chunk, _ in hits], gold_spans(thesis, texts, keys))
        rows.append({"category": category, "ranked_gains": ranked_gains, "all_gains": all_gains,
                     "query": query, "thesis": thesis_name})
    return rows


def report(mode: str, rows) -> dict:
    metrics = summarise(rows)
    REPORT[mode] = metrics
    print(f"\n=== {mode} ===")
    print(json.dumps(metrics, indent=1))
    misses = [(r["thesis"], r["category"], r["query"]) for r in rows if not recall_at(r["ranked_gains"], 3)]
    print("not in top 3:", misses)
    return metrics


def test_synthetic_retrieval_evaluation(indexes):
    chunk_counts = {name: len(value[0].chunks) for name, value in indexes.items()}
    print(f"\nGOLD_VERSION={GOLD_VERSION} chunks per thesis={chunk_counts}")
    metrics = report("bm25", evaluate(indexes, "bm25"))
    assert metrics["keyword"]["recall@3"] >= 0.90
    assert metrics["keyword"]["recall@10"] >= 0.95


def local_embedder():
    folder = embeddings.model_dir()
    if not all((folder / name).is_file() for name in embeddings.MODEL_FILES):
        pytest.skip(f"local embedding model not found in {folder}")
    return embeddings.Embedder(folder)


def test_synthetic_retrieval_evaluation_dense_and_hybrid(indexes, monkeypatch):
    embedder = local_embedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: embedder)
    for index, _, _ in indexes.values():
        index.vectors = embedder.embed_passages(index.embed_texts)
    try:
        report("dense", evaluate(indexes, "dense"))
        hybrid = report("hybrid", evaluate(indexes, "hybrid"))
    finally:
        for index, _, _ in indexes.values():
            index.vectors = None
    print("\nSUMMARY recall@3 / recall@10 / mrr@10")
    for mode in ("bm25", "dense", "hybrid"):
        for category, m in REPORT.get(mode, {}).items():
            print(f"  {mode:6} {category:10} {m['recall@3']:.3f} / {m['recall@10']:.3f} / {m['mrr@10']:.3f}")
    assert hybrid["keyword"]["recall@3"] >= 0.90
    assert hybrid["keyword"]["recall@10"] >= 0.95
