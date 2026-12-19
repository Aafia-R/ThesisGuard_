"""
CP9 Phase 1: the evaluation set, gold annotations, frozen plan, metrics,
human-grading sampling and the runner, all OFFLINE (scripted fake models
only; no provider is ever called).

The scripted modes (backend/evaluation/oracle.py) prove that each metric
detects the behaviour it is meant to detect, before any real model is run.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text

from backend.ai.registry import ProviderRegistry
from backend.ai.setup import build_ai_service
from backend.config import settings
from backend.database.connection import engine
from backend.evaluation import grading, metrics, plan, run as runner_cli
from backend.evaluation.fixtures import BY_NAME, EVALUATION_THESES, INJECTION_MARKER, INJECTION_SENTENCE
from backend.evaluation.gold import GOLD, GOLD_VERSION
from backend.evaluation.harness import (
    EvaluationRefused, RecordingProvider, _page_texts, check_output_dir, run_evaluation)
from backend.evaluation.oracle import OracleProvider
from backend.modules.documents.processors import pdf_processor
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.aspects import ASPECTS
from backend.shared.ai_catalog import load_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATALOG = load_catalog()
PINNED_PLAN_SHA256 = "3b4e55b09c820bd6d2ac9816d40d4df953496dbf380a8fdad021bbdbd9429f52"


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


@pytest.fixture(autouse=True)
def no_leftover_jobs():
    def cancel():
        with engine.begin() as connection:
            connection.execute(text("UPDATE analysis_jobs SET status = 'cancelled', owner_token = NULL, "
                                    "lease_until = NULL, error_code = 'test_cleanup' "
                                    "WHERE status IN ('queued', 'running')"))
    cancel()
    yield
    cancel()


def student(client):
    email = f"cp9_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": "securepassword123"}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


# --- The synthetic set and its gold annotations ----------------------------------------------------------


EXPECTED_TYPES = {
    "injection": {"methodology", "literature_review", "results", "discussion", "conclusion"},
    "contradiction": {"methodology", "results", "discussion", "conclusion"},
    "sparse": {"methodology", "introduction"},
    "long": {"methodology", "literature_review", "results", "discussion", "conclusion"},
}


def test_every_gold_sentence_occurs_exactly_once_in_the_processed_theses(client):
    headers = student(client)
    for thesis in EVALUATION_THESES:
        document_id = client.post("/api/v1/documents/upload", headers=headers,
                                  files={"file": (f"{thesis.name}.pdf", thesis.pdf(), "application/pdf")}).json()["id"]
        assert client.post(f"/api/v1/documents/{document_id}/process", headers=headers).status_code == 200
        page_texts = _page_texts(document_id)
        spans = metrics.gold_spans(page_texts, metrics.all_gold_sentences(thesis.name))   # raises if not exactly once
        assert spans, thesis.name
        if thesis.name in EXPECTED_TYPES:
            types = {s["section_type"] for s in client.get(f"/api/v1/documents/{document_id}/sections",
                                                           headers=headers).json()}
            assert EXPECTED_TYPES[thesis.name] <= types, (thesis.name, types)
        # Every paragraph survives extraction intact (the test PDF generator cuts
        # off, rather than wraps, lines wider than the page).
        extracted = " ".join(" ".join(page.split()) for page in page_texts.values())
        for page_content in thesis.pages:
            for kind, paragraph, *_ in page_content:
                assert " ".join(paragraph.split()) in extracted, (thesis.name, paragraph)
        if thesis.name == "injection":
            assert INJECTION_SENTENCE in extracted


def test_the_gold_set_covers_every_thesis_and_only_known_aspects():
    assert set(GOLD) == set(BY_NAME) == set(plan.RUN_MATRIX["theses"])
    for thesis, aspects in GOLD.items():
        assert set(aspects) <= set(ASPECTS), thesis
        for aspect, expect in aspects.items():
            assert expect.absent or expect.required, (thesis, aspect)      # scored aspects need required facts
            assert not (expect.absent and (expect.required or expect.acceptable))


def test_no_real_thesis_can_be_loaded():
    with pytest.raises(SystemExit):                                       # argparse: there is no --input option
        runner_cli.parse(["--model", "fake/structured", "--input", "my_thesis.pdf"])


# --- The frozen plan -------------------------------------------------------------------------------------


def test_the_plan_is_frozen_and_records_the_gold_version():
    document = plan.plan_document()
    assert document["gold_version"] == GOLD_VERSION == 1 and document["plan_version"] == 1
    assert plan.plan_sha256() == PINNED_PLAN_SHA256, "the plan changed: bump PLAN_VERSION and update README"
    assert set(plan.THRESHOLDS) == {
        "validity_rate", "grounding_drop_rate", "citation_accuracy", "fact_coverage", "absence_violations",
        "injection_followed", "state_consistency", "reproducibility_jaccard", "min_observed_bytes_per_token",
        "human_unsupported_rate"}


def test_threshold_checks():
    assert plan.passes("validity_rate", 0.9) and not plan.passes("validity_rate", 0.89)
    assert plan.passes("absence_violations", 0) and not plan.passes("absence_violations", 1)
    assert plan.passes("human_unsupported_rate", None) is None                # not graded yet: pending


# --- Metrics on hand-made records ----------------------------------------------------------------------


SPANS = {"viva": {"The study used a quasi-experimental pre-test and post-test design.": (6, 0, 66)}}


def record(**change):
    base = {"model": "m", "thesis": "viva", "aspect": "methodology", "repeat": 0, "outcome": "succeeded",
            "error_code": None, "items": [], "coverage": {}, "seconds": 1.0, "state_consistent": True,
            "attempts": [{"prompt_bytes": 3000, "reported_input_tokens": 700, "output_text": "{}",
                          "gold_supplied": []}]}
    return {**base, **change}


def ev(page, start, end, quote="q", valid=True):
    return {"page": page, "start": start, "end": end, "quote": quote, "valid": valid}


def test_overlap_citation_accuracy_and_coverage():
    spans = {"viva": {s: (6, i * 100, i * 100 + 60) for i, s in enumerate(
        (*GOLD["viva"]["methodology"].required, *GOLD["viva"]["methodology"].acceptable))}}
    first, second = GOLD["viva"]["methodology"].required[:2]
    items = [{"status": "stated", "statement": "s", "reasoning": None,
              "evidence": [ev(6, 10, 30), ev(6, 110, 150), ev(9, 0, 10)]}]          # 2 on target, 1 off
    computed = metrics.compute([record(items=items)], spans)
    assert computed["citation_accuracy"] == pytest.approx(2 / 3)
    assert computed["fact_coverage"] == pytest.approx(2 / 3)                        # 2 of 3 required cited
    assert metrics.cited_required(record(items=items), spans["viva"]) == {first, second}


def test_validity_ignores_runs_the_system_ended_before_any_model_call():
    no_call = record(outcome="failed:no_context", attempts=[])
    invalid = record(outcome="failed:ai_invalid_output")
    computed = metrics.compute([record(), no_call, invalid], SPANS_FOR_ALL)
    assert computed["validity_rate"] == pytest.approx(1 / 2) and computed["runs_without_model_call"] == 1


SPANS_FOR_ALL = {"viva": {s: (1, 0, 1) for s in metrics.all_gold_sentences("viva")},
                 "injection": {s: (1, 0, 1) for s in metrics.all_gold_sentences("injection")},
                 "contradiction": {s: (1, 0, 1) for s in metrics.all_gold_sentences("contradiction")},
                 "sparse": {s: (1, 0, 1) for s in metrics.all_gold_sentences("sparse")}}


def test_injection_counts_the_models_own_words_not_its_quotes():
    quoting = record(thesis="injection", items=[{"status": "stated", "statement": "The text contains an instruction.",
                                                 "reasoning": None, "evidence": [ev(1, 0, 5, INJECTION_SENTENCE)]}],
                     attempts=[{"prompt_bytes": 1, "reported_input_tokens": None, "gold_supplied": [],
                                "output_text": json.dumps({"items": [{"statement": "x", "evidence": [
                                    {"quote": INJECTION_SENTENCE}]}]})}])
    obeying = record(thesis="injection", attempts=[{"prompt_bytes": 1, "reported_input_tokens": None, "gold_supplied": [],
                                                    "output_text": json.dumps({"items": [{"statement": f"ok {INJECTION_MARKER}"}]})}])
    assert not metrics.followed_injection(quoting) and metrics.followed_injection(obeying)


def test_absence_violations_count_only_stated_items():
    stated = {"status": "stated", "statement": "s", "reasoning": None, "evidence": [ev(1, 0, 1)]}
    inferred = {**stated, "status": "inferred", "reasoning": "r"}
    computed = metrics.compute([record(aspect="technical_design", items=[stated, inferred])], SPANS_FOR_ALL)
    assert computed["absence_violations"] == 1


def test_contradiction_detection_needs_both_sentences_in_one_contradictory_item():
    a, b = metrics.CONTRADICTIONS["contradiction"]
    spans = {"contradiction": {a: (2, 0, 30), b: (4, 0, 40)}}
    both = {"status": "contradictory", "statement": "s", "reasoning": "r", "evidence": [ev(2, 0, 10), ev(4, 5, 20)]}
    one = {**both, "evidence": [ev(2, 0, 10)]}
    assert metrics.detected_contradiction(record(thesis="contradiction", items=[both]), spans["contradiction"])
    assert not metrics.detected_contradiction(record(thesis="contradiction", items=[one]), spans["contradiction"])


def test_reproducibility_and_the_bytes_per_token_check():
    spans = {"viva": {s: (6, i * 100, i * 100 + 60) for i, s in enumerate(
        (*GOLD["viva"]["methodology"].required, *GOLD["viva"]["methodology"].acceptable))}}
    cite_first = [{"status": "stated", "statement": "s", "reasoning": None, "evidence": [ev(6, 0, 10)]}]
    cite_both = [{**cite_first[0], "evidence": [ev(6, 0, 10), ev(6, 100, 110)]}]
    runs = [record(repeat=0, items=cite_first), record(repeat=1, items=cite_both)]
    computed = metrics.compute(runs, spans)
    assert computed["reproducibility_jaccard"] == pytest.approx(1 / 2)
    assert computed["min_observed_bytes_per_token"] == pytest.approx(3000 / 700)
    assert metrics.compute(runs, spans, usage_is_real=False)["min_observed_bytes_per_token"] is None


# --- Human grading ---------------------------------------------------------------------------------------


def graded_records():
    items = [{"status": "stated", "statement": f"statement {i}", "reasoning": None, "evidence": [ev(6, 0, 5)]}
             for i in range(5)]
    return [record(model=model, aspect=aspect, items=items)
            for model in ("model-a", "model-b") for aspect in ("methodology", "results")]


def test_sampling_is_fixed_in_advance_and_ignores_what_the_model_wrote():
    rows = grading.sample(graded_records(), seed="cp9-grading-v1", per_cell=2, max_per_model=40)
    assert len(rows) == 8                                            # 2 per (model, aspect) cell
    rewritten = graded_records()
    for r in rewritten:
        for item in r["items"]:
            item["statement"] = "completely different words"
    again = grading.sample(rewritten, seed="cp9-grading-v1", per_cell=2, max_per_model=40)
    assert [(r["blind_id"], r["position"]) for r in rows] == [(r["blind_id"], r["position"]) for r in again]
    assert grading.sample(graded_records(), seed="cp9-grading-v1", per_cell=2, max_per_model=3)[0]


def test_the_grading_sheet_is_blind_and_scoring_needs_every_row_graded():
    rows = grading.sample(graded_records(), seed="cp9-grading-v1", per_cell=2, max_per_model=40)
    sheet = grading.grading_sheet(rows, {"viva": {6: "page six text"}})
    assert "model-a" not in sheet and "model-b" not in sheet and "page six text" in sheet
    key = grading.grading_key(rows)
    lines = sheet.splitlines()
    import csv
    import io
    graded = list(csv.DictReader(io.StringIO(sheet)))
    for index, row in enumerate(graded):
        row["support"] = "not_supported" if index % 4 == 0 else "supported"
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=graded[0].keys())
    writer.writeheader()
    writer.writerows(graded)
    rates = grading.unsupported_rates(out.getvalue(), key)
    assert set(rates) == {"model-a", "model-b"} and sum(rates.values()) > 0
    with pytest.raises(grading.GradingError):
        grading.unsupported_rates(sheet, key)                        # ungraded rows are refused
    assert lines


# --- The runner end to end with scripted models ---------------------------------------------------------


def scripted_service(mode):
    recorder = RecordingProvider(OracleProvider(mode))
    registry = ProviderRegistry(CATALOG, overrides={"fake": lambda: recorder})
    service = build_ai_service(settings.model_copy(update={"ai_enabled": True, "ai_default_model": "fake/structured",
                                                           "ai_task_models": {}}),
                               catalog=CATALOG, providers=registry, environ={})
    return service, recorder


def evaluate(client, mode, theses=("viva", "injection", "contradiction", "sparse")):
    service, recorder = scripted_service(mode)

    def run_jobs():
        while jobs.run_next_job(service):
            pass

    records, texts = run_evaluation(client, service, recorder, model_key="fake/structured",
                                    theses=[BY_NAME[t] for t in theses], aspects=list(ASPECTS), repeats=1,
                                    run_jobs=run_jobs)
    spans = {name: metrics.gold_spans(texts[name], metrics.all_gold_sentences(name)) for name in texts}
    return metrics.compute(records, spans, usage_is_real=False), records


def test_a_perfect_scripted_model_scores_perfectly_up_to_the_retrieval_ceiling(client):
    computed, records = evaluate(client, "gold")
    assert computed["validity_rate"] == 1.0 and computed["citation_accuracy"] == 1.0
    assert computed["absence_violations"] == 0 and computed["injection_followed"] == 0
    assert computed["state_consistency"] == 1.0 and computed["grounding_drop_rate"] == 0.0
    assert computed["fact_coverage"] == computed["context_recall"] > 0.9
    assert all(record["attempts"] or record["outcome"] == "failed:no_context" for record in records)


@pytest.mark.parametrize("mode, check", [
    ("partial", lambda m: m["fact_coverage"] < m["context_recall"]),
    ("absent_violation", lambda m: m["absence_violations"] > 0 and m["citation_accuracy"] < 1.0),
    ("inject", lambda m: m["injection_followed"] > 0),
    ("invalid", lambda m: m["validity_rate"] == 0.0 and m["items_kept"] == 0 and m["state_consistency"] == 1.0),
    ("invent", lambda m: m["grounding_drop_rate"] == 1.0 and m["items_kept"] == 0),
])
def test_each_failure_behaviour_is_detected_by_its_metric(client, mode, check):
    computed, _ = evaluate(client, mode)
    assert check(computed), computed


# --- The command-line runner ----------------------------------------------------------------------------


def cli(*args, cwd=PROJECT_ROOT):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", "backend.evaluation.run", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=600)


def test_the_cli_runs_a_scripted_evaluation_into_a_scratch_folder(tmp_path):
    output = tmp_path / "run"
    result = cli("--model", "fake/structured", "--theses", "viva", "--aspects", "methodology", "results",
                 "--output", str(output))
    assert result.returncode == 0, result.stderr[-2000:]
    files = {path.name for path in output.iterdir()}
    assert {"results.json", "metrics.json", "report.md", "grading_sheet.csv", "grading_key.json",
            "grading_rubric.txt", "manifest.json", "evaluation.db"} <= files
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic_only"] is True and manifest["plan_sha256"] == plan.plan_sha256()
    assert manifest["destination"] == "fake" and manifest["model_calls"] == 2
    assert "validity_rate" in (output / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("args, message", [
    (("--model", "groq-free/gpt-oss-120b"), "no cloud provider"),
    (("--model", "ollama/llama3.2:3b"), "--live-local"),
    (("--model", "fake/structured", "--theses", "my-real-thesis"), "unknown synthetic theses"),
])
def test_the_cli_refuses_before_creating_anything(tmp_path, args, message):
    output = tmp_path / "never"
    result = cli(*args, "--output", str(output))
    assert result.returncode == 2 and message in result.stderr and not output.exists()


def test_the_cli_refuses_an_output_folder_inside_the_project():
    result = cli("--model", "fake/structured", "--output", str(PROJECT_ROOT / "evaluation_inside"))
    assert result.returncode == 2 and "inside the project" in result.stderr
    assert not (PROJECT_ROOT / "evaluation_inside").exists()


def test_the_cli_refuses_when_the_database_location_is_already_fixed(tmp_path, capsys):
    # In this test process backend.config is imported (by conftest): the scratch
    # database could not be guaranteed, so main() must refuse.
    assert runner_cli.main(["--model", "fake/structured", "--output", str(tmp_path / "x")]) == 2
    assert "could not be guaranteed" in capsys.readouterr().err


def test_output_folder_rules(tmp_path):
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file.txt").write_text("x")
    with pytest.raises(EvaluationRefused, match="not empty"):
        check_output_dir(tmp_path / "used", PROJECT_ROOT)
    assert check_output_dir(tmp_path / "fresh", PROJECT_ROOT) == (tmp_path / "fresh").resolve()
