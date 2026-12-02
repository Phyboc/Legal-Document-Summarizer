"""Tests for the outcome-preservation harness (src/eval/outcome_preservation.py).

The harness must separate this court's operative order from a recital of a lower
court's order, so a summary that only says "the High Court dismissed the petition"
is not scored as having preserved the outcome. Everything here is text-only: no
model, dataset or tokenizer is loaded.

Run:  python -m pytest tests/test_outcome_harness.py -q
"""
import json
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.eval.evaluate import outcome_scores
from src.eval.outcome_preservation import classify_summary, main, score_document, score_documents

ORDER = "The appeal is allowed. The impugned judgment is set aside."
HISTORY = "The High Court dismissed the petition by its judgment dated 12 May 2019."


def test_operative_reference_and_prediction():
    row = score_document(ORDER, ORDER, "test_00000")
    assert row["reference_status"] == "operative"
    assert row["prediction_status"] == "operative"
    assert row["presence"] is True
    assert row["recall"] == 1.0


def test_history_only_prediction_is_not_presence():
    row = score_document(HISTORY, ORDER, "test_00001")
    assert row["prediction_status"] == "history_only"
    assert row["presence"] is False
    assert row["any_disposition_present"] is True
    assert row["recall"] == 0.0


def test_missing_disposition():
    row = score_document("The parties argued at length about the evidence.", ORDER, "test_00002")
    assert row["prediction_status"] == "none"
    assert row["presence"] is False
    assert row["any_disposition_present"] is False
    assert row["recall"] == 0.0


def test_reference_without_operative_order_is_excluded():
    ref = HISTORY
    row = score_document(ORDER, ref, "test_00003")
    assert row["reference_status"] == "lower_court_only"
    assert row["recall"] is None

    summary = score_documents([ORDER], [ref], ["test_00003"])
    assert summary["documents"] == 1
    assert summary["documents_with_operative_reference"] == 0
    assert summary["presence"] == {"count": 0, "pct": None}
    assert summary["order_recall_pct"] is None


def test_aggregate_denominators_and_dropped_ids():
    predictions = [ORDER, HISTORY, "No order stated at all.", ORDER]
    references = [ORDER, ORDER, ORDER, HISTORY]
    summary = score_documents(predictions, references,
                              ["test_00000", "test_00001", "test_00002", "test_00003"])

    assert summary["documents_with_operative_reference"] == 3
    assert summary["presence"] == {"count": 1, "pct": 33.33}
    assert summary["history_only"] == {"count": 1, "pct": 33.33}
    assert summary["dropped"]["count"] == 1
    assert summary["dropped"]["doc_ids"] == ["test_00002"]
    assert summary["confusion"]["operative"] == {"operative": 1, "history_only": 1, "none": 1}
    assert summary["confusion"]["lower_court_only"] == {"operative": 1, "history_only": 0, "none": 0}


def test_presence_matches_legacy_presence_by_construction():
    predictions = [ORDER, "Nothing relevant."]
    references = [ORDER, ORDER]
    harness = score_documents(predictions, references)
    legacy = outcome_scores(predictions, references)
    assert [row["presence"] for row in harness["per_document"]] == [
        bool(score["present"]) for score in legacy
    ]


def test_filing_sentence_is_not_history():
    # A past-tense sentence that names a court is not a disposition recital.
    classified = classify_summary("The suit was filed before the trial court in 1990.")
    assert classified["status"] == "none"
    assert classified["history_sentences"] == 0


def test_classify_summary_counts_both_kinds():
    classified = classify_summary("The appeal is allowed. " + HISTORY)
    assert classified["operative_sentences"] == 1
    assert classified["history_sentences"] == 1
    assert classified["status"] == "operative"
    assert classify_summary(HISTORY)["status"] == "history_only"


def test_evaluate_records_the_breakdown_additively(monkeypatch):
    # evaluate.py must keep its existing scores and add the harness breakdown.
    from src.eval import evaluate
    from src.model import summarizer as summarizer_module

    class _Dummy:
        is_finetuned = False

    monkeypatch.setattr(summarizer_module, "get_summarizer", lambda name: _Dummy())
    monkeypatch.setattr(evaluate, "process_document", lambda text, model_name: {
        "n_chunks": 1,
        "sections_detected": ["judgement"],
        "chunk_summaries": [ORDER],
        "lawyer_mode": {"sections": [{"text": ORDER}]},
    })
    monkeypatch.setattr(evaluate, "aggregate_document", lambda chunks: " ".join(chunks))

    run = evaluate.evaluate_model(
        "dummy", [{"doc_id": "test_00000", "text": "facts", "summary": ORDER}], False
    )
    scores = run["scores"]["lawyer"]
    assert "outcome_present" in scores and "outcome_recall" in scores
    assert scores["outcome_breakdown"]["documents_with_operative_reference"] == 1
    assert scores["outcome_breakdown"]["presence_pct"] == 100.0
    assert scores["outcome_breakdown"]["dropped_pct"] == 0.0
    assert run["per_document"][0]["lawyer_outcome"]["status"] == "operative"


def test_cli_pairs_round_trip(tmp_path):
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({
        "model": "model-a",
        "predictions": [ORDER, "No order stated at all."],
        "references": [ORDER, ORDER],
        "doc_ids": ["test_00000", "test_00001"],
    }), encoding="utf-8")
    output = tmp_path / "out" / "scores.json"

    assert main(["--pairs", str(pairs), "--label", "unit", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["label"] == "unit"
    assert report["models"][0]["model"] == "model-a"
    assert report["models"][0]["dropped"]["doc_ids"] == ["test_00001"]
    assert report["models"][0]["presence"]["pct"] == 50.0
