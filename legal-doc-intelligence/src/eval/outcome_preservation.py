"""Outcome-preservation harness: did the summary keep *this* court's order?

``src.eval.evaluate.outcome_scores`` answers one question per document: does the
prediction contain any disposition sentence, and how much of the reference's
disposition wording does it recall? That is enough to expose the product gap, but
it cannot say *why* a summary "has an outcome" - a recital of what the trial court
did counts the same as this court's own operative order. That is exactly the
distinction the data fix (``is_operative_order`` vs ``is_lower_court_history``)
introduced, so the eval metric needs it too.

For each prediction/reference pair this reports:

    ``reference_status``   operative | lower_court_only | no_disposition
    ``prediction_status``  operative | history_only | none
    ``presence``           the prediction states *this* court's order
    ``recall``             token recall of the reference's operative sentences
                           against the prediction's operative sentences

'history_only' is the failure the old metric scored as a success: the summary
recites "the High Court dismissed the petition" and never says what happened in
this judgment. Both directions are reported (dropped orders and spurious ones),
and documents whose reference has no operative sentence are excluded from the
presence/recall denominators rather than counted as failures.

Scores are model-free - they take text - so one definition covers a fresh
generation run, a saved eval artifact, and a dataset audit.

Usage (from legal-doc-intelligence/), scoring a saved ``src.eval.evaluate`` run:

    python -m src.eval.outcome_preservation --eval artifacts/eval/abc_v2.json \\
        --split test --scope lawyer --label v2 \\
        --output reports/outcome_eval/v2_outcome_preservation.json

Or a predictions/references file (JSON: ``{"predictions": [...], ``references``: [...]}``
with optional ``doc_ids``), which needs no dataset or model:

    python -m src.eval.outcome_preservation --pairs preds.json --output out.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]
for _p in (_PKG_ROOT, _PKG_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.data.section_detector import (  # noqa: E402
    is_disposition,
    is_lower_court_history,
    is_operative_order,
)
from src.data.section_summary_alignment import summary_sentences  # noqa: E402

# Same token definition as src.eval.evaluate.outcome_scores, so recall numbers
# from the two are comparable.
_WORD = re.compile(r"[a-z]{3,}")

STATUS_ORDER = ("operative", "history_only", "none")
REFERENCE_STATUS_ORDER = ("operative", "lower_court_only", "no_disposition")


def classify_summary(text: str) -> dict:
    """Split a summary's disposition sentences into operative vs history."""
    operative: list[str] = []
    history: list[str] = []
    for sentence in summary_sentences(text or ""):
        if is_operative_order(sentence):
            operative.append(sentence)
        elif is_lower_court_history(sentence):
            # ``is_lower_court_history`` requires a court-action verb, so this
            # excludes factual past-tense sentences that merely name a court.
            history.append(sentence)
    if operative:
        status = "operative"
    elif history:
        status = "history_only"
    else:
        status = "none"
    return {
        "status": status,
        "operative": operative,
        "history": history,
        "operative_sentences": len(operative),
        "history_sentences": len(history),
        "operative_text": " ".join(operative),
        "history_text": " ".join(history),
    }


def _reference_status(ref: dict) -> str:
    if ref["operative"]:
        return "operative"
    if ref["history"]:
        return "lower_court_only"
    return "no_disposition"


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def score_document(prediction: str, reference: str, doc_id: str | None = None) -> dict:
    """Outcome-preservation signals for one document."""
    pred = classify_summary(prediction)
    ref = classify_summary(reference)
    ref_tokens = _tokens(ref["operative_text"])
    pred_tokens = _tokens(pred["operative_text"])
    recall = len(ref_tokens & pred_tokens) / len(ref_tokens) if ref_tokens else None
    return {
        "doc_id": doc_id,
        "reference_status": _reference_status(ref),
        "prediction_status": pred["status"],
        "presence": pred["status"] == "operative",
        "any_disposition_present": pred["status"] != "none",
        "recall": None if recall is None else round(recall, 4),
        "reference_operative_sentences": ref["operative_sentences"],
        "reference_history_sentences": ref["history_sentences"],
        "prediction_operative_sentences": pred["operative_sentences"],
        "prediction_history_sentences": pred["history_sentences"],
    }


def _pct(count: int, total: int) -> float | None:
    return round(100 * count / total, 2) if total else None


def _mean(values: list[float]) -> float | None:
    return round(100 * sum(values) / len(values), 2) if values else None


def score_documents(
    predictions: list[str],
    references: list[str],
    doc_ids: list[str] | None = None,
) -> dict:
    """Score a run, with counts, both failure directions and per-document rows."""
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions vs {len(references)} references")
    if doc_ids is not None and len(doc_ids) != len(references):
        raise ValueError(f"{len(doc_ids)} doc_ids vs {len(references)} references")

    rows = [
        score_document(pred, ref, doc_id=(doc_ids[i] if doc_ids else None))
        for i, (pred, ref) in enumerate(zip(predictions, references))
    ]

    reference_counts = {status: 0 for status in REFERENCE_STATUS_ORDER}
    prediction_counts = {status: 0 for status in STATUS_ORDER}
    confusion = {ref_status: {pred_status: 0 for pred_status in STATUS_ORDER}
                 for ref_status in REFERENCE_STATUS_ORDER}
    for row in rows:
        reference_counts[row["reference_status"]] += 1
        prediction_counts[row["prediction_status"]] += 1
        confusion[row["reference_status"]][row["prediction_status"]] += 1

    scorable = [row for row in rows if row["reference_status"] == "operative"]
    present = [row for row in scorable if row["presence"]]
    history_only = [row for row in scorable if row["prediction_status"] == "history_only"]
    dropped = [row for row in scorable if row["prediction_status"] == "none"]
    recalls = [row["recall"] for row in scorable if row["recall"] is not None]

    return {
        "documents": len(rows),
        "documents_with_operative_reference": len(scorable),
        "reference_status_counts": reference_counts,
        "prediction_status_counts": prediction_counts,
        "confusion": confusion,
        "presence": {"count": len(present), "pct": _pct(len(present), len(scorable))},
        "history_only": {"count": len(history_only), "pct": _pct(len(history_only), len(scorable))},
        "dropped": {
            "count": len(dropped),
            "pct": _pct(len(dropped), len(scorable)),
            "doc_ids": [row["doc_id"] for row in dropped],
        },
        "order_recall_pct": _mean(recalls),
        "definition": (
            "presence = prediction contains a sentence matched by is_operative_order "
            "(is_disposition and not is_lower_court_history); recall = mean unigram recall "
            "of the reference's operative sentences against the prediction's operative "
            "sentences, over documents whose reference has an operative sentence. "
            "history_only = the prediction only recites a lower court's order."
        ),
        "per_document": rows,
    }


def score_eval_run(eval_path: Path, scope: str, split: str, label: str) -> dict:
    """Score every model in a saved ``src.eval.evaluate`` run against fresh references."""
    run = json.loads(eval_path.read_text(encoding="utf-8"))
    results = run["results"]
    # Models in one run are normally scored on the same documents, but take the
    # longest so a shorter result list cannot silently truncate the references.
    length = max((len(result["per_document"]) for result in results), default=0)

    from build_dataset import load_split, resolve_columns

    dataset = load_split(split, limit=length)
    _, summary_col, _ = resolve_columns(dataset)
    references = {
        f"{split}_{index:05d}": row.get(summary_col) or ""
        for index, row in enumerate(dataset)
    }

    summary_key = f"{scope}_summary"
    models = []
    for result in results:
        pairs = []
        skipped = 0
        for doc in result["per_document"]:
            doc_id = doc.get("doc_id")
            if doc_id not in references:
                skipped += 1
                continue
            if summary_key not in doc:
                raise KeyError(
                    f"{doc_id} has no stored '{summary_key}' - the run did not save it "
                    f"(only 'lawyer_summary' is stored by default)"
                )
            pairs.append((doc_id, doc[summary_key], references[doc_id]))
        scored = score_documents(
            [p[1] for p in pairs], [p[2] for p in pairs], [p[0] for p in pairs]
        )
        models.append({
            "model": result.get("model"),
            "scope": scope,
            "documents_skipped": skipped,
            **scored,
        })

    return {
        "label": label,
        "source_run": str(eval_path),
        "split": split,
        "scope": scope,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": models,
    }


def score_pairs_file(pairs_path: Path, label: str) -> dict:
    payload = json.loads(pairs_path.read_text(encoding="utf-8"))
    scored = score_documents(
        payload["predictions"], payload["references"], payload.get("doc_ids")
    )
    return {
        "label": label,
        "source_run": str(pairs_path),
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": [{"model": payload.get("model"), "scope": payload.get("scope", "lawyer"), **scored}],
    }


def _print_summary(report: dict) -> None:
    for model in report["models"]:
        scorable = model["documents_with_operative_reference"]
        print(
            f"  {str(model['model']):<40} docs={model['documents']} "
            f"scorable={scorable} present={model['presence']['pct']}% "
            f"history_only={model['history_only']['pct']}% "
            f"dropped_pct={model['dropped']['pct']}% recall={model['order_recall_pct']}%"
        )
        if model["dropped"]["doc_ids"]:
            print(f"    dropped: {', '.join(str(d) for d in model['dropped']['doc_ids'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline outcome-preservation scores for a saved run or a predictions/references file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--eval", type=Path, help="A saved src.eval.evaluate output JSON")
    source.add_argument("--pairs", type=Path,
                        help="JSON with 'predictions' and 'references' (and optional 'doc_ids')")
    parser.add_argument("--scope", default="lawyer", choices=("lawyer", "full"))
    parser.add_argument("--split", default="test", help="Split the --eval run was scored on")
    parser.add_argument("--label", default="outcome_preservation")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    if args.eval:
        report = score_eval_run(args.eval, args.scope, args.split, args.label)
    else:
        report = score_pairs_file(args.pairs, args.label)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(report)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
