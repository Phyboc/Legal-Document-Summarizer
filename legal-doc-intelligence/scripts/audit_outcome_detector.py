"""Audit the outcome detector against reference summaries, split by split.

The detector was tightened on a hand-read sample of ``test[:100]``. This audit
runs the same question over another split (``validation`` by default) with no
model, and reports the two errors that matter separately:

* **False positives** - sentences ``is_disposition`` flags that the independent
  audit-side cues do not support (statutory text, reasoning, reported facts).
* **False negatives on references** - documents whose reference summary states
  a final order under the audit-side cues, but where ``is_operative_order``
  finds no operative sentence. Such a document silently drops out of the
  presence/recall denominators, so a missed order is invisible rather than
  scored as a failure.

A third list records sentences the cues and the detector both accept that
``is_lower_court_history`` sends to history - correct when the sentence recites
a lower court, a false negative when it is this court's own order.

The audit-side cues come from ``scripts/audit_outcome_survival.py`` on purpose:
grading the detector with the detector's own patterns would hide its misses.
Both sides are heuristics, so every list written here is a review queue, not a
score.

Usage (from legal-doc-intelligence/):

    python scripts/audit_outcome_detector.py --split validation --label dev \
        --output_dir reports/outcome_audit/dev

Writes ``detector_audit.json``, ``flagged_sentences.csv`` (false-positive and
false-negative candidates, one row per sentence) and ``reference_misses.csv``
(one row per document whose reference has a cue but no operative sentence).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_outcome_survival import is_outcome_cue  # noqa: E402
from build_dataset import OFFICIAL_SPLITS, load_split, resolve_columns  # noqa: E402
from src.data.section_detector import (  # noqa: E402
    is_disposition,
    is_lower_court_history,
    is_operative_order,
)
from src.data.section_summary_alignment import summary_sentences  # noqa: E402


def audit_documents(dataset, split: str) -> tuple[dict, list[dict], list[dict]]:
    """Return ``(summary, sentence_rows, reference_miss_rows)`` for a split."""
    _, summary_col, _ = resolve_columns(dataset)

    sentence_rows: list[dict] = []
    reference_misses: list[dict] = []
    docs_with_cue = 0
    docs_with_operative = 0

    for index, row in enumerate(dataset):
        doc_id = f"{split}_{index:05d}"
        sentences = summary_sentences(row.get(summary_col) or "")
        if not sentences:
            continue

        rows = []
        for sentence in sentences:
            disposition = is_disposition(sentence)
            rows.append({
                "doc_id": doc_id,
                "sentence": sentence,
                "audit_cue": is_outcome_cue(sentence),
                "disposition": disposition,
                "operative": is_operative_order(sentence),
                "history": disposition and is_lower_court_history(sentence),
            })

        has_cue = any(r["audit_cue"] for r in rows)
        has_operative = any(r["operative"] for r in rows)
        if has_cue:
            docs_with_cue += 1
        if has_operative:
            docs_with_operative += 1
        if has_cue and not has_operative:
            reference_misses.append({
                "doc_id": doc_id,
                "reference": row.get(summary_col) or "",
                "sentences": [r for r in rows if r["audit_cue"]],
            })
        sentence_rows.extend(rows)

    false_positives = [
        r for r in sentence_rows if r["disposition"] and not r["audit_cue"]
    ]
    cue_misses = [
        r for r in sentence_rows if r["audit_cue"] and not r["disposition"]
    ]
    history_routings = [
        r for r in sentence_rows
        if r["audit_cue"] and r["disposition"] and r["history"]
    ]

    def pct(n: int, d: int) -> float | None:
        return round(100 * n / d, 2) if d else None

    counts = Counter(r["doc_id"] for r in reference_misses)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "documents": len(dataset),
        "documents_with_reference_cue": docs_with_cue,
        "documents_with_operative_reference": docs_with_operative,
        "documents_with_cue_but_no_operative": len(reference_misses),
        "documents_with_cue_but_no_operative_pct_of_cue_docs": pct(
            len(reference_misses), docs_with_cue
        ),
        "sentences_total": len(sentence_rows),
        "sentences_flagged_disposition": sum(1 for r in sentence_rows if r["disposition"]),
        "sentences_flagged_operative": sum(1 for r in sentence_rows if r["operative"]),
        "false_positive_candidates": len(false_positives),
        "false_positive_pct_of_flags": pct(
            len(false_positives), sum(1 for r in sentence_rows if r["disposition"])
        ),
        "cue_sentences_missed_by_disposition": len(cue_misses),
        "cue_sentences_routed_to_history": len(history_routings),
        "reference_miss_doc_ids": list(counts),
        "definition": (
            "false positive = is_disposition true and the independent audit cue "
            "false; reference miss = a document whose reference has an audit cue "
            "sentence but no is_operative_order sentence, so it is excluded from "
            "the presence/recall denominators"
        ),
    }
    return summary, sentence_rows, reference_misses


_SENTENCE_FIELDS = [
    "doc_id", "category", "audit_cue", "disposition", "operative", "history",
    "sentence",
]


def write_outputs(
    output_dir: Path,
    label: str,
    summary: dict,
    sentence_rows: list[dict],
    reference_misses: list[dict],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "detector_audit.json").write_text(
        json.dumps({"label": label, **summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    categories = []
    for row in sentence_rows:
        if row["disposition"] and not row["audit_cue"]:
            categories.append(("false_positive_candidate", row))
        elif row["audit_cue"] and not row["disposition"]:
            categories.append(("cue_missed_by_disposition", row))
        elif row["audit_cue"] and row["disposition"] and row["history"]:
            categories.append(("cue_routed_to_history", row))
    with (output_dir / "flagged_sentences.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=_SENTENCE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for category, row in categories:
            writer.writerow({**row, "category": category})

    with (output_dir / "reference_misses.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["doc_id", "cued_sentences", "reference"]
        )
        writer.writeheader()
        for row in reference_misses:
            writer.writerow({
                "doc_id": row["doc_id"],
                "cued_sentences": " | ".join(r["sentence"] for r in row["sentences"]),
                "reference": row["reference"],
            })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", default="validation", choices=OFFICIAL_SPLITS)
    parser.add_argument("--limit", type=int, default=None,
                        help="First N documents of the split (default: all).")
    parser.add_argument("--label", default="audit")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = load_split(args.split, limit=args.limit)
    summary, sentence_rows, reference_misses = audit_documents(dataset, args.split)
    write_outputs(Path(args.output_dir), args.label, summary, sentence_rows, reference_misses)
    print(json.dumps({
        k: summary[k] for k in (
            "documents", "documents_with_reference_cue",
            "documents_with_operative_reference",
            "documents_with_cue_but_no_operative",
            "sentences_flagged_disposition", "false_positive_candidates",
            "false_positive_pct_of_flags", "cue_sentences_missed_by_disposition",
            "cue_sentences_routed_to_history",
        )
    }, indent=2))
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
