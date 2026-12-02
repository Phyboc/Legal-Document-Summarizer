"""Rescore every stored evaluation output set with the current outcome harness.

Each file under ``artifacts/`` that holds a saved ``src.eval.evaluate`` run keeps
the generated Lawyer summaries, so the current detector and the
outcome-preservation definition can be applied without loading a model. This
scores every stored set on the same footing and writes one comparison table.

It also counts, over a whole split rather than the stored prefix, how many
reference summaries have an operative order - the scorable population the
presence/recall rates are computed on.

Usage (from legal-doc-intelligence/):

    python scripts/rescore_all_outcomes.py --output reports/outcome_rescored_all.json \
        --markdown reports/outcome_rescored_all.md

Nothing is regenerated and no model is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PKG_ROOT, _PKG_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_outcome_detector import audit_documents  # noqa: E402
from build_dataset import load_split, resolve_columns  # noqa: E402
from src.data.section_detector import is_disposition  # noqa: E402
from src.data.section_summary_alignment import summary_sentences  # noqa: E402
from src.eval.outcome_preservation import score_documents  # noqa: E402

# Every stored src.eval.evaluate output found in the repository. A file is
# scored per result (model) it contains.
STORED_RUNS = (
    "artifacts/eval/test100_e3.json",
    "artifacts/eval/test100_e1.json",
    "artifacts/eval/full_outcome_test.json",
    "artifacts/eval/quick_outcome.json",
)


def _reference_cache(split: str, limit: int, cache: dict) -> dict:
    if limit not in cache:
        dataset = load_split(split, limit=limit)
        _, summary_col, _ = resolve_columns(dataset)
        cache[limit] = {
            f"{split}_{index:05d}": row.get(summary_col) or ""
            for index, row in enumerate(dataset)
        }
    return cache[limit]


def score_run(path: Path, payload: dict, cache: dict) -> list[dict]:
    split = payload.get("split", "test")
    scores = []
    for result in payload["results"]:
        docs = result["per_document"]
        references = _reference_cache(split, len(docs), cache)
        predictions, refs, ids = [], [], []
        for doc in docs:
            doc_id = doc.get("doc_id")
            if doc_id not in references:
                continue
            predictions.append(doc.get("lawyer_summary") or "")
            refs.append(references[doc_id])
            ids.append(doc_id)
        scored = score_documents(predictions, refs, ids)
        digest = hashlib.sha1("\n".join(predictions).encode("utf-8")).hexdigest()[:12]
        scores.append({
            "source": str(path),
            "split": split,
            "model": result.get("model"),
            "documents_stored": len(docs),
            "documents_scored": scored["documents"],
            "documents_skipped": len(docs) - scored["documents"],
            "summary_digest": digest,
            **{k: v for k, v in scored.items() if k != "per_document"},
            "per_document": scored["per_document"],
        })
    return scores


def _same_model_runs(loaded) -> dict[str, list[tuple[str, dict]]]:
    by_model: dict[str, list[tuple[str, dict]]] = {}
    for path, payload in loaded:
        for result in payload["results"]:
            summaries = {
                doc["doc_id"]: doc.get("lawyer_summary") or ""
                for doc in result["per_document"]
            }
            by_model.setdefault(result.get("model"), []).append((str(path), summaries))
    return by_model


def prefix_relations(loaded) -> list[dict]:
    """Stored runs whose documents are a prefix of another, same model."""
    relations = []
    for model, entries in _same_model_runs(loaded).items():
        entries.sort(key=lambda item: len(item[1]))
        for index, (short_path, short) in enumerate(entries):
            for long_path, long in entries[index + 1:]:
                if len(short) < len(long) and all(
                    long.get(doc_id) == text for doc_id, text in short.items()
                ):
                    relations.append({
                        "model": model,
                        "prefix": short_path,
                        "of": long_path,
                        "documents": len(short),
                    })
    return relations


def snapshot_differences(loaded) -> list[dict]:
    """Same model and document count, different stored summaries."""
    differences = []
    for model, entries in _same_model_runs(loaded).items():
        for index, (path_a, docs_a) in enumerate(entries):
            for path_b, docs_b in entries[index + 1:]:
                if len(docs_a) != len(docs_b) or docs_a == docs_b or path_a == path_b:
                    continue
                changed = sum(
                    1 for doc_id, text in docs_a.items()
                    if docs_b.get(doc_id) != text
                )
                differences.append({
                    "model": model,
                    "a": path_a,
                    "b": path_b,
                    "documents": len(docs_a),
                    "differing": changed,
                })
    return differences


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def _table(rows: list[dict]) -> str:
    lines = [
        "| Stored set | Model | Docs | Scorable | Present | History-only | Dropped | Order recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{Path(row['source']).name}` | {row['model']} | "
            f"{row['documents_scored']}/{row['documents_stored']} | "
            f"{row['documents_with_operative_reference']} | "
            f"{_fmt(row['presence']['pct'])}% | "
            f"{_fmt(row['history_only']['pct'])}% | "
            f"{_fmt(row['dropped']['pct'])}% | "
            f"{_fmt(row['order_recall_pct'])}% |"
        )
    return "\n".join(lines)


def _markdown(report: dict) -> str:
    split = report["split"]
    whole = report["split_reference"]
    rows = report["runs"]
    lines = [
        "# Outcome preservation, rescored on every stored run",
        "",
        f"Scored {report['scored_at']} with the current `is_disposition` / "
        "`is_operative_order` rules and the outcome-preservation harness. "
        "No model ran; the stored Lawyer summaries were re-scored against the "
        "same references.",
        "",
        f"## Scorable population across the whole `{split}` split",
        "",
        f"- Documents: {whole['documents']}",
        f"- With an operative reference order: {whole['documents_with_operative_reference']} "
        f"({whole['documents_with_operative_pct']}% of the split)",
        f"- With any disposition sentence (including recited lower-court history): "
        f"{whole['documents_with_any_disposition']}",
        f"- With an independent audit cue but no operative sentence: "
        f"{whole['documents_with_cue_but_no_operative']}",
        "",
        "Only documents with an operative reference enter the presence/recall "
        "denominators, so a stored run's scorable count is the intersection of "
        "its prefix with that population; it is not the split total.",
        "",
        "## Comparison",
        "",
        _table(rows),
        "",
        "- **Present**: the summary states *this* court's order.",
        "- **History-only**: the summary only recites a lower-court order.",
        "- **Dropped**: the summary has neither.",
        "- **Order recall**: mean unigram recall of the reference's operative "
        "sentences, over scorable documents.",
        "- Docs is scored/stored; `documents_skipped` counts ids with no "
        "matching reference.",
        "",
    ]
    lines += ["### How to read this", ""]
    if report["prefix_relations"]:
        for relation in report["prefix_relations"]:
            lines.append(
                f"- `{Path(relation['prefix']).name}` is the first "
                f"{relation['documents']} documents of "
                f"`{Path(relation['of']).name}` for {relation['model']} "
                "(identical stored summaries), so it is a prefix view, not an "
                "independent run."
            )
    if report["snapshot_differences"]:
        for difference in report["snapshot_differences"]:
            lines.append(
                f"- The two {difference['model']} runs differ in "
                f"{difference['differing']} of {difference['documents']} stored "
                "summaries, so they are different generation snapshots, not a "
                "controlled ablation."
            )
    lines += [
        "- The 100-document runs have 11 scorable documents: one document moves "
        "presence by 9.09 points, so treat the ranking as indicative rather "
        "than significant. The 25-document run has 3 scorable documents.",
        "",
    ]
    lines += [
        "## Method notes",
        "",
        "- The comparison uses the current detector and the harness definition, "
        "so it is not comparable with the legacy `outcome_present` / "
        "`outcome_recall` figures recorded at evaluation time.",
        "- `artifacts/baselines/zero_shot.json` stores chunking inputs and "
        "reference summaries only, not generated summaries, so it cannot be "
        "rescored.",
        "- The decoding benchmark files (`artifacts/eval/decoding_*.json`) store "
        "timing runs, not evaluation outputs; they are not scored here.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path,
                        default=Path("reports/outcome_rescored_all.json"))
    parser.add_argument("--markdown", type=Path,
                        default=Path("reports/outcome_rescored_all.md"))
    args = parser.parse_args(argv)

    cache: dict = {}
    runs: list[dict] = []
    loaded = [(Path(path), json.loads(Path(path).read_text(encoding="utf-8")))
              for path in STORED_RUNS]
    for path, payload in loaded:
        runs.extend(score_run(path, payload, cache))

    whole_dataset = load_split(args.split)
    whole, _, _ = audit_documents(whole_dataset, args.split)
    _, summary_col, _ = resolve_columns(whole_dataset)
    docs_with_disposition = sum(
        1 for row in whole_dataset
        if any(is_disposition(s) for s in summary_sentences(row.get(summary_col) or ""))
    )
    split_reference = {
        "documents": whole["documents"],
        "documents_with_operative_reference": whole["documents_with_operative_reference"],
        "documents_with_operative_pct": round(
            100 * whole["documents_with_operative_reference"] / whole["documents"], 2
        ),
        "documents_with_any_disposition": docs_with_disposition,
        "documents_with_cue_but_no_operative": whole["documents_with_cue_but_no_operative"],
    }

    report = {
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "split_reference": split_reference,
        "runs": runs,
        "prefix_relations": prefix_relations(loaded),
        "snapshot_differences": snapshot_differences(loaded),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.markdown.write_text(_markdown(report), encoding="utf-8")

    print(_table(runs))
    print(
        f"\n{args.split}: {whole['documents']} documents, "
        f"{whole['documents_with_operative_reference']} with an operative reference "
        f"({split_reference['documents_with_operative_pct']}%)\n"
        f"Wrote {args.output} and {args.markdown}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
