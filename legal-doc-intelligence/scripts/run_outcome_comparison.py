"""Run the model comparison on the scorable documents, with pinned settings.

The outcome metric only applies to documents whose reference summary states *this*
court's operative order. That is a property of the reference, not of any model,
so generating summaries for the other ~877 test documents buys nothing for this
comparison. This script:

  subset   writes the frozen set of scorable test documents (ids + references,
           with digests) that every run must use
  run      generates Lawyer-mode summaries for each model on that subset, records
           the exact settings (beams, token budgets, input length, detector
           version, code commit, model revision, library and GPU versions) inside
           the output file, and scores it
  report   bootstraps confidence intervals over the documents, runs paired tests
           between models (exact McNemar for presence, sign test for recall),
           applies Holm correction, and writes the comparison table

Subcommands are separate so a 12-hour GPU session can be resumed.

Usage (from legal-doc-intelligence/):

    python scripts/freeze_outcome_detector.py --version outcome-detector-v1
    python scripts/run_outcome_comparison.py subset
    python scripts/run_outcome_comparison.py run --models facebook/bart-base \\
        fakechamp24/legallens-bart-base fakechamp24/legallens-bart-base-e3-outcome
    python scripts/run_outcome_comparison.py report

Pairwise p-values assume the documents are independent draws; they are not
(judgments cluster by court and era), so treat them as a screen, not proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PKG_ROOT, _PKG_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.data.section_summary_alignment import summary_sentences  # noqa: E402
from src.eval.outcome_preservation import (  # noqa: E402
    classify_summary,
    score_documents,
)

logger = logging.getLogger("outcome_comparison")

SUBSET_PATH = _PKG_ROOT / "artifacts" / "outcome_comparison" / "scorable_test.json"
RUNS_DIR = _PKG_ROOT / "artifacts" / "outcome_comparison" / "runs"
REPORT_JSON = _PKG_ROOT / "reports" / "outcome_comparison.json"
REPORT_MD = _PKG_ROOT / "reports" / "outcome_comparison.md"

SEED = 20261202
BOOTSTRAP_DRAWS = 5000

DEFAULT_MODELS = (
    "facebook/bart-base",
    "fakechamp24/legallens-bart-base",              # 3-epoch fine-tune per its model card
    "fakechamp24/legallens-bart-base-e3-outcome",
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model).strip("_")


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=_PKG_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=_PKG_ROOT,
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


def _model_revision(model: str) -> str | None:
    """Pin a Hub model to an exact commit; local checkpoint paths have none."""
    if Path(model).exists():
        return None
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model).sha
    except Exception as exc:
        logger.warning("Could not resolve a Hub revision for %s: %s", model, exc)
        return None


def _freeze() -> dict:
    from freeze_outcome_detector import load_freeze
    return load_freeze()


def generation_settings() -> dict:
    """Everything that can change a generated summary, read from the code itself."""
    import config
    from src.model.summarizer import GENERATION_PROFILES

    try:
        import torch
        torch_version = torch.__version__
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency of the pipeline
        torch_version, device = None, None
    try:
        import transformers
        transformers_version = transformers.__version__
    except Exception:  # pragma: no cover
        transformers_version = None

    return {
        "num_beams": config.NUM_BEAMS,
        "no_repeat_ngram_size": config.NO_REPEAT_NGRAM_SIZE,
        "length_penalty": config.GENERATION_LENGTH_PENALTY,
        "early_stopping": config.GENERATION_EARLY_STOPPING,
        "max_input_length": config.MAX_INPUT_LENGTH,
        "max_target_length": config.MAX_TARGET_LENGTH,
        "min_new_tokens_by_section": {
            k: v["min_new_tokens"] for k, v in GENERATION_PROFILES.items()
        },
        "max_new_tokens_by_section": {
            k: v["max_new_tokens"] for k, v in GENERATION_PROFILES.items()
        },
        "profiles_sha256": _sha256_text(
            json.dumps(GENERATION_PROFILES, sort_keys=True)
        )[:16],
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "max_chunks_per_doc": config.MAX_CHUNKS_PER_DOC,
        "seed": SEED,
        "torch": torch_version,
        "transformers": transformers_version,
        "device": device,
        "python": platform.python_version(),
    }


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _test_documents(split: str = "test") -> list[dict]:
    from src.eval.evaluate import load_test_docs
    return load_test_docs(split, None)


# --------------------------------------------------------------------------- #
# subset
# --------------------------------------------------------------------------- #

def build_subset(split: str = "test") -> dict:
    frozen = _freeze()
    docs = _test_documents(split)
    scorable = []
    for doc in docs:
        if classify_summary(doc["summary"])["status"] != "operative":
            continue
        scorable.append({
            "doc_id": doc["doc_id"],
            "reference": doc["summary"],
            "reference_sha256": _sha256_text(doc["summary"]),
        })

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "selection": (
            "reference summary contains at least one sentence matched by "
            "is_operative_order (this court's order, not a recited lower-court order)"
        ),
        "documents_in_split": len(docs),
        "documents_selected": len(scorable),
        "detector": {
            "version": frozen["version"],
            "detector_version": frozen["detector_version"],
            "files": frozen["files"],
        },
        "documents": scorable,
    }
    _atomic_write(SUBSET_PATH, payload)
    print(
        f"{len(scorable)} of {len(docs)} {split} documents are scorable "
        f"({100 * len(scorable) / len(docs):.2f}%) -> {SUBSET_PATH}"
    )
    return payload


def load_subset() -> dict:
    if not SUBSET_PATH.exists():
        raise SystemExit(
            f"No comparison subset at {SUBSET_PATH}. Build it first:\n"
            "    python scripts/run_outcome_comparison.py subset"
        )
    payload = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
    frozen = _freeze()
    if payload["detector"]["detector_version"] != frozen["detector_version"]:
        raise SystemExit(
            "The comparison subset was built with a different detector "
            f"({payload['detector']['version']} vs {frozen['version']}).\n"
            "Rebuild it with the frozen detector before running any model:\n"
            "    python scripts/run_outcome_comparison.py subset"
        )
    return payload


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #

def run_model(model: str, *, limit: int | None = None, overwrite: bool = False,
              split: str = "test") -> dict:
    subset = load_subset()
    out_path = RUNS_DIR / f"{_slug(model)}.json"
    if out_path.exists() and not overwrite:
        print(f"skip {model}: {out_path.name} exists (use --overwrite to replace)")
        return json.loads(out_path.read_text(encoding="utf-8"))

    docs = {doc["doc_id"]: doc for doc in _test_documents(split)}
    selected = subset["documents"][:limit] if limit else subset["documents"]

    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.use_deterministic_algorithms(True, warn_only=True)

    from src.eval.evaluate import lawyer_body
    from src.pipeline import process_document

    settings = generation_settings()
    revision = _model_revision(model)
    per_document = []
    started = time.time()

    for index, entry in enumerate(selected, 1):
        source = docs.get(entry["doc_id"])
        if source is None:
            raise SystemExit(
                f"{entry['doc_id']} is not in the {split} split - the dataset "
                "changed under the frozen subset"
            )
        doc_started = time.time()
        result = process_document(source["text"], model_name=model)
        summary = lawyer_body(result)
        per_document.append({
            "doc_id": entry["doc_id"],
            "lawyer_summary": summary,
            "reference_sha256": entry["reference_sha256"],
            "n_chunks": result["n_chunks"],
            "lawyer_words": len(summary.split()),
            "seconds": round(time.time() - doc_started, 2),
        })
        logger.info("[%s] %d/%d %s (%d chunks, %.1fs)", model, index, len(selected),
                    entry["doc_id"], result["n_chunks"], time.time() - doc_started)

    scored = score_documents(
        [doc["lawyer_summary"] for doc in per_document],
        [entry["reference"] for entry in selected],
        [doc["doc_id"] for doc in per_document],
    )

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "model_revision": revision,
        "split": split,
        "documents": len(per_document),
        "subset_sha256": _sha256_text(json.dumps(
            [d["doc_id"] + d["reference_sha256"] for d in selected])),
        "detector_version": subset["detector"]["detector_version"],
        "detector_tag": subset["detector"]["version"],
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "settings": settings,
        "seconds_total": round(time.time() - started, 1),
        "scores": {k: v for k, v in scored.items() if k != "per_document"},
        "per_document": per_document,
    }
    _atomic_write(out_path, payload)
    print(
        f"{model}: {len(per_document)} docs, present={scored['presence']['pct']}% "
        f"({scored['presence']['count']}/{scored['documents_with_operative_reference']}), "
        f"recall={scored['order_recall_pct']}% -> {out_path.name}"
    )
    return payload


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: list[float], *, draws: int = BOOTSTRAP_DRAWS,
                 seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean, in percentage points."""
    k = len(values)
    if k == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        total = 0.0
        for _ in range(k):
            total += values[rng.randrange(k)]
        means.append(total / k)
    means.sort()
    lo = means[int(0.025 * draws)]
    hi = means[min(draws - 1, int(0.975 * draws))]
    return (round(100 * lo, 2), round(100 * hi, 2))


def paired_bootstrap_ci(a: list[float], b: list[float], *,
                        draws: int = BOOTSTRAP_DRAWS,
                        seed: int = SEED) -> tuple[float, float]:
    """95% CI of the paired mean difference (a - b), resampling documents."""
    if len(a) != len(b):
        raise ValueError(f"paired bootstrap needs equal lengths: {len(a)} vs {len(b)}")
    k = len(a)
    if k == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    means = []
    for _ in range(draws):
        total = 0.0
        for _ in range(k):
            total += diffs[rng.randrange(k)]
        means.append(total / k)
    means.sort()
    lo = means[int(0.025 * draws)]
    hi = means[min(draws - 1, int(0.975 * draws))]
    return (round(100 * lo, 2), round(100 * hi, 2))


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test at p=0.5 (McNemar / sign test)."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-12)))


def mcnemar(present_a: list[bool], present_b: list[bool]) -> dict:
    """Paired test on presence: discordant pairs only."""
    b = sum(1 for a, bb in zip(present_a, present_b) if a and not bb)
    c = sum(1 for a, bb in zip(present_a, present_b) if bb and not a)
    return {
        "a_only": b,
        "b_only": c,
        "discordant": b + c,
        "p_value": round(_binom_two_sided(b, b + c), 6),
    }


def sign_test(recall_a: list[float], recall_b: list[float]) -> dict:
    """Paired test on order recall: how often one model recalls more than the other."""
    a_wins = b_wins = ties = 0
    for a, b in zip(recall_a, recall_b):
        if abs(a - b) < 1e-9:
            ties += 1
        elif a > b:
            a_wins += 1
        else:
            b_wins += 1
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "p_value": round(_binom_two_sided(a_wins, a_wins + b_wins), 6),
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjustment; input order is preserved."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = round(running, 6)
    return adjusted


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["source_file"] = str(path)
        runs.append(run)
    return runs


def analyse(runs: list[dict], subset: dict) -> dict:
    if not runs:
        raise SystemExit(f"No run files in {RUNS_DIR}. Run the models first.")

    subset_ids = [doc["doc_id"] for doc in subset["documents"]]
    detector_versions = {run["detector_version"] for run in runs}
    if len(detector_versions) > 1:
        raise SystemExit(
            "Runs used different detector versions: " + ", ".join(sorted(detector_versions))
        )

    models = []
    for run in runs:
        by_id = {doc["doc_id"]: doc for doc in run["per_document"]}
        missing = [doc_id for doc_id in subset_ids if doc_id not in by_id]
        if missing:
            raise SystemExit(
                f"{run['model']} is missing {len(missing)} subset documents "
                f"(first: {missing[0]}); regenerate the run on the frozen subset."
            )
        docs = [by_id[doc_id] for doc_id in subset_ids]
        scored = score_documents(
            [doc["lawyer_summary"] for doc in docs],
            [doc["reference"] for doc in subset["documents"]],
            subset_ids,
        )
        rows = scored["per_document"]
        presence = [1.0 if row["presence"] else 0.0 for row in rows]
        history = [1.0 if row["prediction_status"] == "history_only" else 0.0 for row in rows]
        dropped = [1.0 if row["prediction_status"] == "none" else 0.0 for row in rows]
        recall = [float(row["recall"] or 0.0) for row in rows]
        models.append({
            "model": run["model"],
            "source_file": run["source_file"],
            "created_at": run.get("created_at"),
            "model_revision": run.get("model_revision"),
            "documents": len(rows),
            "scorable": scored["documents_with_operative_reference"],
            "presence_pct": round(100 * _mean(presence), 2),
            "presence_ci": bootstrap_ci(presence),
            "history_only_pct": round(100 * _mean(history), 2),
            "dropped_pct": round(100 * _mean(dropped), 2),
            "recall_pct": round(100 * _mean(recall), 2),
            "recall_ci": bootstrap_ci(recall),
            "presence": presence,
            "recall": recall,
            "settings": run.get("settings"),
            "git_commit": run.get("git_commit"),
        })

    pairs = []
    for i, left in enumerate(models):
        for right in models[i + 1:]:
            diff = [a - b for a, b in zip(left["presence"], right["presence"])]
            pairs.append({
                "a": left["model"],
                "b": right["model"],
                "presence_diff_pp": round(100 * _mean(diff), 2),
                "presence_diff_ci": paired_bootstrap_ci(left["presence"], right["presence"]),
                "mcnemar": mcnemar([bool(x) for x in left["presence"]],
                                   [bool(x) for x in right["presence"]]),
                "recall_diff_pp": round(100 * (_mean(left["recall"]) - _mean(right["recall"])), 2),
                "recall_diff_ci": paired_bootstrap_ci(left["recall"], right["recall"]),
                "sign_test": sign_test(left["recall"], right["recall"]),
            })
    for p_key, adjusted_key in (("mcnemar", "mcnemar_p_holm"), ("sign_test", "sign_p_holm")):
        values = [pair[p_key]["p_value"] for pair in pairs]
        for pair, value in zip(pairs, holm(values)):
            pair[adjusted_key] = value

    for model in models:
        model.pop("presence")
        model.pop("recall")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "subset": {
            "path": str(SUBSET_PATH),
            "documents": subset["documents_selected"],
            "documents_in_split": subset["documents_in_split"],
            "selection": subset["selection"],
            "detector_version": subset["detector"]["detector_version"],
            "detector_tag": subset["detector"]["version"],
            "created_at": subset["created_at"],
        },
        "statistics": {
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "seed": SEED,
            "confidence": 0.95,
            "pairs": "exact McNemar on presence, exact sign test on order recall, Holm-adjusted",
        },
        "models": models,
        "pairs": pairs,
    }


def _fmt_ci(ci: tuple[float, float]) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def render_markdown(report: dict) -> str:
    subset = report["subset"]
    lines = [
        "# Outcome comparison on the scorable test documents",
        "",
        f"Generated {report['generated_at']} by `scripts/run_outcome_comparison.py report`.",
        "",
        f"- Documents: {subset['documents']} of {subset['documents_in_split']} "
        "in the test split, selected only on the reference summary: "
        f"{subset['selection']}.",
        f"- Detector: {subset['detector_tag']} (`{subset['detector_version']}`), frozen.",
        f"- Intervals: {report['statistics']['confidence']:.0%} percentile bootstrap "
        f"over documents ({report['statistics']['bootstrap_draws']} draws, "
        f"seed {report['statistics']['seed']}).",
        "- Paired tests: exact McNemar on presence, exact sign test on order recall, "
        "Holm-adjusted across the model pairs.",
        "",
        "## Models",
        "",
        "| Model | Revision | Docs | Present % (95% CI) | History-only % | Dropped % | Order recall % (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model in report["models"]:
        revision = (model.get("model_revision") or "")[:12] or "-"
        lines.append(
            f"| `{model['model']}` | {revision} | {model['documents']} | "
            f"{model['presence_pct']:.2f} {_fmt_ci(model['presence_ci'])} | "
            f"{model['history_only_pct']:.2f} | {model['dropped_pct']:.2f} | "
            f"{model['recall_pct']:.2f} {_fmt_ci(model['recall_ci'])} |"
        )

    lines += [
        "",
        "## Paired comparisons",
        "",
        "| A vs B | Presence diff pp (95% CI) | A-only / B-only | McNemar p | Holm p | Recall diff pp (95% CI) | Sign p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in report["pairs"]:
        test = pair["mcnemar"]
        lines.append(
            f"| `{pair['a']}` vs `{pair['b']}` | "
            f"{pair['presence_diff_pp']:+.2f} {_fmt_ci(pair['presence_diff_ci'])} | "
            f"{test['a_only']} / {test['b_only']} | {test['p_value']:.4f} | "
            f"{pair['mcnemar_p_holm']:.4f} | "
            f"{pair['recall_diff_pp']:+.2f} {_fmt_ci(pair['recall_diff_ci'])} | "
            f"{pair['sign_test']['p_value']:.4f} | {pair['sign_p_holm']:.4f} |"
        )

    settings = next((model["settings"] for model in report["models"]
                     if model.get("settings")), None)
    if settings:
        lines += [
            "",
            "## Pinned generation settings",
            "",
            f"- beams {settings['num_beams']}, no-repeat n-gram "
            f"{settings['no_repeat_ngram_size']}, length penalty "
            f"{settings['length_penalty']}, early stopping {settings['early_stopping']}",
            f"- input length {settings['max_input_length']}, chunk {settings['chunk_size']}"
            f"/{settings['chunk_overlap']}, max {settings['max_chunks_per_doc']} chunks",
            "- new-token budgets: "
            + ", ".join(f"{k} {v}" for k, v in settings["max_new_tokens_by_section"].items()),
            f"- device {settings['device']}, torch {settings['torch']}, "
            f"transformers {settings['transformers']}, python {settings['python']}",
        ]
    commits = sorted({model["git_commit"] for model in report["models"] if model["git_commit"]})
    if commits:
        lines.append("- code commit(s): " + ", ".join(f"`{c[:12]}`" for c in commits))

    lines += [
        "",
        "## Limits",
        "",
        "- " + f"{report['models'][0]['documents']} documents: one document is "
        f"{100 / max(1, report['models'][0]['documents']):.2f} points of presence.",
        "- The documents are not independent draws (same courts, same era), so the "
        "tests screen differences rather than establish them.",
        "- Scorable status is decided by the frozen detector on the reference "
        "summary; a detector change invalidates every number here.",
        "",
    ]
    return "\n".join(lines)


def report() -> dict:
    subset = load_subset()
    runs = load_runs()
    analysed = analyse(runs, subset)
    _atomic_write(REPORT_JSON, analysed)
    REPORT_MD.write_text(render_markdown(analysed), encoding="utf-8")
    for model in analysed["models"]:
        print(
            f"  {model['model']:<45} present={model['presence_pct']:.2f}% "
            f"{_fmt_ci(model['presence_ci'])} recall={model['recall_pct']:.2f}% "
            f"{_fmt_ci(model['recall_ci'])}"
        )
    print(f"Wrote {REPORT_MD} and {REPORT_JSON}")
    return analysed


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    subset_parser = sub.add_parser("subset", help="Freeze the scorable test documents")
    subset_parser.add_argument("--split", default="test", choices=("test", "validation"))

    run_parser = sub.add_parser("run", help="Generate and score one or more models")
    run_parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    run_parser.add_argument("--limit", type=int, help="First N subset documents (smoke test)")
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.add_argument("--split", default="test", choices=("test", "validation"))

    sub.add_parser("report", help="Bootstrap intervals and paired tests over saved runs")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "subset":
        build_subset(args.split)
    elif args.command == "run":
        for model in args.models:
            run_model(model, limit=args.limit, overwrite=args.overwrite, split=args.split)
    else:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
