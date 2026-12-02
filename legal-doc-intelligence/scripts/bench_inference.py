"""Time one full pipeline run on one IN-ABS document, on CPU, broken down by stage.

This is the reproducible baseline for inference-optimisation work: run it before
and after a change, on the same document and the same machine, and compare
``timing_seconds.run_median`` (warm runs) plus ``timing_seconds.stages_median``
to see *which* stage moved.

    python scripts/bench_inference.py --index 4 --runs 1

Stages come from ``process_document(..., timings={})``: preprocessing, section
 detection, chunking, summarisation (with per-chunk generation seconds),
 aggregation, formatting and Cite & Verify. The three model loads (BART, the
 MS-MARCO cross-encoder, the NLI cross-encoder) are timed separately and warmed
 before the timed runs, so no run pays for loading.

``--num-beams`` overrides the configured beam count for this run only (greedy
when 1). Every run is also scored against the document's IN-ABS reference
summary - ROUGE plus the outcome signals (does the summary still state the
court's disposition, and how much of the reference disposition's wording it
keeps) - because a faster decode that drops the operative order is a
regression, not a speedup. The generated text is written out so two settings
can be compared sentence by sentence.

``--indices`` runs several documents in one process (models loaded once) and
appends each finished document to ``--output``, so a long comparison survives an
interruption and resumes where it stopped: ``--indices 4,17,23,41`` scores the
decoding setting on a handful of documents instead of one.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _path in (str(_PKG_ROOT), str(_SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_dataset as bd  # noqa: E402
import src.model.summarizer as summarizer_module  # noqa: E402
from src.eval.evaluate import lawyer_body, outcome_scores, rouge  # noqa: E402
from src.model.summarizer import get_summarizer  # noqa: E402
from src.pipeline import process_document  # noqa: E402
from src.postprocess.aggregation import aggregate_document  # noqa: E402
from src.shared.cross_encoder import get_cross_encoder  # noqa: E402
from src.shared.nli import get_nli_model  # noqa: E402


def _environment() -> dict:
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


def _timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    value = fn()
    return time.perf_counter() - start, value


def _median_by_key(runs: list[dict]) -> dict:
    """Median of each numeric stage across runs; chunk_generation medians per index."""
    stages = sorted({key for run in runs for key in run if key != "chunk_generation"})
    medians = {key: round(statistics.median(run[key] for run in runs if key in run), 3)
               for key in stages}
    chunks = [run["chunk_generation"] for run in runs if run.get("chunk_generation")]
    if chunks:
        width = min(len(c) for c in chunks)
        medians["chunk_generation"] = [
            round(statistics.median(c[i] for c in chunks), 3) for i in range(width)
        ]
    return medians


def _output_section(result: dict, reference: str) -> dict:
    """Score this run's Lawyer Mode output against the reference summary, and keep the text.

    Scored on the Lawyer body - what the product shows, budget and all - with the
    same functions the document-level eval uses, so a decoding change is compared
    on the metric the paper argues for (outcome preservation) and not only on speed.
    """
    lawyer = lawyer_body(result)
    full = aggregate_document(result["chunk_summaries"])
    outcome = outcome_scores([lawyer], [reference])[0]
    rouge_scores = rouge([lawyer], [reference])[0]
    return {
        "lawyer_words": len(lawyer.split()),
        "full_words": len(full.split()),
        "reference_words": len(reference.split()),
        "scores": {
            "rouge": {key: round(value, 4) for key, value in rouge_scores.items()},
            "outcome": {
                "present": outcome["present"],
                "recall": None if outcome["recall"] is None else round(outcome["recall"], 4),
            },
        },
        "lawyer_text": lawyer,
        "full_text": full,
    }


def _measure(args, dataset, index: int, summarizer, loads: dict) -> dict:
    """Run the timed pipeline on one document and score its output."""
    text_col, summary_col, _ = bd.resolve_columns(dataset)
    text = dataset[index][text_col]
    reference = dataset[index][summary_col]

    runs: list[float] = []
    stage_runs: list[dict] = []
    result: dict = {}
    for _ in range(args.runs):
        timings: dict = {}
        run_start = time.perf_counter()
        result = process_document(text, model_name=args.model, timings=timings)
        runs.append(time.perf_counter() - run_start)
        stage_runs.append(timings)

    stages = _median_by_key(stage_runs)
    stage_sum = sum(value for key, value in stages.items()
                    if key not in ("chunk_generation", "total"))
    run_median = statistics.median(runs)

    return {
        "document": {
            "dataset": "percins/IN-ABS",
            "split": args.split,
            "index": index,
            "chars": len(text),
        },
        "document_stats": {
            "paragraphs": result.get("n_paragraphs"),
            "chunks": result.get("n_chunks"),
            "sections": result.get("sections_detected"),
            "summary_words": len(result.get("lawyer_mode", {}).get("full_text", "").split()),
        },
        "output": _output_section(result, reference),
        "timing_seconds": {
            "model_load": loads,
            "runs": [round(value, 2) for value in runs],
            "run_median": round(run_median, 2),
            "cold_total": round(loads["total"] + runs[0], 2),
            # Median across runs of each stage from process_document(timings=...).
            "stages_median": stages,
            "stage_sum": round(stage_sum, 2),
            "stage_overhead": round(run_median - stage_sum, 2),  # uninstrumented loop
            "per_run_stages": stage_runs,
        },
    }


def _cross_document_summary(docs: list[dict]) -> dict:
    """Mean timing and scores over the documents measured in this run.

    ``outcome_recall`` is averaged only over documents whose reference summary has
    a detectable disposition (``scorable``); the rest report ``present`` but say
    nothing about whether the order was kept, so they are counted separately.
    """
    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    stage_keys = sorted({key for doc in docs for key in doc["timing_seconds"]["stages_median"]
                         if key not in ("chunk_generation", "total")})
    outputs = [doc["output"] for doc in docs]
    outcomes = [doc["output"]["scores"]["outcome"] for doc in docs]
    recalls = [o["recall"] for o in outcomes if o["recall"] is not None]
    return {
        "documents": len(docs),
        "indices": [doc["document"]["index"] for doc in docs],
        "run_median_mean": round(statistics.mean(
            d["timing_seconds"]["run_median"] for d in docs), 2),
        "stages_mean": {
            key: round(statistics.mean(d["timing_seconds"]["stages_median"][key] for d in docs), 3)
            for key in stage_keys
        },
        "rouge_mean": {
            key: round(statistics.mean(o["scores"]["rouge"][key] for o in outputs), 4)
            for key in ("rouge1", "rouge2", "rougeL")
        },
        "outcome_present_mean": round(statistics.mean(o["present"] for o in outcomes), 4),
        "outcome_recall_mean": mean(recalls),
        "outcome_scorable_docs": len(recalls),
        "mean_lawyer_words": round(statistics.mean(o["lawyer_words"] for o in outputs), 1),
        "mean_reference_words": round(statistics.mean(o["reference_words"] for o in outputs), 1),
    }


def _parse_indices(spec: str | None, single: int) -> list[int]:
    if not spec:
        return [single]
    indices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 0:
            raise ValueError("indices must be non-negative")
        if value not in indices:
            indices.append(value)
    if not indices:
        raise ValueError("--indices is empty")
    return indices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", help="IN-ABS split (default: test)")
    parser.add_argument(
        "--index", type=int, default=4,
        help="Document index within the split; 4 is median-length for the first 20 test docs.",
    )
    parser.add_argument(
        "--indices", default=None,
        help="Comma-separated indices to measure in one process (models loaded once); "
             "results are appended to --output after each document.",
    )
    parser.add_argument("--runs", type=int, default=1, help="Warm runs to time per document (>=1).")
    parser.add_argument("--model", default=None, help="Override the configured checkpoint.")
    parser.add_argument(
        "--num-beams", type=int, default=None,
        help="Override the configured beam count for this run (1 = greedy decoding).",
    )
    parser.add_argument("--output", default=None, help="Write the JSON result to this path.")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.num_beams is not None and args.num_beams < 1:
        parser.error("--num-beams must be >= 1")
    try:
        indices = _parse_indices(args.indices, args.index)
    except ValueError as exc:
        parser.error(str(exc))

    dataset = bd.load_split(args.split, limit=max(indices) + 1)

    # The summariser reads the module-level NUM_BEAMS at call time, so overriding
    # it here changes decoding for this process only - config.py is untouched.
    default_beams = summarizer_module.NUM_BEAMS
    if args.num_beams is not None:
        summarizer_module.NUM_BEAMS = args.num_beams
    beams = summarizer_module.NUM_BEAMS

    # Load every model up front so each timed run is warm, and so load time is
    # attributed to the model that costs it rather than to the first run.
    summarizer = get_summarizer(args.model)
    bart_load, _ = _timed(summarizer._load)
    ce_load, _ = _timed(lambda: get_cross_encoder().get_model())
    nli_load, _ = _timed(get_nli_model)
    loads = {
        "bart": round(bart_load, 2),
        "cross_encoder": round(ce_load, 2),
        "nli": round(nli_load, 2),
        "total": round(bart_load + ce_load + nli_load, 2),
    }

    header = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": _environment(),
        "model": {
            "name": summarizer.model_name,
            "loaded": summarizer._loaded,
            "params_millions": (
                round(sum(p.numel() for p in summarizer.model.parameters()) / 1e6, 1)
                if summarizer._loaded else None
            ),
        },
        "decoding": {
            "num_beams": beams,
            "configured_num_beams": default_beams,
            "overridden": args.num_beams is not None,
        },
    }

    out_path = Path(args.output) if args.output else None
    multi = args.indices is not None

    if not multi:
        payload = {**header, **_measure(args, dataset, indices[0], summarizer, loads)}
        print(json.dumps(payload, indent=2))
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0

    # Multi-document mode: reuse documents already in --output, then append each
    # finished document so an interruption only loses the document in flight.
    docs: list[dict] = []
    if out_path and out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if previous.get("decoding", {}).get("num_beams") == beams:
            docs = [d for d in previous.get("documents", [])
                    if d["document"]["index"] in indices]
            if docs:
                print(f"Resuming: {len(docs)} document(s) already measured", file=sys.stderr)

    for index in indices:
        if any(doc["document"]["index"] == index for doc in docs):
            continue
        doc = _measure(args, dataset, index, summarizer, loads)
        docs.append(doc)
        docs.sort(key=lambda d: d["document"]["index"])
        partial = {**header, "documents": docs, "summary": _cross_document_summary(docs)}
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
        timing = doc["timing_seconds"]
        print(
            f"[{index}] {timing['run_median']}s  "
            f"rougeL={doc['output']['scores']['rouge']['rougeL']}  "
            f"outcome={doc['output']['scores']['outcome']}",
            file=sys.stderr, flush=True,
        )

    payload = {**header, "documents": docs, "summary": _cross_document_summary(docs)}
    print(json.dumps(payload.get("summary"), indent=2))
    if out_path:
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
