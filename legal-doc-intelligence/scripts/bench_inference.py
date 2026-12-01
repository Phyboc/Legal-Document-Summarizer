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
from src.model.summarizer import get_summarizer  # noqa: E402
from src.pipeline import process_document  # noqa: E402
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", help="IN-ABS split (default: test)")
    parser.add_argument(
        "--index", type=int, default=4,
        help="Document index within the split; 4 is median-length for the first 20 test docs.",
    )
    parser.add_argument("--runs", type=int, default=1, help="Warm runs to time (>=1).")
    parser.add_argument("--model", default=None, help="Override the configured checkpoint.")
    parser.add_argument("--output", default=None, help="Write the JSON result to this path.")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    dataset = bd.load_split(args.split, limit=args.index + 1)
    text = dataset[args.index]["text"]

    # Load every model up front so each timed run is warm, and so load time is
    # attributed to the model that costs it rather than to the first run.
    summarizer = get_summarizer(args.model)
    bart_load, _ = _timed(summarizer._load)
    ce_load, _ = _timed(lambda: get_cross_encoder().get_model())
    nli_load, _ = _timed(get_nli_model)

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
    load_total = bart_load + ce_load + nli_load

    payload = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "document": {
            "dataset": "percins/IN-ABS",
            "split": args.split,
            "index": args.index,
            "chars": len(text),
        },
        "environment": _environment(),
        "model": {
            "name": summarizer.model_name,
            "loaded": summarizer._loaded,
            "params_millions": (
                round(sum(p.numel() for p in summarizer.model.parameters()) / 1e6, 1)
                if summarizer._loaded else None
            ),
        },
        "document_stats": {
            "paragraphs": result.get("n_paragraphs"),
            "chunks": result.get("n_chunks"),
            "sections": result.get("sections_detected"),
            "summary_words": len(result.get("lawyer_mode", {}).get("full_text", "").split()),
        },
        "timing_seconds": {
            "model_load": {
                "bart": round(bart_load, 2),
                "cross_encoder": round(ce_load, 2),
                "nli": round(nli_load, 2),
                "total": round(load_total, 2),
            },
            "runs": [round(value, 2) for value in runs],
            "run_median": round(statistics.median(runs), 2),
            "cold_total": round(load_total + runs[0], 2),
            # Median across runs of each stage from process_document(timings=...).
            "stages_median": stages,
            "stage_sum": round(stage_sum, 2),
            "stage_overhead": round(statistics.median(runs) - stage_sum, 2),  # uninstrumented loop
            "per_run_stages": stage_runs,
        },
    }

    print(json.dumps(payload, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
