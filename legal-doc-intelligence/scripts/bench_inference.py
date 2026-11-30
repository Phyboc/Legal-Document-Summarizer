"""Time one full pipeline run on one IN-ABS document, on CPU.

This is the reproducible baseline for inference-optimisation work: run it before
and after a change, on the same document and the same machine, and compare
``timing_seconds.cold_total`` (model load + first document) and
``timing_seconds.runs`` (warm runs, one number per run).

    python scripts/bench_inference.py --index 4 --runs 1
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

    summarizer = get_summarizer(args.model)
    load_start = time.perf_counter()
    summarizer._load()
    load_seconds = time.perf_counter() - load_start

    runs: list[float] = []
    result: dict = {}
    for _ in range(args.runs):
        run_start = time.perf_counter()
        result = process_document(text, model_name=args.model)
        runs.append(time.perf_counter() - run_start)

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
            "model_load": round(load_seconds, 2),
            "runs": [round(value, 2) for value in runs],
            "run_median": round(statistics.median(runs), 2),
            "cold_total": round(load_seconds + runs[0], 2),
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
