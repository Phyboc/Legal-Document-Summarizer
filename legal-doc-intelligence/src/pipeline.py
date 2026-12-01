"""Main pipeline: orchestrates all stages from raw judgment to Lawyer/Citizen output."""
import sys
import time
sys.path.insert(0, ".")
from src.data.cleaning import preprocess, split_paragraphs
from src.data.pii_redaction import redact
from src.data.section_detector import detect_sections, build_section_groups
from src.data.chunker import chunk_document
from src.model.summarizer import get_summarizer
from src.postprocess.aggregation import aggregate_by_section
from src.postprocess.mode_formatter import format_both
from src.postprocess.cite_verify import cite_and_verify, summarize_verification


def process_document(text: str, redact_names: bool = False,
                     strip_preamble: bool = True, model_name: str = None,
                     timings: dict = None) -> dict:
    """Run the full pipeline on a raw judgment. Returns a dict with everything.

    ``timings``, if a dict is passed, is filled with wall-clock seconds per stage
    (``clean``, ``redact``, ``detect_sections``, ``chunk``, ``summarize``,
    ``aggregate``, ``format``, ``cite_verify`` and ``total``). ``summarize`` also
    records ``chunk_generation``, one entry per chunk. Instrumentation is opt-in
    so the normal path pays only a few ``perf_counter`` calls.
    """
    timings = {} if timings is None else timings
    run_start = time.perf_counter()

    def stage(name: str, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            timings[name] = round(timings.get(name, 0.0) + elapsed, 3)

    # Preprocess
    clean = stage("clean", preprocess, text, strip_preamble_flag=strip_preamble)

    # PII redaction
    redacted, pii_stats = stage("redact", redact, clean, redact_names_flag=redact_names)

    # Split into paragraphs
    paragraphs = stage("split_paragraphs", split_paragraphs, redacted)

    # Detect sections, promote the operative order to judgement, and group. The
    # grouping is shared with the training-data build so both see the same labels.
    para_objects = stage("detect_sections", detect_sections, paragraphs)
    # Group by section. build_section_groups promotes the trailing operative order
    # to its own judgement section and, on a weak-structure fallback, keeps that
    # order split out as judgement rather than folding it into one block - the
    # outcome-preservation behaviour the deployed e3-outcome model was trained on.
    section_groups, _ = stage("group_sections", build_section_groups, para_objects)

    # Chunk
    chunks = stage("chunk", chunk_document, section_groups)

    # Summarize
    summarizer = get_summarizer(model_name)
    chunk_summaries = stage("summarize", summarizer.summarize_chunks, chunks, timings=timings)

    # Aggregate per section
    section_summaries = stage("aggregate", aggregate_by_section, chunk_summaries)

    # Format both modes
    modes = stage("format", format_both, section_summaries)

    # Cite & verify each mode; the two calls accumulate into one stage.
    lawyer_citations = stage("cite_verify", cite_and_verify, modes["lawyer"]["full_text"], chunk_summaries)
    citizen_citations = stage("cite_verify", cite_and_verify, modes["citizen"]["full_text"], chunk_summaries)

    timings["total"] = round(time.perf_counter() - run_start, 3)

    return {
        "input_length": len(text),
        "cleaned_length": len(clean),
        "n_paragraphs": len(paragraphs),
        "n_chunks": len(chunks),
        "sections_detected": list(section_groups.keys()),
        "pii_stats": pii_stats,
        "is_finetuned": summarizer.is_finetuned,
        "lawyer_mode": modes["lawyer"],
        "citizen_mode": modes["citizen"],
        "lawyer_citations": lawyer_citations,
        "citizen_citations": citizen_citations,
        "lawyer_verification": summarize_verification(lawyer_citations),
        "citizen_verification": summarize_verification(citizen_citations),
        "chunk_summaries": chunk_summaries,
    }
