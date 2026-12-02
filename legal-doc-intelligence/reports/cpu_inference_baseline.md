# CPU inference baseline (one document), by stage

The number every inference-optimisation change is measured against, and the
breakdown that says *which* part to optimise. Re-run the same command on the
same machine after a change and compare `timing_seconds.run_median` and
`timing_seconds.stages_median`; do not compare against a GPU run or a
different document.

## Headline

**213.50 s (3 min 34 s) of CPU wall time for one full pipeline run** on a
23,598-character IN-ABS judgment — end to end, preprocessing through Cite &
Verify, all three models already loaded. A repeat of the same command measured
185.76 s, so single runs scatter by ~13%: use `--runs 3` when a difference
matters and treat anything under ~15% as noise.

| Stage | Seconds | Share |
| --- | --- | --- |
| Summarise (BART, 9 chunks) | 152.79 | 71.6% |
| Cite & Verify (MS-MARCO + NLI) | 58.53 | 27.4% |
| Chunking | 1.41 | 0.7% |
| Section detection + grouping | 0.75 | 0.4% |
| Formatting | 0.02 | <0.1% |
| Cleaning, PII redaction, paragraph split, aggregation | 0.02 | <0.1% |
| **Total (instrumented run)** | **213.50** | **100%** |

Model loads are timed separately and excluded from the runs above, on a warm
disk cache: 27.92 s in the recorded run (BART 10.70 s, MS-MARCO cross-encoder
11.13 s, NLI 6.09 s) and 29.89 s in the repeat (17.14 s, 6.92 s, 5.83 s).

## Where the time goes

Generation is almost the whole run: 152.8 s of 213.5 s, 4 beams over 9 chunks.
Per chunk:

| Chunk | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seconds | 19.23 | 17.04 | 14.90 | 23.23 | 9.89 | **43.51** | 12.55 | 8.98 | 3.47 |

Median 14.9 s, but the spread is 12×: chunk 6 alone takes 43.5 s (20% of the
whole run) and the last chunk takes 3.5 s. Cost tracks the section's token
budget and the chunk's input length, not chunk count — so the levers are
per-section `max_new_tokens` and the number of beams, not "make fewer chunks".

Cite & Verify is the second cost at 58.5 s (27%): one MS-MARCO pass ranking
every summary sentence against every chunk, then NLI over the top-K source
windows for every sentence the verbatim check could not settle. It is steady
between runs (58.5 s, 56.7 s) and independent of the generation settings, so it
is the natural target once generation is reduced — a 2× faster summariser
leaves Cite & Verify as a third of the pipeline.

Preprocessing is negligible (~2.2 s, 1%): cleaning, redaction, paragraph
splitting, section detection, grouping and chunking together. There is nothing
to win there.

## Earlier figure (superseded)

A first measurement of the same document recorded **510.61 s**, which this
stage timing replaces. The pipeline's compute was not changed between the two
measurements (the only code change is `perf_counter` instrumentation that is
opt-in and off by default), so the difference is measurement conditions, not a
speed-up: that sample also paid for lazy model loads inside the timed run and
was taken while other work was running on the machine. Under ~15% scatter at
n=1, a 2.4× gap means the earlier sample was not a clean run. Treat 510.61 s as
an upper bound only, and the table above as the baseline.

## Conditions

- Machine: Windows 11, Intel64 Family 6 Model 154, 12 cores; `torch 2.14.1+cpu`,
  10 threads, `cuda_available = False`, Python 3.12.10.
- Model: `fakechamp24/legallens-bart-base-e3-outcome` (139.4 M parameters), loaded
  from the local Hub cache.
- Decoding as configured today: `num_beams=4`, per-section budgets up to
  `max_new_tokens=400` (`reasoning` / `full_document`), `MAX_INPUT_LENGTH=1024`.
- Document: `percins/IN-ABS`, split `test`, index 4 — median length of the first
  20 test documents (min 6,315 / median 21,474 / max 153,435 chars). This one is
  23,598 chars, 169 paragraphs, 9 chunks, sections `facts, reasoning, judgement`,
  609 words of output.

## Reproduce

```bash
cd legal-doc-intelligence
HF_DATASETS_OFFLINE=1 python scripts/bench_inference.py --index 4 --runs 1 \
    --output artifacts/eval/cpu_baseline.json
```

The script prints and optionally writes the JSON; the recorded run (213.50 s) is
in `artifacts/eval/cpu_baseline.json`, including `stages_median`,
`chunk_generation`, `per_run_stages` and the per-model load breakdown. Stage
timings come from `process_document(..., timings={})`, so any other caller can
ask for the same numbers.

## Why this is the right baseline to attack

Generation dominates and is set by decoding, not by the document: fewer beams
or greedy decoding (4× fewer forward passes), tighter per-section
`max_new_tokens`, batching the chunks instead of looping, and
`torch.inference_mode()` / quantised weights. Cite & Verify is next, and its
cost is the number of NLI (premise, hypothesis) window pairs, so smaller
`CITATION_TOP_K`, a tighter `CITATION_WINDOW_WORDS`, or batching those pairs
moves it. Each change must be re-measured with this script *and* re-scored on
the outcome-preservation and ROUGE eval — a faster pipeline that drops the
operative order is a regression, not a win.

Greedy decoding (`--num-beams 1`) was measured first and is 1.32× faster end to
end, not 4×: generation drops 1.87× but Cite & Verify grows 1.38× on the longer
greedy output. Its outcome signal moved in both directions across four
documents, so `NUM_BEAMS` stays at 4 — see
[`greedy_decoding_experiment.md`](greedy_decoding_experiment.md).
