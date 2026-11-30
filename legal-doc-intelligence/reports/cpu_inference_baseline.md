# CPU inference baseline (one document)

The number every inference-optimisation change is measured against. Re-run the
same command on the same machine after a change and compare `run_median`; do not
compare against a GPU run or a different document.

## Headline

**510.61 s (8 min 31 s) of CPU wall time for one full pipeline run** on a
23,598-character IN-ABS judgment — end to end, preprocessing through Cite &
Verify, model already loaded.

| Measurement | Seconds |
| --- | --- |
| Full pipeline, one document, weights warm (n=1) | **510.61** |
| Per chunk (9 chunks) | ~56.7 |
| Cold, weights cached: BART load + NLI load + run | ~539.5 |
| Cold with first-ever model download (observed) | 1039.38 |

The observed cold total of 1039.38 s is *not* representative compute: that run
downloaded `cross-encoder/nli-deberta-v3-xsmall` for the first time (528.77 s was
attributed to model load). With the weights cached, load is 13.47 s (BART,
139.4 M params) + 15.46 s (NLI), i.e. a realistic cold start is ~540 s.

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
python scripts/bench_inference.py --index 4 --runs 1 \
    --output artifacts/eval/cpu_baseline.json
```

The script prints and optionally writes the JSON above; the recorded run is in
`artifacts/eval/cpu_baseline.json`. `--runs N` times N warm runs; the recorded
baseline is a single run, so treat differences under roughly 10% as noise and
use `--runs 3` when that matters.

## Why this is the right baseline to attack

Beam search dominates: 4 beams over 9 chunks with 160–400 new tokens each is the
cost centre, not preprocessing or the cross-encoder. Obvious candidates, in
expected payoff order: fewer beams or greedy decoding (4× fewer forward passes),
smaller per-section `max_new_tokens`, batching chunks instead of looping, and
`torch.inference_mode()` / quantised weights. Each one must be re-measured with
this script *and* re-scored on the outcome-preservation and ROUGE eval — a faster
pipeline that drops the operative order is a regression, not a win.
