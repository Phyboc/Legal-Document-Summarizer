# Greedy decoding experiment (`num_beams=1`)

The baseline report names decoding as the biggest lever, so the first thing to
test is greedy decoding: one forward pass per token instead of four. This
records what it measured and why the configured `num_beams=4` is unchanged.

**Short version: greedy is 1.32× faster end to end (115.11 s vs 152.01 s mean
over four documents), but it is not a free speedup.** Generation is 1.87×
faster and Cite & Verify spends 38% of that back, and on four documents the
outcome signal moves in *both* directions: each setting drops the court's order
on a document the other one keeps it on. That is too small a sample to call
parity, so the default stays at 4 beams and greedy is available only as a flag.

## How it was measured

Same document set, same process, same machine, back to back: four IN-ABS
`test` documents whose reference summary has a detectable disposition, so the
outcome metric can actually score them (index 4, the single-document baseline,
has no detectable disposition in its reference and cannot be scored — it is
excluded here).

```bash
cd legal-doc-intelligence
HF_DATASETS_OFFLINE=1 python scripts/bench_inference.py \
    --indices 989,420,75,667 --runs 1 --num-beams 1 \
    --output artifacts/eval/decoding_multi_beams1.json
HF_DATASETS_OFFLINE=1 python scripts/bench_inference.py \
    --indices 989,420,75,667 --runs 1 --num-beams 4 \
    --output artifacts/eval/decoding_multi_beams4.json
```

`--num-beams` overrides the module-level setting for that process only;
`config.py` is untouched. Every document is scored on its Lawyer Mode body (what
the product shows) against the IN-ABS reference with the same functions the
document-level eval uses: ROUGE-1/2/L, plus outcome `present` (does the summary
state any disposition) and `recall` (token overlap with the reference's
disposition). One run per document per setting, so this is a screen, not a
measurement of small differences.

## Results

| | Greedy (1 beam) | Configured (4 beams) | Δ |
| --- | --- | --- | --- |
| Mean run time | **115.11 s** | **152.01 s** | **1.32× faster** |
| Summarise (BART) | 59.87 s | 111.92 s | 1.87× faster |
| Cite & Verify | 54.57 s | 39.58 s | 1.38× **slower** |
| Everything else | 0.67 s | 0.52 s | — |
| ROUGE-1 / 2 / L | 0.5665 / 0.2754 / **0.5114** | 0.5735 / 0.2907 / **0.5159** | −0.0045 L |
| Outcome present | 0.75 | 0.75 | equal |
| Outcome recall | 0.3142 | 0.2524 | +0.062 |
| Mean Lawyer words / reference words | 648.8 / 616.5 | 614.8 / 616.5 | — |

Per document:

| Index | Chars | Greedy s (summarise / cite) | 4-beam s (summarise / cite) | Greedy order (present / recall) | 4-beam order (present / recall) |
| --- | --- | --- | --- | --- | --- |
| 75 | 17,527 | 129.12 (78.1 / 50.9) | 155.70 (115.7 / 39.9) | **yes / 0.875** | **no / 0.0** |
| 420 | 17,807 | 91.92 (42.7 / 49.1) | 118.76 (90.7 / 28.0) | **no / 0.0** | **yes / 0.569** |
| 667 | 18,529 | 121.45 (57.0 / 64.4) | 157.50 (114.6 / 42.8) | yes / 0.206 | yes / 0.206 |
| 989 | 17,919 | 117.94 (61.6 / 53.9) | 176.07 (126.6 / 47.6) | yes / 0.176 | yes / 0.235 |

## What it shows

**Generation gets the speedup the arithmetic predicts.** Four beams means four
forward passes per token; measured, summarisation drops from 111.9 s to 59.9 s
(1.87×, not 4×, because the per-chunk encoder pass and sampling width are shared).

**Cite & Verify gives a third of it back.** It rises from 39.6 s to 54.6 s,
because greedy output is longer and less repetitive — mean full-document output
1,041 vs 941 words on the excluded single document, 1,280 vs 858 words on index
75 — and Cite & Verify's cost is the number of summary sentences ranked and
NLI-checked. Generation is not the whole pipeline, so neither is its speedup.
Anyone quoting "4× fewer forward passes" as the pipeline gain is off by 40%.

**The order is not being cut by the word budget.** For all eight outputs, whether
the Lawyer body contained a disposition sentence matched whether the unformatted
full text did. Whatever dropped the order on index 420 (greedy) and index 75
(4 beams) happened in generation, not in the formatter's 700-word cut.

**The outcome metric is noisy at this sample size, in both directions.** Index 75:
greedy keeps a real order ("The High Court set aside the order of the Magistrate
and directed that the possession of the land…") and 4 beams does not. Index 420:
the reverse. Index 667 and 989 both keep it, at the same 0.206 recall on 667 and
0.176 vs 0.235 on 989. The mean recall advantage for greedy (+0.062 over four
documents) is one document's worth of difference, not a trend — and the detector
also fires on statutory text that is not an order of the court (index 420 at 4
beams matched "Section 24 of the Act authorises the assessing authority…"), so
both the presence and recall numbers carry false positives.

**ROUGE does not track the thing the paper is about.** On index 420, greedy
scores higher RougeL (0.595 vs 0.522) on the summary that omits the court's
order. That is the failure mode the paper studies, reproduced by a decoding
change on a single document: a compression gain that quietly drops the holding.

## Decision

`config.NUM_BEAMS` stays at **4**. Greedy is a real 1.3× end-to-end saving and
worth revisiting, but adopting it now would trade an unstable outcome signal for
speed, and the current evidence cannot distinguish "no quality change" from
"drops the order on some documents". Setting it would need the full
document-level eval on a sample (`src/eval/evaluate.py`, ~1.3–2 min/document at
4 beams, ~1 min/document greedy) with the outcome recall compared per document,
not just in the mean.

If it is revisited, the cheaper follow-ups are the ones the stage table points
at, and they keep 4 beams: batch the 9 chunks through the summariser instead of
looping, tighten the per-section `max_new_tokens` (chunk 6 in the baseline took
43.5 s on its own), and reduce Cite & Verify's NLI pair count
(`CITATION_TOP_K`, `CITATION_WINDOW_WORDS`). Each one still has to be re-scored
the same way.

## Conditions and caveats

- Machine: Windows 11, Intel64 Family 6 Model 154, 12 cores; `torch 2.14.1+cpu`,
  10 threads, `cuda_available = False`, Python 3.12.10.
- Model: `fakechamp24/legallens-bart-base-e3-outcome` (139.4 M parameters),
  local Hub cache. Models loaded and warmed outside the timed runs.
- n = 1 run per document per setting. Single-run scatter on this machine is
  ~13% (see the baseline report), so the 1.32× is larger than the noise but the
  per-document ROUGE differences (≤0.017 L) are not.
- A first pair of runs on index 4 (`decoding_beams1.json`, `decoding_beams4.json`)
  is kept in `artifacts/eval/` but its timings are unusable: the greedy process
  spent 139.8 s loading BART instead of the usual 10–30 s, i.e. the machine was
  busy. Its text still shows the reference has no detectable disposition, which
  is why the scored comparison uses the four documents above.
- Outcome presence/recall is a detector, not a gold label: it depends on
  `is_disposition`, which reads bare orders well and statutory or
  lower-court-history sentences unevenly. Four documents cannot separate a real
  quality difference from that noise.
