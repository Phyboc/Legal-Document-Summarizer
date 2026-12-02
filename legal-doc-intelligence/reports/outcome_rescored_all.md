# Outcome preservation, rescored on every stored run

Scored 2026-12-02T17:08:06+00:00 with the current `is_disposition` / `is_operative_order` rules and the outcome-preservation harness. No model ran; the stored Lawyer summaries were re-scored against the same references.

## Scorable population across the whole `test` split

- Documents: 1070
- With an operative reference order: 193 (18.04% of the split)
- With any disposition sentence (including recited lower-court history): 269
- With an independent audit cue but no operative sentence: 216

Only documents with an operative reference enter the presence/recall denominators, so a stored run's scorable count is the intersection of its prefix with that population; it is not the split total.

## Comparison

| Stored set | Model | Docs | Scorable | Present | History-only | Dropped | Order recall |
|---|---|---:|---:|---:|---:|---:|---:|
| `test100_e3.json` | models/legallens-bart-base-e3 | 100/100 | 11 | 9.09% | 45.45% | 45.45% | 1.73% |
| `test100_e1.json` | facebook/bart-base | 100/100 | 11 | 45.45% | 9.09% | 45.45% | 35.28% |
| `test100_e1.json` | models/legallens-bart-base-e1 | 100/100 | 11 | 36.36% | 36.36% | 27.27% | 12.24% |
| `full_outcome_test.json` | facebook/bart-base | 100/100 | 11 | 81.82% | 18.18% | 0.00% | 59.15% |
| `full_outcome_test.json` | models/legallens-bart-base-e3 | 100/100 | 11 | 54.55% | 27.27% | 18.18% | 26.68% |
| `full_outcome_test.json` | models/legallens-bart-base-e3-outcome | 100/100 | 11 | 36.36% | 36.36% | 27.27% | 29.62% |
| `quick_outcome.json` | facebook/bart-base | 25/25 | 3 | 66.67% | 33.33% | 0.00% | 66.67% |
| `quick_outcome.json` | models/legallens-bart-base-e3-outcome | 25/25 | 3 | 66.67% | 33.33% | 0.00% | 62.96% |

- **Present**: the summary states *this* court's order.
- **History-only**: the summary only recites a lower-court order.
- **Dropped**: the summary has neither.
- **Order recall**: mean unigram recall of the reference's operative sentences, over scorable documents.
- Docs is scored/stored; `documents_skipped` counts ids with no matching reference.

### How to read this

- `quick_outcome.json` is the first 25 documents of `full_outcome_test.json` for facebook/bart-base (identical stored summaries), so it is a prefix view, not an independent run.
- `quick_outcome.json` is the first 25 documents of `full_outcome_test.json` for models/legallens-bart-base-e3-outcome (identical stored summaries), so it is a prefix view, not an independent run.
- The two models/legallens-bart-base-e3 runs differ in 99 of 100 stored summaries, so they are different generation snapshots, not a controlled ablation.
- The two facebook/bart-base runs differ in 98 of 100 stored summaries, so they are different generation snapshots, not a controlled ablation.
- The 100-document runs have 11 scorable documents: one document moves presence by 9.09 points, so treat the ranking as indicative rather than significant. The 25-document run has 3 scorable documents.

## Method notes

- The comparison uses the current detector and the harness definition, so it is not comparable with the legacy `outcome_present` / `outcome_recall` figures recorded at evaluation time.
- `artifacts/baselines/zero_shot.json` stores chunking inputs and reference summaries only, not generated summaries, so it cannot be rescored.
- The decoding benchmark files (`artifacts/eval/decoding_*.json`) store timing runs, not evaluation outputs; they are not scored here.
