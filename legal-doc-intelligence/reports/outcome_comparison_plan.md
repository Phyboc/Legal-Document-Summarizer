# Outcome comparison runbook (frozen detector, 193 scorable documents)

This records how the model comparison is set up, where to run it for free, and the
exact commands. The code is in `scripts/run_outcome_comparison.py`; this document
is the operating record so a future run does not have to reconstruct the choices.

## 1. Detector is frozen

`reports/outcome_detector_freeze.json` records the version tag, the commit, and the
SHA-256 of the three files the decision depends on:

| File | What it decides |
|---|---|
| `src/data/section_detector.py` | `is_disposition`, `is_operative_order`, `is_lower_court_history` |
| `src/data/section_summary_alignment.py` | `summary_sentences` (sentence split feeding the detector) |
| `src/eval/outcome_preservation.py` | presence / history-only / dropped / recall |

Frozen as **`outcome-detector-v1`**, detector id `5169da789f4342fb`.

Rules from here:

- No detector change may be justified by test-set performance. Dev-split evidence
  and hand-read examples only.
- Any change creates `outcome-detector-v2`, then rescore every stored run and
  rebuild the subset before any comparison number is quoted again:

```bash
python scripts/freeze_outcome_detector.py --version outcome-detector-v2
python scripts/rescore_all_outcomes.py
python scripts/run_outcome_comparison.py subset
```

- `python scripts/freeze_outcome_detector.py --check` exits non-zero when a frozen
  file changed. The runner also embeds the detector id in every output file, and
  `report` refuses runs scored under different ids.

Tag the commit in git so the freeze has an immutable name:

```bash
git add reports/outcome_detector_freeze.json scripts/freeze_outcome_detector.py
git commit -m "Freeze the outcome detector at outcome-detector-v1"
git tag -a outcome-detector-v1 -m "Outcome detector frozen; no test-driven rule changes"
```

## 2. The comparison set is the 193 scorable documents

`artifacts/outcome_comparison/scorable_test.json` holds them: 193 of 1,070 test
documents (18.04%) whose **reference summary** contains at least one operative
order. Selection uses only the reference, never a model, so it cannot bias one
model's score; it removes the 877 documents that contribute nothing to this metric.

The file stores each `doc_id`, the reference text and its SHA-256, plus the
detector id. Runs are scored against the stored references, so a dataset cache
change cannot silently move the target. Rebuild only via the command in §1.

Why 193 is enough: presence is a proportion near 40–70%, so its 95% interval at
n=193 is roughly ±7 points. That is wide but usable; the paired tests are much
more sensitive because they compare models on the same documents.

## 3. Pinned settings

Every run file records, inside the JSON:

- `num_beams` (4), `no_repeat_ngram_size` (3), `length_penalty` (1.0),
  `early_stopping` (true), `max_input_length` (1024)
- per-section `min_new_tokens` / `max_new_tokens` and a digest of the profile table
- chunk size/overlap and `MAX_CHUNKS_PER_DOC`
- seed (20261202), torch and transformers versions, GPU name, Python version
- code commit and whether the working tree was dirty
- the model's Hub revision (commit SHA), resolved at run time
- the frozen detector id and the subset digest

Together that is enough to reproduce a run or to prove two runs are not
comparable. Two runs of the same model with the same file are expected to give the
same summaries; beam search is deterministic, and the runner seeds torch and
requests deterministic kernels.

## 4. Where to run it for free

Checked against provider pages on 1 December 2026.

| Service | Free GPU | Free time | Session | Catch |
|---|---|---|---|---|
| **Kaggle Notebooks** (use this) | 2 × T4 16 GB | ~30 GPU h/week, resets weekly | up to 12 h | phone verification needed for GPU |
| Google Colab (free) | T4 usually, not guaranteed | unpublished | up to 12 h, idle disconnects | capacity-dependent; no background run |
| Lightning AI | T4/L4/A100… | up to 50 GPU h once (30 credits; 25 need a card) | Studio restarts every 4 h | one-time credits |
| HF ZeroGPU | RTX Pro 6000 | daily quota | 60 s per call | Spaces demos only, not a batch job |
| Paperspace Gradient | M4000 8 GB | unpublished | 6 h | legacy product |
| SageMaker Studio Lab | T4 | 4 h per 24 h | — | closed to new accounts since 30 Jul 2026 |

Runtime basis: the measured CPU run in `artifacts/eval/decoding_multi_beams4.json`
is ~152 s per document at 4 beams (112 s summarisation, 40 s cite-and-verify).
193 documents is ~8 h on that CPU. A T4 is typically 8–15× faster on BART-base
generation, so budget **roughly 35–60 min per model, 2.5–4 h for four models**,
well inside one Kaggle session and the weekly quota. Measure the first model
before assuming it.

### Kaggle walkthrough

1. kaggle.com → **Code → New Notebook**. Right panel: **Accelerator = GPU T4 ×2**,
   **Internet = On**, **Persistence = Files only**.
2. First cell, confirm the GPU:

```python
!nvidia-smi
```

3. Clone and install (the repo is `https://github.com/Phyboc/Legal-Document-Summarizer`;
   if it is private, add a Kaggle secret named `GITHUB_TOKEN` and clone with it):

```bash
!git clone https://github.com/Phyboc/Legal-Document-Summarizer.git /kaggle/working/legal
%cd /kaggle/working/legal/LegalDocumentSummarizer/Legal-Document-Summarizer/legal-doc-intelligence
!pip install -q -r requirements.txt
!python -m spacy download en_core_web_sm
```

The first document also downloads the shared Cross-Encoder and the NLI model used
by Cite & Verify, so the smoke test needs Internet on.

4. Confirm the frozen detector, build the subset, and smoke-test on two documents
   before spending GPU time:

```bash
!python scripts/freeze_outcome_detector.py --check
!python scripts/run_outcome_comparison.py subset
!python scripts/run_outcome_comparison.py run --models facebook/bart-base --limit 2
```

5. Run the models. `run` skips a model whose output file already exists, so a
   dropped session resumes by re-running the same cell:

```bash
!python scripts/run_outcome_comparison.py run --models \
    facebook/bart-base \
    fakechamp24/legallens-bart-base \
    fakechamp24/legallens-bart-base-e3-outcome
```

6. Report:

```bash
!python scripts/run_outcome_comparison.py report
!cat reports/outcome_comparison.md
```

7. **Save & Run All (Commit)** executes the notebook with the tab closed, up to
   the 12 h session limit. Add `reports/` and `artifacts/outcome_comparison/` as
   notebook outputs so the run files come back with the commit.

Model downloads (~1.6 GB for three BART-base checkpoints) are cached only for the
session. On a fresh session the install and downloads repeat.

## 5. Models available right now

| Desired | Model id | Status |
|---|---|---|
| zero-shot | `facebook/bart-base` | available |
| e3 (3 epochs) | `fakechamp24/legallens-bart-base` | available; its model card says 3 epochs, chunk ROUGE-1 38.74 — the e3 numbers |
| e3 + outcome data | `fakechamp24/legallens-bart-base-e3-outcome` | available; the deployed default |
| e1 (1 epoch) | — | **not on the Hub and not in this workspace**; the local `models/legallens-bart-base-e1` checkpoint is gone |
| unknown | `fakechamp24/legallens-bart-base-outcome` | no model card; provenance unverified, so it is excluded until identified |

To include e1, upload the checkpoint from the machine that trained it (it is
~560 MB):

```bash
huggingface-cli upload <your-account>/legallens-bart-base-e1 \
    models/legallens-bart-base-e1 . --repo-type model
```

then add that id to `--models`. The runner records the Hub revision SHA, so the
exact weights used are pinned in the output file.

## 6. Statistics

- **Bootstrap CI**: percentile interval over documents, 5,000 resamples, seed
  20261202, run separately for presence and order recall, and for paired
  differences (same resampled documents for both models).
- **Presence**: exact McNemar on the discordant documents (`a_only` / `b_only`),
  two-sided binomial at p = 0.5.
- **Order recall**: exact sign test on the per-document recall differences, ties
  excluded.
- **Multiplicity**: Holm correction across all model pairs, reported next to the
  raw p.
- Presence answers "does it state the order at all"; recall answers "how much of
  the order's wording survives". A model can win one and lose the other; report
  both.

These tests treat documents as independent, which they are not (shared courts,
eras, drafting styles). Read a Holm-adjusted p as a screen; a difference worth
acting on should also show a paired interval that excludes zero and a consistent
direction across document subsets.

## 7. What to send back

From the GPU host: `reports/outcome_comparison.md`, `reports/outcome_comparison.json`,
and `artifacts/outcome_comparison/runs/*.json`. The run files carry the pinned
settings, so the table can be audited without rerunning anything.

## Status

- Frozen at `outcome-detector-v1`; subset built locally (193/1070).
- No GPU run yet: this machine is CPU-only and the fine-tuned checkpoints are not
  present locally. `run` and `report` are implemented and exercised end to end
  with stubbed model outputs; real generation has not been executed.
