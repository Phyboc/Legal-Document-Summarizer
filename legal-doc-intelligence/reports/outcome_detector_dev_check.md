# Outcome detector: dev-split check

The outcome detector was tightened on `test[:100]` (see
`reports/outcome_detector_review.md`). This is the follow-up on the **dev
(validation) split**: a false-positive check on sentences the detector flags,
and a false-negative check on reference summaries whose final order it might
miss. No model was loaded and nothing was regenerated.

Dataset: `percins/in-abs`, `validation`, 712 documents, 17,349 reference
sentences (2,2 average per document). All counts are for reference summaries,
not model output.

## Method

`scripts/audit_outcome_detector.py` walks every reference sentence and records,
per sentence:

- `is_disposition` (the detector),
- `is_operative_order` (detector minus lower-court history),
- an **independent** outcome cue from `scripts/audit_outcome_survival.py`
  (`is_outcome_cue`), deliberately not the detector's own patterns.

Two review queues come out of that:

- **False positives** - flagged by the detector, no independent cue.
  Every one was read by hand; the cue is a filter, not ground truth (it has its
  own misses, e.g. "Appeal allowed." without a copula).
- **Reference misses** - documents whose reference has an independent cue but
  where `is_operative_order` finds nothing. Those documents silently leave the
  presence/recall denominators, so the check is whether any of them really did
  state this court's order.

The rule changes were then diffed against `HEAD` sentence by sentence, and
every added and every removed match was read.

## Numbers (validation split)

| | before | after |
|---|---:|---:|
| reference sentences flagged `is_disposition` | 206 | 211 |
| of those, no independent cue (review queue) | 79 (38.4%) | 68 (32.2%) |
| cue sentences the detector misses | 243 | 227 |
| documents with an operative reference | 112 | 114 |
| documents with a cue but no operative reference | 170 | 168 |

The 38% "no cue" share is **not** the false-positive rate. Of the 79 reviewed,
14 were genuine orders the audit cue itself missed ("Appeal allowed.",
"Allowing the Writ Petitions, ...", "the finding ... is set aside") and 6 were
ambiguous; about 59 were not this court's order.

## What the 79 false-positive candidates actually were

1. **Statutory discussion of a decree** (the largest family, ~14 sentences from
   one judgment): "the court which passed the decree" in ss. 39/144 CPC, "when
   the decree was passed", "no decree shall be passed". None is an order.
2. **Unmarked lower-court narration**: "The courts below ... passed a decree",
   "The Rent Controller passed a decree", "A preliminary decree was passed by
   the trial court", "Munsif decreed the suit". Correctly history, but the court
   was not in the lower-court list, so it scored as this court's order.
3. **Statutory entitlement / claim language**: "applications for award of
   compensation", "a tenant entitled to compensation under section 3",
   "the assessee was entitled to interest".
4. **Negated or purpose phrasing**: "has not already declared invalid",
   "In the result, a candidate ... will have an advantage",
   "the policy ... is directed to safeguard".

## Reference false negatives

The 170 cue-but-no-operative documents were too many to read in full; the first
55 were read (deterministic prefix - a sample, not a rate). Four stated a real
order that `is_operative_order` missed:

- "Held, that the petition was wholly misconceived, and must be dismissed."
- "Held, that the present petitions were premature and must be dismissed."
- "Held, that the appeal preferred by the appellant was allowed and the
  conviction and sentence passed were set aside."
- "The Writ Petition filed by the respondent under Article 226, was allowed."

The first three are now caught. The fourth is the deliberately unfixed family:
material between the case subject and its copula ("filed by ... was allowed").
In the remaining 51 documents the cue was matching lower-court history
("The suit was dismissed by the High Court"), statutory text, or reasoning, so
excluding them is correct.

The other large unfixed family is the reporter header **"Dismissing the
appeal, HELD: ..."**. A pattern for it matches 365 reference sentences, which
is too wide a change to make without its own review; it is recorded here rather
than guessed at.

## Rule changes

Each change came from a hand-verified match in the queues above.

**False positives removed**

- `passed/granted/gave ... decree`: excluded "which passed" (competence rules
  in ss. 39/144 CPC).
- `award of compensation/damages/costs/interest` dropped; only the past-tense
  act (`awarded ...`) counts. "Applications for award of compensation" is a
  claim, not an order.
- `declared invalid/void/...`: also excludes "not declared", "not yet declared",
  "not already declared".
- `in the result`: now requires a disposition verb later in the sentence, so
  "In the result, a candidate ..." is reasoning again.

**Lower-court history extended**

- Court list adds `courts/court below`, `Munsiff/Munsif`, `Rent Controller`,
  `Revenue Court`, `Sub Judge`.
- New passive form: "a preliminary decree **was passed by** the trial court",
  "the suit **was dismissed by** the High Court".
- `directed` and `ordered` are court-action verbs, so "the High Court directed
  ..." is history.
- "is directed" now counts as final-order wording even when a lower court is
  named: "The High Court **is directed** to issue directions" is this court's
  order, not a recital.

**Orders added**

- A modal order with a predicate before it: "the petition was wholly
  misconceived, **and must be dismissed**". The gap cannot cross a new subject
  pronoun, so "any claim ... they must be bound" does not match.
- Directions to act, not only money: "is/are directed/ordered to <any verb>".
  Present tense only - "was directed to" is a recital of what a party was told.
- Conviction forms with a gap: "the conviction **of the appellants must be**
  set aside"; "cannot be set aside" is excluded.

## Verification of the diff

- 21 matches added: 17 are orders, 1 is a lower-court recital now routed to
  history correctly, 3 are residual false positives (a quaere "claim must be
  dismissed", a purpose clause "policy ... is directed to safeguard", a
  conditional "if the petitioners are directed to contest").
- 16 matches removed: all 16 are statutory text, reasoning, or a claim about an
  award - none was an order.
- `pytest -q`: 167 passed, 1 skipped (the gold-sheet test that needs an absent
  `review/` directory). New regression tests in
  `tests/test_outcome_preservation.py` pin the added orders and the removed
  false positives.

## Limits

- The audit cue is not ground truth. It misses copula-less orders ("Appeal
  allowed.") and counts some history; the percentages above are review-queue
  sizes, not accuracy.
- The false-negative review is the first 55 of 170 documents, so it is a
  qualitative check of families, not an estimate for the split.
- Dev numbers are not comparable with the `test[:100]` figures in
  `reports/outcome_detector_review.md`: different split, and the denominators
  are references with an operative sentence.
- No model ran, so no summary-level effect is measured here.

## Reproduce

```bash
# audit (writes JSON + review CSVs); the checked-in run is dev_after, the
# pre-change run produced with HEAD's detector is dev_before
python scripts/audit_outcome_detector.py --split validation --label dev-after \
    --output_dir reports/outcome_audit/dev_after

# detector tests only
python -m pytest tests/test_outcome_preservation.py -q
```
