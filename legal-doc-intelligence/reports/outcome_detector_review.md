# Outcome-detector review: 46 flagged sentences read by hand

**Corpus:** the first 100 IN-ABS **test** reference summaries (`test[:100]`), the
same documents the evaluation uses. Every sentence the detector flagged as a
disposition before this review was read, along with the lower-court-history
flags. No model was loaded and no generation was run; only the rule-based
detectors changed.

This was the first real task for `src/eval/outcome_preservation.py`: the harness
showed the summary scored as "outcome present" on text that only recites a lower
court's order, and the detector flagged statutory quotation and reasoning as
orders. Both inflated the outcome signal.

## What was read

Of the 46 disposition-flagged sentences:

| Class | Count | Examples |
|---|---:|---|
| Statutory text / reasoning / facts (not an order) | 16 | "the court **may pass a decree** for eviction in any such suit"; "**no decree** for eviction **shall be passed**"; "the purchaser **would be liable to pay** excise duty"; "there is no valid reason to **award compensation**"; "except where it **is remitted** in whole or in part"; "even an equal participant ... **is allowed relief**" |
| Lower court's order recited as history | 17 | "The **High Court** ... **allowed** the petition"; "the **trial Judge** ... **acquitted** the respondent"; "the **Additional District Judge passed** a decree" |
| This court's own order language | 13 | "the judgment and order of the High Court **is set aside**"; "**Order** for payment ... **is declared invalid**"; "the same **is upheld**"; "the petition **is disposed of**" |

The 13 order-language sentences are not all clean: 7 are unambiguous final
orders; 6 are ambiguous and were deliberately left flagged — an interim rent
direction, a procedural "applications were dismissed for non prosecution", a
HELD paragraph on liability, a prior-appeal remand, a narrative "the decree ...
was maintained", and a conditional "the view ... shall stand affirmed". The
detector is a heuristic; the harness reports presence/recall, not certainty.

The lower-court flags (75 after the change) include long reasoning sentences
that merely mention the High Court near a court verb. History is therefore an
**upper bound**: `history_only` in the harness means "no sentence of this
court's own order was found, and a lower-court recital was", not "the model is
definitely reciting history".

## Rule changes

`src/data/section_detector.py`:

- **Decree:** a decree counts only when a court actually passed or granted one
  (`passed ... decree`, `decree ... was/is passed|granted|maintained|upheld`).
  "may pass a decree", "no decree shall be passed", "passing of a decree",
  "compromise decree for partition" and "obtained a decree for money" no longer
  match.
- **Liability:** `liable to pay/refund/compensate` requires a copula
  (`is|are|held ... liable`), so "would be liable", "was not liable" and
  "sought to make him liable" (statute/pleading) do not match.
- **Award:** only a passed award (`awarded compensation`, `award of
  compensation`); "no valid reason to award compensation" no longer matches.
- **Declared invalid/void:** excludes the "be declared" form ("could be declared
  void" is a statement of what the law permits); past court acts still match.
- **Remitted:** requires `remitted to` (a court), not tax "remitted in part".
- **Disposed of:** recognised through the present/passive form
  (`is/are/stands disposed of`), not through "shall be disposed of within a
  period" (an administrative rule).
- **Order accordingly:** must close the sentence; "under the said order
  accordingly continued in service" no longer matches.
- **Lower-court history:** now requires a court reference and a court-action verb
  within the same clause, in either order ("the High Court dismissed ...", "was
  dismissed by the trial court"). Bare past copulas ("the suit was filed before
  the trial court") and incidental mentions ("the High Court ... observed")
  no longer count. "trial judge", "civil/subordinate judge" and "learned Single
  Judge" were added; "should have dismissed" (a counterfactual) is excluded.

## Measured effect (test[:100], rule-based only)

| | before | after |
|---|---:|---:|
| disposition-flagged sentences | 46 | 30 |
| of those, statutory/reasoning false positives | 16 | 0 known |
| documents with an operative reference | 23 | 11 |
| e3 Lawyer: scorable documents | 23 | 11 |
| e3 Lawyer: outcome presence | 30.43% | 9.09% |
| e3 Lawyer: history-only | 43.48% | 45.45% |
| e3 Lawyer: dropped | 26.09% | 45.45% |
| e3 Lawyer: order recall | 18.10% | 1.73% |

All 16 removed disposition matches were checked by hand: none was an order.
The three sentences that moved to history (`test_00075`, `test_00085`,
`test_00090`) are lower-court decisions. No real order changed classification in
the other direction, and the two false "newly operative" hits introduced during
tightening ("should have been Passed", "allowed by the learned Single Judge")
were fixed before these numbers were taken.

The e3 percentages are **not comparable to earlier reports**: the denominator
fell from 23 to 11 documents because 12 documents only ever had a statutory or
lower-court sentence standing in for their outcome. Read the drop as a
denominator correction plus e3's own history recitals, not as a regression
caused by a model change (no model ran).

Validation: `python -m pytest -q` → 163 passed, 1 skipped (the
learned-model-vs-rules test that needs the `review/` gold sheets). The new
regression tests pin every removed false-positive form and the history
corrections to corpus sentences.
