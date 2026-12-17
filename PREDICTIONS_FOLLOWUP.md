# Follow-up prediction, recorded before the follow-up runs

Date: 2026-12-17. Written after seeing the results of the first 22 runs, before either run below.

## Surprising observation
Every first-round model scored 4% or less on `long_num`, although `id` reached 100% for some.

## Proposed explanation
Training never contained long numbers (canonical outputs had at most 3 integer and 2 decimal
digits), so the models did not learn to copy a number of arbitrary length. In the errors
inspected, predicted numbers are usually cut short.

## Runs
Encoder-decoder, otherwise identical to base_encdec_100k (seed 0, 8000 steps, 100k examples).
Only the digit lengths in the training data change. Evaluation sets are unchanged.
- A, full coverage: 1-9 integer digits, 1-6 decimal digits
- B, partial coverage: 1-5 integer digits, 1-3 decimal digits (still shorter than `long_num`)

## Prediction (exact match)
- A: `long_num` at least 70%, and `id` at least 97%.
- B: `long_num` below 10%.

If A stays low, missing lengths are not a sufficient explanation. If B also does well, the
models can extrapolate from a wider range of lengths, and the explanation needs revising.
