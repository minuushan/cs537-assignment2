# Infix to postfix with small transformers

## Reproduce
    pip install torch
    python test_data.py          # generator vs independent reference converter
    python train.py              # all 22 first round runs; finished runs are skipped on restart
    python followup.py           # 2 follow up runs on digit length coverage

## Fixed settings
d=128, 4 heads, 3+3 layers (encoder-decoder) or 7 layers (decoder-only), FFN 4d, pre-norm,
sinusoidal positions, character tokens, AdamW (lr 1e-3, betas 0.9/0.98, weight decay 0.01),
5% linear warmup then cosine, 8000 steps, batch 128, gradient clip 1.0.
Seeds: training data 0; evaluation sets 12345+split index; validation 999;
model initialisation and batching 0 (1 and 2 for the repeat runs). Per-run changes: `runs()` in train.py.

## Comparison conditions
Architectures are matched on parameter count, training steps, batch size and training examples,
not on wall-clock compute. Wall-clock time per run is logged.

## Correctness and separation
Exact match of the full output string; "structure" also reports the match after replacing every
number with N. Test examples are unique, and any training example whose whitespace-free input or
postfix output appears in an evaluation set is rejected.

## Grammar choice
Unary minus binds tighter than * and /, so -2*3 becomes `0 2 - 3 *`.
