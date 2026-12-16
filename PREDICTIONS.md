# Predictions, recorded before any training run

Date: 2026-12-15. Status at time of writing: the code had only been checked with unit tests
and 8-step smoke runs (all accuracies 0). No trained result had been observed.

Metric: exact match of the whole postfix string (greedy decoding), 500 examples per split.

## P1. Encoder-decoder vs decoder-only under data sparsity
(runs data_*_{3k,10k,30k}, base_*_100k, and seeds 1-2 at 10k; parameters matched within 0.1%)
- At 100k training examples the two are within 3 points on `id`.
- At 10k, encoder-decoder beats decoder-only by at least 5 points on `id`, averaged over 3 seeds.
- Reason: the encoder reads the whole source bidirectionally and cross-attention gives a direct
  route for copying, while decoder-only must learn both from one causal stream.

## P2. Held-out stacked unary minus (runs hold_*_nostack vs base_*_100k)
- Without stacked unary minus in training, exact match on `stack2` is below 50%
  and on `stack5` below 10%, for both architectures.
- With stacks of depth 1-3 in training, `stack2` and `stack3` are above 80%,
  while `stack5` is at least 30 points lower than `stack3`.
- Reason: each minus needs a matching `0` before the operand and `-` after it, which is
  counting; a model that never saw two in a row has no reason to learn to count them.

## P3. Tokenization (runs base_encdec_100k, tok_chunk2, tok_chunk3)
- Character tokens beat 3-digit chunks by at least 5 points on `id`, and also win on `long_num`.
- Reason: canonicalization removes leading and trailing zeros, which shifts chunk boundaries,
  so the output chunks often differ from the input chunks.
