"""Machine-checkable invariants from docs/PROTOCOL.md. Claude Code writes these
BEFORE the model code, on small fixtures, no GPU. They run in scripts/smoke.sh.

1. B     Permuting sentence order leaves every sentence score and the top-1 sentence bit-identical.
2. C,E2  Equal-weight and verdict-weighted aggregation give an identical label under all seven
         movement conditions: flip rate exactly 0.0 (no tolerance).
3. C     The sentence list after a move is a permutation of the list before it (same multiset).
4. A,B   Product-ID intersection is empty: weak pool vs every human fold; train vs test in every fold.
5. H     Every review fits its model's context window under its own tokenizer; every sentence < 512 for RoBERTa.
6. F     No LLM-produced label in any test fold; provenance counts sum to the training-set size.
"""
