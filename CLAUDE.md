# Thesis codebase

## What this is
"Buried Verdicts": sentence-level sentiment aggregation in long reviews
(>=25 sentences, Amazon Reviews 2023, Video_Games). We test whether aggregation
fails when a review carries a single "verdict" sentence (dilution), and whether
the verdict's POSITION changes what whole-review models predict (position bias).
Three families are compared: off-the-shelf RoBERTa per sentence + equal-weight
aggregation, Longformer zero-shot, an LLM zero-shot. The remedy is a fine-tuned
SiEBERT verdict detector (stage A: ~20k pseudo-labels, the sentence whose
nlptown predicted stars are closest to the review's stars; stage B: 5-fold CV on 500 human reviews) + verdict-weighted aggregation.

## Before you implement anything
Read `docs/PROTOCOL.md`. It is the agreed experimental protocol, sections A-J
(from "updated plan perplexity", 2026-12-13). Do not change the protocol to make the code simpler:
if the code cannot do what a section says, stop and tell me.
Open decisions are listed in `docs/OPEN_QUESTIONS.md`. Never resolve one of
them silently; ask me.

## Hard contracts
- One entrypoint: `python -m src.train --config configs/<name>.yaml [--set k=v]`
- Checkpoints: see `src/checkpoint.py` and the pipeline rules in README.
  `--resume auto` is the default and must continue a run, never restart it.
  Atomic writes (.tmp then os.replace), save local then copy to Drive.
- Experiments are configs, never edited source. A new experiment is a new
  YAML in `configs/experiments/`, never an `if` in the training loop.
- Grouping: reviews are grouped by PRODUCT (`parent_asin`) everywhere. No
  product may appear in both the weak-label pool and any human fold, or in
  both train and test.
- Test sets use HUMAN verdict labels only. Weak labels are for training only.
- Paths only via `src/utils/paths.py` (DATA_ROOT, RUN_ROOT). No absolute paths.
- The invariants in `tests/test_invariants.py` run as part of the smoke test.
  If one fails, that is a bug, not a result. Never report a number from a run
  whose invariants failed.

## Files
- `docs/PROTOCOL.md`: the protocol (A-J)
- `docs/OPEN_QUESTIONS.md`: decisions waiting for me
- `docs/ANNOTATION_GUIDELINES.md`: what a verdict sentence is
- `configs/experiments/`: one config per experiment, named for its section
- `RESULTS.md`: run log, append one line per completed run
