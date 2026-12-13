# Prompts for Claude Code

Paste PROMPT 1 into Claude Code (terminal in VS Code, opened in this `thesis/` folder).
The four blanks from "Thesis pipeline" are filled in with your answers.

---

## PROMPT 1 (setup + PLAN.md, no code yet)

You are setting up the full training codebase for my CS master's thesis
"Buried Verdicts". Work in this repo. Read `CLAUDE.md`, `docs/PROTOCOL.md`,
`docs/OPEN_QUESTIONS.md` and `docs/ANNOTATION_GUIDELINES.md` in full before writing anything.

## Research question
I am studying when sentence-level sentiment aggregation fails in long reviews
with conflicting opinions (dilution), and how the position of the verdict
sentence affects whole-review models (position bias). For every sentence, the
code must keep: its index in the review, its relative position
(index / n_sentences), the review's product id (parent_asin), the star rating,
and the verdict label (index or none). Evaluation must slice metrics by verdict
position and by how much the sentences inside one review disagree.

## Fixed constraints
- Dataset: Amazon Reviews 2023, Video_Games category (~4.6M reviews), filtered
  to reviews with >= 25 sentences; raw files uploaded once to Drive under
  MyDrive/thesis/data/raw/ (laptop copy in ~/thesis-data/raw/).
- Weak labeller: nlptown/bert-base-multilingual-uncased-sentiment scores every sentence as
  predicted stars; the sentence closest to the review's real stars is the pseudo verdict.
- Backbone for the verdict detector: siebert/sentiment-roberta-large-english (SiEBERT,
  RoBERTa-large). Use gradient accumulation if a T4 runs out of memory.
- Two training stages, both for the verdict DETECTOR (decided; there is no MLM stage):
  (A) weak-supervision training on ~20,000 reviews whose verdict sentence is
      guessed by the star heuristic (sentence closest to the star rating), not
      chosen by a person. No human review and no human-fold product enters this
      pool (configs/stage_a_weak.yaml);
  (B) fine-tuning on ~500 human-annotated reviews, 5-fold CV grouped by product,
      initialised from stage A, plus the ablation without stage A
      (configs/stage_b_human.yaml). Test folds use human labels only.
- Comparisons (protocol C, D, E): off-the-shelf cardiffnlp/twitter-roberta-base-sentiment-latest
  sentence classifier +
  equal-weight aggregation; last-sentence, max-confidence and LLM-finder baselines;
  a sentiment-capable Longformer and 2–3 LLMs under the movement conditions.
- Training runs on Google Colab (T4, sessions die without warning). I develop
  on a Mac M5 in VS Code (Apple Silicon: MPS, no CUDA). The smoke test runs on CPU.
- GitHub is the only channel between laptop and Colab. Never ask me to paste
  code into a Colab cell.
- Python 3.12 (same as Colab), PyTorch, HuggingFace transformers + datasets.

## Non-negotiable contracts
### 1. One entrypoint
`python -m src.train --config configs/<name>.yaml [--set key=value ...]`
runs both stages. The stage is a config field. Config loading merges
`configs/base.yaml` with the named config, then applies `--set` overrides,
then writes the fully resolved config to the run directory.

### 2. Checkpoints that actually resume
Implement in `src/checkpoint.py`:
- Save every `save_every_steps` optimiser steps AND at the end of every epoch.
- A checkpoint contains: model state_dict, optimiser state, LR scheduler state,
  AMP GradScaler state, global_step, epoch, samples_seen, the resolved config,
  a hash of that config, python/numpy/torch/cuda RNG states, the data sampler's
  position, and the W&B run id if used.
- Write atomically: `<name>.tmp` then `os.replace` to `<name>.pt`.
- Keep `last.pt`, `best.pt` (configured val metric) and the last `keep_last_k` step checkpoints.
- `--resume auto` is the default: resume from `RUN_ROOT/<run_name>/last.pt` if it exists.
  Re-running the identical command must continue the run, never restart from step 0.
- On resume, verify the config hash; refuse with a clear error unless `--force-resume`.
- Save to local disk first, then copy to Drive.

### 3. Paths that work in both places
`src/utils/paths.py` resolves DATA_ROOT and RUN_ROOT: Colab (detected via
`/content/drive` or COLAB_RELEASE_TAG) -> `/content/drive/MyDrive/thesis/{data,runs}`;
laptop -> `~/thesis-data` and `~/runs`. Both overridable by env vars. No absolute paths elsewhere.

### 4. Logging
Every run writes `RUN_ROOT/<run_name>/metrics.jsonl` (step, epoch, split, metrics),
plus `config.yaml`, `git_sha.txt`, `env.txt`. W&B optional, resumes the same run id.

### 5. Notebooks are thin
`notebooks/00_stage_a_weak_colab.ipynb` and `01_stage_b_human_colab.ipynb` (already
scaffolded) contain only: mount Drive, clone-or-pull (token from Colab Secrets),
pip install, GPU info, one CLI cell with `--resume auto`, a tail-metrics cell.

### 6. It must run on my laptop first
`scripts/smoke.sh` runs both stages ~20 steps on a 50-example slice on CPU with
`configs/smoke.yaml`, and asserts a checkpoint is written, killed and resumed to
the same step; then runs `tests/test_invariants.py`. Also as a pytest test.

## How to work
1. First write `PLAN.md`: module breakdown, config schema, checkpoint dict schema,
   and which items in `docs/OPEN_QUESTIONS.md` block which module. Stop there and
   wait for my review. Do not write implementation code yet.
2. After I approve, implement in this order, committing after each: utils and
   paths -> checkpoint + tests -> tests/test_invariants.py on fixtures -> data
   (filter with per-criterion counts) -> models -> train loop -> evaluate ->
   notebooks -> smoke test. Run the tests after each step.
3. Keep `README.md` current with the exact commands.
4. Ask me rather than guessing whenever a choice affects the experiments
   (segmenter, long-review tokenisation, weak-label rule, split policy, anything
   in OPEN_QUESTIONS). Guessing silently on those costs me weeks.

---

## PROMPT 2 (after the pipeline runs)

`docs/PROTOCOL.md` holds the agreed experimental protocol, sections A-J.
Read it in full, then:
1. Complete `configs/experiments/` (b_cv, c_equal_weight, d_baselines,
   e_movement, e2_remedy, h_token_audit, i_llm, j_pilot): every parameter the
   protocol fixes; keep `# TO CONFIRM` items as questions to me.
2. Make `tests/test_invariants.py` cover the six invariants (A, B, C, E2, F, H),
   including B's shuffle leak test and C's exactly-zero flip rate.
   Small fixtures, no GPU. They run in `scripts/smoke.sh`.
3. Write `src/evaluate.py`: per experiment, the metrics the protocol lists, 95%
   bootstrap intervals, the paired bootstrap on verdict-move minus control-move,
   and the E2 success criterion.
4. Then one thin notebook per experiment, `--resume auto`.
Where the protocol is ambiguous, list the ambiguities and ask me; do not resolve
them yourself. Where something is awkward to implement, implement it anyway and say why.
