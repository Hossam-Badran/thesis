# PLAN.md: implementation plan

**Approved 2026-12-13** with these decisions: N4 option (b), inner product-grouped validation from the 4
training folds for best.pt and the none threshold, plus a product-grouped weak-label validation split for stage A;
N6 fresh linear scorer; single entrypoint for every stage; N1–N10 appended to `docs/OPEN_QUESTIONS.md`
(plus N11, split sizes); §11 fixes done; raw data now in `~/thesis-data/raw/`.

Written 2026-12-13 from `CLAUDE.md`, `CLAUDE_CODE_PROMPT.md` (PROMPT 1), `docs/PROTOCOL.md` (A–J),
`docs/OPEN_QUESTIONS.md`, `docs/ANNOTATION_GUIDELINES.md` and the existing scaffold.
Nothing here changes the protocol. Where the protocol or the open questions leave a choice open,
it is listed in §9/§10 as a question, with a *proposal* only where you asked for one.

---

## 1. Pipeline at a glance

Everything runs through `python -m src.train --config <yaml> [--set k=v] [--resume auto|never] [--force-resume]`.
The config field `stage` selects what runs. Each stage reads artefacts from `DATA_ROOT`/`RUN_ROOT`
and writes artefacts that are safe to resume.

| # | `stage` | Protocol | Reads | Writes | Runs on |
|---|---|---|---|---|---|
| 1 | `prepare` | A, H | `DATA_ROOT/raw/Video_Games.jsonl` | `processed/corpus.parquet` (segmented, filtered), `processed/filter_counts.json`, `processed/kept_vs_discarded.json` | laptop or Colab CPU |
| 2 | `reserve_split` | A, B, G | corpus | `processed/human_reserve.parquet` (products held out for annotation), `processed/weak_pool.parquet` (disjoint products), `processed/split_manifest.json` (product lists + hashes) | CPU |
| 3 | `annotation_export` / `annotation_import` | G | human_reserve, annotator CSVs | annotation sheets (stars hidden if Q20=yes), `annotations.csv`, kappa report | CPU |
| 4 | `weak_label` | A | weak_pool | `processed/weak_labels/shard_*.parquet` (nlptown per-sentence star distribution + chosen index) | Colab GPU, sharded + resumable |
| 5 | `weak_pretrain` | A | weak_pool + weak labels | `runs/<name>/{last,best}.pt` | Colab T4 |
| 6 | `human_finetune` | B | annotations, folds, optional stage-A ckpt | one run per (fold, seed, init) | Colab T4 |
| 7 | `predict` | B–E2, I | test folds + any model | `runs/<name>/predictions/*.parquet` (sentence scores, whole-review predictions, LLM raw answers), cached per item | Colab / API |
| 8 | `experiment` | C, D, E, E2, H, I, J | predictions | `runs/<name>/report.json` + tables; `RESULTS.md` line printed for you to append | CPU |

`src/train.py` dispatches through a registry dict `STAGES = {"prepare": ..., ...}` and
`EXPERIMENTS = {"c_equal_weight": ..., ...}`. A new experiment is a new YAML that names a registered
analysis plus parameters. The training loop has no experiment-specific `if`.

Decided: the same single entrypoint is used for non-training stages too, so every
step gets the same config resolution, run dir, logging and resume. `python -m src.evaluate --run <name>`
would only recompute reports from saved predictions, with no model calls.

## 2. Module breakdown

| File | Responsibility | Protocol | Blocked by (see §9) |
|---|---|---|---|
| `src/utils/paths.py` | `DATA_ROOT`, `RUN_ROOT`, `LOCAL_RUN_ROOT`, `REPO_ROOT`. Config paths use prefixes `run:`, `data:`, `repo:`; a bare relative path is refused. Colab if `/content/drive` exists or `COLAB_RELEASE_TAG` is set → `/content/drive/MyDrive/thesis/{data,runs}`, local scratch `/content/runs_local`. Laptop → `~/thesis-data`, `~/runs`. Env vars override. `resolve("runs/x/best.pt")` helper for config paths. | contract | – |
| `src/utils/config.py` *(new)* | Merge base → named → `--set` (dotted keys, YAML-typed values). `${DATA_ROOT}` interpolation. Validate required keys per stage. Canonical JSON + sha256 **config hash** that excludes keys which do not change results (`paths`, `resume`, `logging`, `checkpoint.keep_last_k`, `checkpoint.save_every_steps`). This matters because paths differ between laptop and Colab. | contract | – |
| `src/utils/seeding.py` | Seed python/numpy/torch/cuda/mps. `get_rng_state()` / `set_rng_state()`. | contract | Q7 (values only) |
| `src/utils/logging.py` | `metrics.jsonl` (one JSON object per line: step, epoch, split, metrics, time), `config.yaml`, `config_hash.txt`, `git_sha.txt` (+ dirty flag), `env.txt` (python, torch, transformers, CUDA, GPU, pip freeze). W&B optional, resumes the same id. | contract | – |
| `src/checkpoint.py` | See §4. Atomic save, last/best/keep-last-k, local→Drive copy, resume discovery, hash check. | contract | – |
| `src/data/segment.py` | `segment(text) -> list[str]` (one segmenter, version pinned and written into the corpus metadata). Sentence records. **Movement op** `move(review, uid, target) -> review`, which only permutes the stored list and never re-segments. Middle index rule. | A, C, E | **Q1**, Q12, Q13, new N1 |
| `src/data/corpus.py` | Stream the raw jsonl, build `review_id`, dedup, segment (multiprocess, sharded, resumable), ≥25-sentence filter, **count after each criterion**, kept-vs-discarded stats (rating, length, helpful votes, verified, year). Product-grouped reservation and weak pool. Fold assignment. | A, B, H | **Q1, Q2, Q3**, Q5, N1, N2, N3, N5 |
| `src/data/splits.py` *(new, step 4)* | Stage `reserve_split`: 1,100 reserved reviews (one per product, equal per star, interleaved `reserve_rank`), weak pool from the other products (sampling N12), product-grouped folds (N3) and inner validation (N4 decided, size N11). | A, B, G | N3, N11, N12 |
| `src/data/weak_labels.py` | nlptown → per-sentence p(1..5) → predicted stars → argmin \|pred − stars\| → tie-break. Stores the full distribution so the rule can be re-derived without re-scoring. | A | **Q4, Q5** |
| `src/data/sampler.py` *(new)* | `ResumableSampler` (moved out of datasets.py; needed by step 2). | A, B | – |
| `src/data/datasets.py` | `ReviewDataset` (one item = one review = list of sentences + target index/none + provenance). Collator flattens the sentences of a batch of reviews. | A, B | Q8 (how `none` reviews enter the loss) |
| `src/models/encoder.py` | Load backbone (SiEBERT / tiny test model). `init_from` loads a stage-A checkpoint's model state only. Gradient checkpointing switch. | A, B | N6 |
| `src/models/heads.py` | `VerdictScorer` (N6 decided: SiEBERT's sentiment head dropped): encoder(sentence) → `<s>` vector → fresh linear → one scalar. No position ids beyond the sentence's own tokens, no cross-sentence context. Review softmax over its sentences. `SentenceSentiment` wrapper for cardiffnlp (returns p_neg, p_neu, p_pos). | A, B, C | Q8, N6 |
| `src/models/longformer.py` *(new)* | Whole-review sentiment with a sentiment-capable Longformer, 4096 window. | E | **Q15** |
| `src/models/llm.py` *(new)* | Provider-agnostic client. Records model id/version, date, temperature. Disk cache keyed by hash(model, prompt variant, condition, review, run idx), so a dead session never repeats a paid call. Two tasks: (a) whole-review sentiment, (b) "name the verdict sentence". Parse → label or `unparseable`. | D, E, I, J | **Q22, Q23, Q24** |
| `src/aggregate.py` | `equal_weight(scores)`, `verdict_weighted(scores, detector_probs, w)`, `last_sentence`, `max_confidence`. **Order-invariant by construction** (§6). | C, D, E2 | **Q9, Q10, Q11** |
| `src/annotation.py` *(new)* | Export sheets (sentences numbered from 0, stars hidden per Q20), import + validate CSVs, Cohen's kappa (unit per Q17), raw agreement, index-vs-none confusion, resolution file. | G | Q17, Q18, Q20, N8 |
| `src/train.py` | CLI, stage registry, training loop for A/B (AMP fp16 on T4, grad accumulation, grad clipping, scheduler, eval, checkpointing). | A, B | Q6, Q8, N4 |
| `src/evaluate.py` | Metrics + bootstrap (§7), per-experiment analyses, slicing by position bucket and within-review disagreement. | B–J | Q9–Q14, N7 |
| `src/invariants.py` *(new)* | Checker functions for the six invariants, used by the tests AND at run time by the pipeline (so a real run can write INVARIANTS_FAILED). | A,B,C,E2,F,H | – |
| `tests/test_invariants.py` | The six invariants (§6) on fixtures, plus negative tests showing each checker catches a violation. | A,B,C,E2,F,H | – |
| `tests/test_checkpoint.py`, `tests/test_config.py`, `tests/test_smoke.py` *(new)* | Atomicity, resume, hash refusal; config merge; smoke as pytest. | contract | – |
| `tests/fixtures/` | ~50 synthetic, pre-segmented reviews (JSONL) with fake products, stars, verdicts, `none` cases, duplicate sentences, ties. The tests do **not** depend on the segmenter. | – | – |

## 3. Config schema

Merge order: `configs/base.yaml` → `--config` file → `--set`. The fully resolved config is written to
`RUN_ROOT/<run_name>/config.yaml`. Unknown keys are an error, so typos cannot silently do nothing.

```yaml
project: str
run_name: str                      # required; <stage>_<what_changed>_<value>
stage: prepare|reserve_split|annotation_export|annotation_import|weak_label|weak_pretrain|human_finetune|predict|experiment
seed: int
device: auto|cpu|cuda|mps          # auto: cuda > mps > cpu; smoke forces cpu
paths: {data_root, run_root, local_run_root}   # resolved by paths.py, excluded from hash
data:
  dataset, category, min_sentences: 25, group_key: parent_asin
  segmenter: {name, version}       # Q1
  include_title: bool              # N1
  dedup: {...}                     # Q2
  pool: weak|human|fixture
  n_reviews: int
  exclude_human_reviews: true, exclude_human_products: true   # A; enforced, not optional
  human: {n_reviews: 500, reserve_buffer: int, sampling: ..., n_folds: 5, fold: int, fold_strategy: ...}   # Q3, N2, N3
  weak_labeler: {model, rule: expected_value|argmax, tie_break: ..., drop_ambiguous: ...}   # Q4, Q5
  annotations: path (repo-relative, via REPO_ROOT)
model:
  backbone: str, head: verdict_scorer, max_sentence_tokens: 512
  init_from: null|path             # relative to RUN_ROOT
  gradient_checkpointing: bool
  none: {mode: threshold|..., threshold_source: ...}   # Q8
optim:
  lr, weight_decay, warmup_ratio, scheduler, epochs|max_steps,
  batch_reviews, grad_accum_steps, max_grad_norm, amp: fp16|bf16|off
  max_sentences_per_forward: int   # micro-batching inside a review batch (T4 memory)
loss: cross_entropy_over_sentences
eval: {every_steps|every_epoch, metrics: [...], selection: ...}   # N4
checkpoint: {save_every_steps, keep_last_k, best_metric, best_mode}
resume: auto|never
logging: {log_every_steps, wandb: bool, wandb_id: null}
experiment: {...}                  # only for stage=experiment; one schema per registered analysis
```

The existing `configs/experiments/*.yaml` keep their content. I would add `stage: experiment` and the
paths of the prediction artefacts they read. Their `# TO CONFIRM` items stay as they are.

## 4. Checkpoint schema (`src/checkpoint.py`)

```python
{
  "format_version": 1,
  "model": state_dict,
  "optimizer": state_dict,
  "scheduler": state_dict,
  "scaler": state_dict | None,     # AMP GradScaler
  "global_step": int,              # optimiser steps (after grad accumulation)
  "epoch": int,
  "samples_seen": int,             # reviews
  "sampler": {"epoch": int, "position": int, "seed": int},   # position within that epoch's permutation
  "rng": {"python", "numpy", "torch_cpu", "torch_cuda": list|None, "mps": ...|None},
  "config": dict,                  # resolved
  "config_hash": str,
  "best": {"metric": str, "value": float, "step": int},
  "wandb_id": str | None,
  "git_sha": str, "saved_at": iso8601,
}
```

- **When to save:** every `save_every_steps` optimiser steps, and at every epoch end.
- **Files:** `last.pt`, `best.pt`, `step_00001200.pt` (the newest `keep_last_k` are kept). `best.pt` holds the model weights + metadata only (no optimiser state): it is only ever used for `init_from` and evaluation, and this saves ~2.8 GB per copy for RoBERTa-large.
- **Atomic:** write `<name>.tmp` → `flush` + `os.fsync` → `os.replace(tmp, <name>.pt)`.
- **Local then Drive:** save into `LOCAL_RUN_ROOT/<run>/`, then copy to `RUN_ROOT/<run>/<name>.tmp` and `os.replace` there too. On the laptop the two roots are the same and the copy is skipped.
- **`--resume auto`:** look at `last.pt` in both local and Drive and take the one with the higher `global_step`. Local scratch is gone after a Colab death, so Drive is normally the source. If neither exists, start fresh. `--resume never` refuses to run if `last.pt` exists, so it never overwrites by accident.
- **Hash check:** on mismatch, stop with a diff of the changed keys, unless `--force-resume` is given.
- **Load path:** use `torch.load(..., weights_only=False)`, which is needed for RNG/optimiser objects, only on our own files.
- **Determinism:** on CPU (smoke), resume is tested **bit-exact** against an uninterrupted run. On GPU, exact replay is not guaranteed (cuDNN non-determinism). There we test continuity: same step, same sampler position, no repeated or skipped reviews.

Non-training stages (`prepare`, `weak_label`, `predict`) resume per shard or per item. Each finished
shard is written atomically with a `_DONE` manifest, and finished shards are skipped on resume.

## 5. Run directory

```
RUN_ROOT/<run_name>/
  config.yaml  config_hash.txt  git_sha.txt  env.txt  metrics.jsonl
  last.pt  best.pt  step_*.pt                 # training stages
  predictions/*.parquet  cache/llm/*.jsonl    # predict
  report.json  tables/*.csv                   # experiment
  INVARIANTS_OK | INVARIANTS_FAILED           # see §6
```

## 6. Invariants: how each is made true, and how it is tested

| # | Invariant | Made true by construction | Test |
|---|---|---|---|
| 1 (B) | Shuffling sentences leaves every sentence score and the top-1 bit-identical | (a) The scorer sees one sentence, with no index or neighbours. (b) **Batch composition is independent of order:** `score_sentences` sorts a review's sentences by a canonical key (length, then text, then uid) before batching. Different padded batch shapes can change GPU float results in the last bits, so order-dependent batching alone would break "identical". (c) Top-1 ties are broken by the sentence's original uid, never by its current position. | Tiny random RoBERTa; 20 random shuffles per fixture review; `torch.equal` on scores, equal top-1 uid. Also run on the real detector in `predict` for B, which writes INVARIANTS_FAILED if any review differs. |
| 2 (C, E2) | Equal-weight and verdict-weighted labels identical under all 7 conditions, flip rate exactly 0.0 | Aggregation sums with `math.fsum` (correctly rounded, so independent of order) over scores keyed by uid. | All 7 conditions × fixtures; assert flip rate `== 0.0`. |
| 3 (C) | After a move, the sentence list is a permutation of the original | `move` only does `list.pop`/`insert` on the stored list and never calls the segmenter. | Multiset equality on (uid, text); the segmenter is monkeypatched to raise if called. |
| 4 (A, B) | Product sets disjoint: weak pool ∩ every human fold = ∅; train ∩ test = ∅ in every fold | `reserve_split` removes reserved products before the weak pool is sampled. Folds are assigned per product. | Set intersections on `split_manifest.json`, and again inside `human_finetune` at load time (it refuses to train if non-empty). |
| 5 (H) | Every review fits each whole-review model's window (own tokenizer); every sentence ≤ 512 RoBERTa tokens incl. special tokens | Over-window reviews are excluded and counted (decided). | Fixture check plus the real audit in `h_token_audit`. |
| 6 (F) | No LLM label in any test fold; provenance counts sum to the training-set size | Every training target carries `provenance ∈ {human, weak_nlptown, llm}`. Test loaders accept only `human`. | Assertions on fixtures with mixed provenance. |

`scripts/smoke.sh` and `src/evaluate.py` refuse to write a `report.json` for a run directory that has no
`INVARIANTS_OK` marker. This applies CLAUDE.md's "never report a number from a run whose invariants failed".

Note on the wording in `tests/test_invariants.py` #5: it says "< 512", while protocol H says "fits within
512 tokens". I'll implement ≤ 512 *including* `<s>`/`</s>`, which is the model's real limit, unless you say otherwise.

## 7. Evaluation (`src/evaluate.py`)

- **B:** top-1 and top-3 accuracy (on reviews with a gold index), top-1 by position bucket (first, middle or last third of the **original** index / n), and `none` handling per Q8. Mean and spread over the 5 folds, plus a 95% bootstrap CI that resamples reviews across the pooled out-of-fold predictions. Main vs ablation, paired.
- **C/D:** sentiment accuracy against the gold label (Q10), and verdict top-1 per baseline vs the detector. 10k-resample paired bootstrap with the review as the resampling unit.
- **E:** flip rate per model and condition vs `original`. Net flip = verdict-move − control-move, with a paired bootstrap on the difference. LLM run-to-run agreement.
- **E2:** accuracy per position, gap (best − middle), mean, worst. Success criterion as fixed in the protocol, with paired bootstrap. Dilution gain (verdict-weighted − equal-weight). Inference cost (wall-clock, GPU type, tokens, $ for APIs).
- **H:** counts after each filter, kept-vs-discarded comparison, token-length distribution per whole-review tokenizer, excluded counts.
- **J:** applies the pre-registered decision rules to the CI of the net flip rate and prints which rule fired.
- **Slicing** for every metric where it applies: by verdict position bucket, and by **within-review sentence disagreement** (definition needed, N7).

## 8. Smoke test

`configs/smoke.yaml` uses `hf-internal-testing/tiny-random-roberta` on CPU, with 50 fixture reviews and
20 steps. `scripts/smoke.sh` (also `tests/test_smoke.py`) does the following:
1. Stage A run to step 20 (uninterrupted reference).
2. Same config, new name, run with `--set optim.max_steps=20`, and a test hook kills the process after the step-10 checkpoint (SIGKILL mid-run, not a clean exit).
3. Re-run the identical command. Assert it resumes at step 10 (not 0), ends at 20, and that its final weights and `metrics.jsonl` tail are bit-identical to (1).
4. Repeat with a changed config. Assert refusal, then success with `--force-resume`.
5. Stage B on fixture folds, initialised from (1)'s `best.pt`.
6. `pytest tests/test_invariants.py`.

One-time network access is needed to download the tiny model (~1 MB). After that it runs offline from the HF cache.

## 9. Which open question blocks what

Bold = blocks writing the module, not just its default values. Everything else can be built
with the value left as a required config key that has no default, so the run refuses to start until you fill it in.

| Q | Topic | Blocks |
|---|---|---|
| **1** | Segmenter | `segment.py`, `prepare`, so every real-data stage (corpus size, the 25-sentence filter, all indices) |
| **2** | Dedup | `prepare` |
| **3** | Human sampling | `reserve_split`, so the weak pool too (the weak pool cannot be drawn until the reserved products are fixed) |
| 4, 5 | Weak-label rule, ambiguous drop | `weak_label` outputs (the distribution is stored, so the rule can change later without re-scoring) |
| 6, 7 | LR/epochs/batch, seeds | real stage A/B runs (not the code) |
| **8** | `none` threshold | `heads.py` inference + the B metrics; also how `none` reviews enter the stage-B loss |
| 9, 10, 11 | Label rule, gold label, verdict weight | `aggregate.py` defaults, C/D/E2 analyses |
| 12, 13, 14 | Middle index, already-at-target, controls | `move`, E conditions |
| **15** | Longformer checkpoint | `longformer.py`, E/E2/H/J |
| 16 | Naturalness sample | E/J naturalness export |
| 17, 18, 19, 20 | Kappa unit, 0.4–0.6, 2nd annotator, hide stars | `annotation.py` |
| 21 | 2nd category | a second `prepare` config (code is category-agnostic) |
| **22, 23, 24** | LLMs, prompts, parsing | `llm.py`, D llm_finder, E, I, J; also `requirements.txt` (provider SDKs) |
| 25 | Supervisor sign-off date | J report header |

## 10. New questions found while reading (not yet in OPEN_QUESTIONS.md)

Appended to `docs/OPEN_QUESTIONS.md` as N1–N11 (N11: validation split sizes, which follows from N4).

- **N1 Title.** Amazon 2023 stores `title` separately from `text`, and titles are often verdict-like ("Great alt to pro controller"). Is the title a sentence of the review (counted toward the 25, movable, a verdict candidate), or excluded?
- **N2 Reservation size.** The weak pool must exclude every product that will ever be annotated. Protocol G may expand labels to 800–1000, and the guidelines require a *fresh* 50 if kappa < 0.4. So how many reviews (products) should be reserved up front: 500, or ~1,100? Reserving too few means a later expansion would have to retrain stage A.
- **N3 Pilot overlap and fold stratification.** Are the pilot 50 (and the extension to ~200) a subset of the 500? Should the product-grouped folds be stratified (e.g. by `none`/position bucket/stars via StratifiedGroupKFold), or plain GroupKFold?
- **N4 Model selection in stage B.** *Decided: option (b); see OPEN_QUESTIONS.* Original question: `base.yaml` sets `best_metric: val/top1_acc`. If "val" were the held-out test fold, best.pt would be selected on the test set. Options: (a) fixed epochs, use the final checkpoint; (b) an inner product-grouped validation split carved from the 4 training folds (this is also where Q8's threshold would be tuned). Stage A: is a product-grouped weak-label validation split for best.pt OK?
- **N5 `review_id`.** The raw data has none. Proposal: `sha1(user_id|asin|parent_asin|timestamp)[:16]`. Also the annotation template says `product_id`. Rename it to `parent_asin`, or keep it and map it?
- **N6 Detector head.** *Decided: fresh linear scorer.* Original question: SiEBERT ships a 2-class sentiment head. Proposal: drop it and put a fresh linear scorer on the `<s>` vector. The alternative is to initialise the scorer from the sentiment logit. This affects the stage-A starting point.
- **N7 Disagreement slice.** The prompt asks to slice by "how much sentences inside one review disagree". Definition? E.g. the std of cardiffnlp p_pos − p_neg, or the share of sentences whose polarity opposes the stars. Which bins?
- **N8 Guideline TO CONFIRMs.** Three items are not in OPEN_QUESTIONS: mixed-overall sentences (verdict or `none`?), one verdict per review vs several, and opposite-direction ties → `none`.
- **N9 Verdict index in E.** `e_movement.yaml` has `verdict_index_source: gold  # TO CONFIRM`. Is the moved sentence always the human-resolved verdict?
- **N10 Seeds × folds budget.** 5 folds × 3 seeds × {main, ablation} = 30 RoBERTa-large stage-B runs (~10–20 min each on a T4, my estimate). OK, or seeds only for the main run?

## 11. Scaffold fixes (done in step 1)

- `src/data/weak_labels.py` docstring and `configs/stage_a_weak.yaml` say "PROTOCOL B" for the weak labels; it should be **A**.
- `stage_a_weak.yaml`/`stage_b_human.yaml` refer to OPEN_QUESTIONS `#15` (LR) and `#12` (none threshold); these are now **#6** and **#8**.
- The raw file is at `<repo>/data/raw/Video_Games.jsonl` (2.5 GB, gitignored), but the laptop `DATA_ROOT` is `~/thesis-data`, which does not exist. Either move it to `~/thesis-data/raw/`, symlink it, or `export DATA_ROOT=<repo>/data`. Your call; I won't move a 2.5 GB file without asking.
- `.venv` (Python 3.12) had no packages and no pip (made by uv): `make install` now installs into `.venv` with uv, or with `python -m pip` on Colab.
- `.DS_Store` added to `.gitignore` and untracked.
- README "Status" is updated as each step lands.

## 12. Implementation order (after approval; one commit and a test run per step)

1. utils (paths, config, seeding, logging) + scaffold fixes → `tests/test_config.py`
2. checkpoint → `tests/test_checkpoint.py` (atomicity under simulated crash, keep-last-k, hash refusal)
3. fixtures + `tests/test_invariants.py` (written against the interfaces of segment/aggregate/heads, with stub implementations where Q-blocked)
4. data: segment (needs Q1), corpus with per-criterion counts (Q2), reserve_split (Q3, N2), weak_labels (Q4/Q5), datasets/sampler
5. models: encoder, heads (N6, Q8); longformer and llm once Q15/Q22–24 are answered
6. train loop (stages A and B)
7. evaluate + experiment analyses
8. notebooks (thin: mount, clone/pull with a token from Colab Secrets, pip install, GPU info, one CLI cell with `--resume auto`, tail metrics)
9. smoke test (`scripts/smoke.sh`, `tests/test_smoke.py`)

Steps 1–3 and the smoke harness need none of the open answers. Step 4 needs Q1 to start.
