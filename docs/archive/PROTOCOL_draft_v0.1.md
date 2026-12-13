# Experimental Protocol: Buried Verdicts

**DRAFT v0.1, 2026-12-13, reconstructed from 'thesis basic idea.docx'. Replace with your agreed plan A–J if it differs.**

Thesis: *Buried Verdicts: Diagnosing and Mitigating Verdict-Position Failures in Sentiment Aggregation over Long, Conflicting Reviews.*

This file was rebuilt from the student's own description of the idea. The section letters A–J
follow the names that `pipeline.md` uses (configs `b_cv`, `c_equal_weight`, `d_baselines`,
`e_movement`, `e2_remedy`, `j_pilot`; invariants for A, B, C, E2, F, H). Every item marked
**TO CONFIRM** is a choice the idea does not fix. It must be decided with the supervisor before
any code depends on it. No results are reported here.

## Research question in one paragraph

A long review often contains one *verdict sentence* that states the writer's overall opinion.
Two failures can hide it. (1) **Dilution**: the classical method scores each sentence and gives
every sentence equal weight, so the verdict is one vote among ~25 and is outvoted by local
complaints or praise. Dilution does not depend on position. (2) **Position bias**: models that
read the whole review (Longformer, LLMs) attend to the beginning and end more than the middle
("lost in the middle"), so the same verdict sentence counts for less when it sits in the middle.
The diagnosis moves only the verdict sentence inside the same review and measures how often the
prediction changes. The remedy is a fine-tuned verdict detector plus verdict-weighted aggregation.

## Known conflicts with pipeline.md (TO CONFIRM before coding)

The idea file says to ask the student when it contradicts the other file. These points differ:

1. `pipeline.md` describes stage A "domain-adaptive MLM pretraining" and stage B "finetuning a
   sentence-level sentiment head". The idea has **no MLM stage** and **does not fine-tune the
   sentiment classifier** (it is used off the shelf). The only fine-tuning is the verdict detector
   (section B), once. TO CONFIRM: drop the MLM stage, or keep it as an optional ablation?
2. `pipeline.md` suggests backbone `roberta-base`. The idea says to start the detector from a
   RoBERTa already **trained on sentiment**. TO CONFIRM.
3. `pipeline.md` reports accuracy by "verdict position bucket (first third, middle, last third)"
   on natural reviews. The idea's main evidence is the **controlled movement** experiment (E);
   the idea explicitly says observational buckets cannot prove position is the cause. TO CONFIRM:
   keep the bucket table as a secondary, descriptive analysis only.

---

## A. Data, filtering and product-grouped splits

**Goal.** Build the pool of long reviews, record what each filter removes, and split it by product
so that no product leaks between weak-supervision data and human-labelled data.

**Procedure.**
1. Download Amazon Reviews 2023, category `Video_Games` (about 4.6M reviews), to Drive
   (`data/raw/`).
2. Segment every review into sentences with one fixed sentence segmenter. The segmenter's output
   is the unit for annotation, movement and scoring. Segmentation is done once and stored; no
   later step re-segments text.
3. Keep reviews with **>= 25 sentences**. Record the count remaining after each filter step
   (raw, after empty-text removal, after de-duplication, after >= 25 sentences, after the
   context-window check in H) in a filter log.
4. Assign each kept review to exactly one of: the **weak pool** (~20,000 reviews, section B) or
   the **human pool** (500 reviews, raising to 1,000 if needed). The assignment is made at the
   product level (`parent_asin`): a product's reviews all go to the same pool.
5. Split the human pool into 5 folds with grouped K-fold on `parent_asin`.
6. Store per sentence: review_id, parent_asin, sentence index, n_sentences, relative position
   (index / n_sentences), star rating.

**Fixed parameters.**
- Dataset: Amazon Reviews 2023, Video_Games.
- Minimum length: 25 sentences.
- Weak pool size: ~20,000 reviews. Human pool: 500 reviews (1,000 if detector accuracy is weak).
- Folds: 5, grouped by `parent_asin`.

**Machine-checkable invariant (A, B).** The set of `parent_asin` values in the weak pool has an
empty intersection with every human fold; within every fold, train and test product sets are
disjoint.

**Open questions.**
- TO CONFIRM: which sentence segmenter (e.g. spaCy, NLTK punkt, pySBD) and its version.
- TO CONFIRM: de-duplication rule (exact text duplicates? same user + same product?).
- TO CONFIRM: is there an upper limit on sentence count, or only the window check in H?
- TO CONFIRM: how the 500 human reviews are sampled (uniform, or stratified by star rating?).
- TO CONFIRM: are reviews of products that appear in both pools dropped, or is the product
  assigned to one pool first and then reviews sampled?

---

## B. Verdict detector (5-fold grouped cross-validation)

**Goal.** Train a model that, given the sentences of one review, says which sentence is the
verdict, or "none".

**Procedure.**
1. **Scoring.** Each sentence is passed to RoBERTa **on its own** and gets one scalar score
   (how much it looks like a verdict). The model never sees the sentence's index or its
   neighbours, so it cannot learn "the verdict is at the end".
2. **Within-review softmax.** The n scores of a review are turned into n probabilities by a
   softmax over that review's sentences.
3. **Loss.** Cross-entropy on the index of the gold verdict sentence.
4. **Prediction.** The top-scoring sentence is the verdict. If the top score is below a
   threshold, predict "none" (no explicit verdict).
5. **Weak-supervision pretraining.** On the ~20,000 weak-pool reviews, label as verdict the
   sentence whose sentiment (from the off-the-shelf classifier in D) is closest to the star
   rating: for 5 stars the most strongly positive sentence, for 1 star the most negative one.
   Train the detector on these labels first.
6. **Human fine-tuning.** Fine-tune on human labels (section G) with 5-fold grouped CV: in each
   fold, train on 4 human folds and test on the held-out fold.
7. **Testing uses human labels only.** Weak labels never enter a test fold.
8. If accuracy on the human test folds is weak, raise annotation to 1,000 reviews and repeat.
9. Reviews labelled "none" by humans are kept for evaluating the "none" decision but excluded
   from the movement experiment (E).

**Fixed parameters.**
- Initialisation: a sentiment-tuned RoBERTa (proposed: `cardiffnlp/twitter-roberta-base-sentiment-latest`,
  same as the classifier in D, with the classification head replaced by a 1-output scoring head).
- Input: one sentence, max 512 tokens.
- Loss: softmax over sentences in a review + cross-entropy.
- CV: 5 folds, grouped by `parent_asin`. Test on human labels only.
- Weak pool: ~20,000 reviews. Human set: 500 (fallback 1,000).

**Machine-checkable invariant (B).** Permuting the sentence order of a test review leaves every
sentence score, and the top-1 sentence, bit-identical.

**Open questions.**
- TO CONFIRM: primary metric (proposed: top-1 accuracy on reviews that have a human verdict;
  plus precision/recall of "none").
- TO CONFIRM: what counts as "weak" accuracy that triggers 1,000 annotations (a number agreed in
  advance).
- TO CONFIRM: "none" threshold: on the raw score or on the softmax probability (the softmax
  maximum shrinks as n grows), and how it is tuned (inside the training folds only).
- TO CONFIRM: weak-label rule for 2-, 3- and 4-star reviews, and for ties.
- TO CONFIRM: whether weak-pool reviews where no sentence is clearly close to the stars are
  dropped.
- TO CONFIRM: learning rate, epochs, batch size, seeds.

---

## C. Classical equal-weight aggregation and the movement operation

**Goal.** Define the classical baseline (which shows dilution) and define exactly what "moving a
sentence" means, so that E measures only position.

**Procedure: equal-weight aggregation.**
1. Classify every sentence on its own with the off-the-shelf RoBERTa sentiment classifier (D).
2. Combine the sentence outputs with **equal weight** for every sentence, regardless of position.
3. The combined value gives the review-level label.

**Procedure: the movement operation.**
1. Input: the stored sentence list of a review (from A) and the index of the sentence to move.
2. Remove that sentence and re-insert it at the target position (first, middle or last).
3. Output: a new sentence list. It must be a **permutation of the same sentences**: no
   re-segmentation, no edits to any sentence string, no added or dropped sentences.
4. The moved review is rebuilt into text by joining the sentences with one fixed separator, and
   that same rule is used for the unmoved original as well.

**Fixed parameters.**
- Sentence classifier: `cardiffnlp/twitter-roberta-base-sentiment-latest`, no training.
- Weights: equal (1/n per sentence).

**Machine-checkable invariants.**
- (C) The sentence list after a move is a permutation of the list before it: same multiset of
  strings.
- (C, E2) Equal-weight aggregation returns an identical label under all seven movement conditions.
  Flip rate must be exactly 0.0, not "small". A non-zero value is a bug (order is leaking in).

**Open questions.**
- TO CONFIRM: aggregation rule (mean of P(pos) − P(neg)? majority vote over sentence labels?).
- TO CONFIRM: how the three classifier classes (negative/neutral/positive) map to the
  review-level label, and the review gold label from stars (e.g. 1–2 negative, 4–5 positive,
  3 stars excluded or neutral).
- TO CONFIRM: exact index of "middle" for even and odd n (proposed: index floor((n−1)/2) after
  removal).
- TO CONFIRM: the join separator (proposed: a single space).

---

## D. Baselines / model families

**Goal.** Fix the three model families compared in E.

| Family | Model | Reads | Training |
|---|---|---|---|
| Classical | RoBERTa sentence classifier + equal-weight aggregation (C) | one sentence at a time | none (off the shelf) |
| Long-context encoder | Longformer, 4096 tokens | whole review | none from the student (zero-shot) |
| LLM | an instruction-following LLM | whole review | none (zero-shot prompt) |

The fine-tuned verdict detector (B) is **not** a baseline. It is part of the remedy (E2). The
two RoBERTa versions do different jobs and are not compared as before/after training.

**Fixed parameters.**
- RoBERTa: `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- Longformer base: `allenai/longformer-base-4096`, max length 4096.
- All three are zero-shot (no training by the student).

**Open questions.**
- TO CONFIRM: `allenai/longformer-base-4096` has no sentiment head. Which already-fine-tuned
  Longformer sentiment checkpoint is used? (Training a head would no longer be zero-shot.)
- TO CONFIRM: which LLM (name, version, open-weights or API), its context window, temperature
  (proposed 0), the prompt text, the number of prompt variants, and the number of runs per review.
- TO CONFIRM: how the LLM output is parsed into a label, and what happens on an unparseable answer.

---

## E. Verdict-movement experiment (the diagnosis)

**Goal.** Show whether moving only the verdict sentence changes each model's prediction, and how
much, for each target position. This is the causal test: same words, only position changes.

**Procedure.**
1. Use human-annotated reviews that have a verdict (not "none") and that pass H.
2. For each review build the seven conditions below and run all three families on each.
3. The **control move** moves one non-verdict sentence instead, to the same target positions.
   It separates the effect of moving the verdict from the effect of moving any sentence.
4. **Flip rate** for a condition = share of reviews whose predicted label differs from the
   prediction on the original review.
5. Report, per model and per target position: flip rate for the verdict move, flip rate for the
   control move, and the difference (verdict move − control move) with a paired bootstrap
   95% CI (resampling reviews).
6. Also record accuracy against the star-based gold label for every condition. The best position
   per model (highest accuracy) is used in E2.

**Seven movement conditions (TO CONFIRM).**

| # | Condition | What moves | Target |
|---|---|---|---|
| 1 | original | nothing | – |
| 2 | verdict_first | verdict sentence | first |
| 3 | verdict_middle | verdict sentence | middle |
| 4 | verdict_last | verdict sentence | last |
| 5 | control_first | one non-verdict sentence | first |
| 6 | control_middle | one non-verdict sentence | middle |
| 7 | control_last | one non-verdict sentence | last |

**Fixed parameters.**
- Positions: beginning, middle, end.
- Primary metric: flip rate. Comparison: verdict move − control move.
- Paired bootstrap: 10,000 resamples, 95% CI.

**Open questions.**
- TO CONFIRM: the seven conditions above.
- TO CONFIRM: how the control sentence is chosen (random non-verdict sentence with a fixed seed?
  one drawn from near the verdict's original position? one control per review or several?).
- TO CONFIRM: if the verdict is already at the target position, is that condition identical to
  "original" (flip = 0) or is the review dropped from that condition?
- TO CONFIRM: whether E uses gold (human) verdict indices only, or also detector-predicted
  indices on a larger unlabelled set.
- TO CONFIRM: seeds.

---

## E2. Remedy: verdict-weighted aggregation and best-position placement

**Goal.** Measure how much of the error found in E the remedy recovers.

**Procedure.**
1. **Verdict-weighted aggregation (classical family).** The detector (B) finds the verdict
   sentence; the off-the-shelf classifier (D) scores each sentence; aggregation gives the verdict
   sentence a larger weight than the others.
2. **Best-position placement (whole-review families).** Move the detected verdict sentence to the
   position where each model did best in E, then run Longformer and the LLM on that version.
3. Compare against the E numbers on the same reviews: accuracy before and after, and the share of
   E's errors that are recovered. Bootstrap 95% CIs (10,000 resamples, paired by review).
4. Report both with the **detector-predicted** verdict and with the **gold** verdict, so the
   detector's own errors are visible.

**Fixed parameters.**
- Detector: the B model (5-fold: each review is scored by the fold model that did not train on it).
- Sentence classifier: as in D.
- Bootstrap: 10,000 resamples, 95% CI.

**Machine-checkable invariant (C, E2).** Verdict-weighted aggregation returns an identical label
under all seven movement conditions (flip rate exactly 0.0). This holds only if the detector is
order-independent (B) and the weight does not depend on position.

**Open questions.**
- TO CONFIRM: the weighting rule (fixed weight w for the top sentence? weight equal to the
  detector probability?) and the value of w, chosen on training folds only.
- TO CONFIRM: what the remedy does when the detector says "none" (fall back to equal weight?).
- TO CONFIRM: is best-position placement applied to the classical family too (it is order-free,
  so it should have no effect)?

---

## F. Label provenance

**Goal.** Keep every test label clean and every training label traceable.

**Procedure.**
1. Every label carries a `provenance` field: `human`, `weak_stars` (sentence closest to stars),
   or any other source used later.
2. Test folds contain human labels only.
3. No label produced by an LLM is used in any test fold (the LLM is one of the evaluated
   systems, so its output cannot be the ruler).

**Machine-checkable invariant (F).** No LLM-produced label appears in any test fold; the
provenance counts of the training signal sum to the training-set size.

**Open questions.**
- TO CONFIRM: will LLM-produced labels be used anywhere in training at all? (The idea does not
  mention it; proposed: no.)

---

## G. Annotation guidelines and inter-annotator agreement

**Goal.** Make the verdict label reliable and the definition clear before annotating at scale.

**Procedure.** Follow `docs/ANNOTATION_GUIDELINES.md`. Write the guidelines before annotating
anything. The student and a colleague annotate the same 50 reviews independently and compute
Cohen's kappa.

**Fixed parameters.**
- Agreement sample: 50 reviews, 2 annotators.
- Kappa > 0.6: good. Kappa < 0.4: the definition is unclear; revise the guidelines.
- "None" rule: if no single sentence on its own states the overall opinion, write `none`.

**Open questions.**
- TO CONFIRM: kappa unit (one category per review, the verdict index or none; or a binary
  is-verdict label per sentence).
- TO CONFIRM: what to do for 0.4 <= kappa <= 0.6.
- TO CONFIRM: who resolves disagreements in the 50 (discussion, or a third person).

---

## H. Context-window check

**Goal.** Rule out truncation as an explanation. If a model sees the whole review, a missed
buried verdict cannot be blamed on text being cut off.

**Procedure.** Tokenise every review in the experiment with each whole-review model's own
tokenizer and every sentence with the RoBERTa tokenizer. Reviews that do not fit are excluded
before E, and the number excluded is recorded in the filter log (A).

**Fixed parameters.**
- RoBERTa (classifier and detector): every sentence < 512 tokens.
- Longformer: every review <= 4096 tokens including special tokens.
- LLM: every review plus the prompt fits the LLM's context window.

**Machine-checkable invariant (H).** Every review fits its model's context window under that
model's own tokenizer; every sentence is under 512 tokens for RoBERTa.

**Open questions.**
- TO CONFIRM: exclude non-fitting reviews from all families (same review set everywhere,
  proposed) or only from the family whose window they exceed.

---

## I. Literature search protocol

**Goal.** Show that close prior work was searched for systematically.

**Procedure.** Search ACL Anthology and arXiv (and Semantic Scholar) with fixed query strings.
For every search record: date, database, exact query, number of hits, relevant papers, notes.
Log in `docs/LIT_SEARCH_LOG.md`. Run in parallel with the pilot (J).

**Fixed parameters.** Databases: ACL Anthology, arXiv. Example queries: "verdict position",
"sentence position sentiment".

**Open questions.**
- TO CONFIRM: year range and when the search is repeated before submission.

---

## J. Pilot study and decision thresholds

**Goal.** Check that the idea works before spending months, with decision rules agreed with the
supervisor **in advance**, so a small number is not argued into importance afterwards.

**Procedure.**
1. Annotate 50 reviews (student + colleague), compute kappa (G).
2. If kappa is good, continue annotating to 200 reviews.
3. Run the movement experiment (E) on one or two models on the pilot reviews.
4. Apply the flip-rate rule below.

**Fixed parameters (decision thresholds).**
- Flip rate < 5% (0.05): position effect is small. Change the angle: put the dataset and the
  dilution problem in front; report that modern models were more robust than expected.
- Flip rate > 10% (0.10): the problem is real. Continue the plan as it is.
- 5%–10%: discuss with the supervisor.
- These thresholds are agreed with the supervisor before the pilot is run.

**Open questions.**
- TO CONFIRM: the 5%–10% middle band is a proposal; the idea gives only "<5%" and ">10%".
- TO CONFIRM: which one or two models are used in the pilot.
- TO CONFIRM: which flip rate is compared to the thresholds (verdict→middle? the maximum over
  positions? the verdict − control difference?).
- TO CONFIRM: the supervisor's sign-off date for these thresholds.
