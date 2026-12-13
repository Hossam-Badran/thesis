# Experimental protocol (A–J)

**Version: 2026-12-13. Source: "updated plan perplexity.docx", copied verbatim (only formatting changed).**
This is the agreed plan. Do not change it to make the code simpler. Change it only by editing the
source document and re-copying, with a new version date. The earlier reconstructed draft is in
`docs/archive/PROTOCOL_draft_v0.1.md` for reference only.

Decisions made on top of this plan are recorded in `docs/OPEN_QUESTIONS.md`.

## A. Pretraining (once). Weak labels from the star-closest sentence on about 20,000 unannotated reviews, used to train the sentence-level RoBERTa detector. None of the 500 human reviews are used here. No review from any human fold enters the weak pool, and no product that appears in a human fold enters the weak pool either.

## B. Five-fold cross-validation. *(Changed: product-grouped folds, correct leak test.)*

- The 500 human reviews are split into 5 folds, grouped by product so that reviews of the same product never appear in both train and test.

- In each round, fine-tune the pretrained checkpoint on 4 folds and test on the held-out fold. Test only on human labels and report the mean and spread.

- Ablation: fine-tune without the weak pretraining.

- Report top-1 accuracy, top-3 accuracy, and top-1 accuracy by position bucket (the verdict in the first, middle or last third), with confidence intervals. The buckets are a description, not a leak test, because accuracy can legitimately differ by bucket, for example through phrases like “overall” near the end.

- Leak test: shuffle the sentence order inside every test review and rescore. The detector reads one sentence at a time with no positional input, so each sentence’s score, and therefore the top-1 sentence, must be identical. Any difference is an implementation error and is fixed before results are used.

## C. Classical method. Equal-weight average of sentence sentiment scores, with no verdict detection, on the same test reviews. It is order-invariant, so its flip rate under the movement conditions in E must be exactly zero. The movement edits operate on the already-segmented sentence list, and the sentence splitter is not re-run, so segmentation changes can’t cause spurious flips. Any non-zero value is an implementation error, not a finding.

## D. Aggregation baselines. Last-sentence weighting, max-confidence sentence and an LLM asked to find the verdict, all on the same human test folds. The detector must beat them on both verdict-detection accuracy and final sentiment accuracy, with confidence intervals.

## E. Movement experiment. *(Changed: Longformer.)*

- Conditions: original, verdict moved to start, middle and end, and a control with a random non-verdict sentence moved to the same positions. The position effect is the verdict-move flip rate minus the control-move flip rate.

- Models: Longformer and the LLMs, plus the sentence-level baseline (which should show a flip rate of zero, as in C).

- Longformer needs a sentiment head, because the standard checkpoint is a pretrained language model without one. Use a publicly available sentiment-fine-tuned Longformer, or fine-tune it briefly on a separate review set that shares no reviews or products with any test review. Document which one you used, and note that this departs from “only RoBERTa is fine-tuned”.

- LLM settings follow section I.

- Naturalness is reported as a measurement: a human-judged sample of perturbed reviews is scored for broken references, such as pronouns and connectives, and the proportion judged still coherent is reported with the criteria used.

## E2. Remedy under movement. *(Changed: rewritten, because the old baseline gap was zero.)*

- Equal-weight and verdict-weighted aggregation are both order-invariant, because every sentence is scored independently with no positional input. Their position gap is zero by construction, so a recovery ratio against it is undefined.

- The position-sensitive systems are Longformer and the LLMs. For each such model m, report accuracy at the original position and at the start, middle and end, with its gap (best position minus middle position), its mean and its worst-position accuracy.

- Run the verdict-weighted pipeline on the same reviews and conditions. Its accuracy should be constant across positions, which also confirms the invariance check from B.

- Success criterion, fixed in advance: pipeline accuracy is at least each whole-review model’s mean accuracy across positions, and above its worst-position accuracy, with paired bootstrap intervals. The aim is to remove position sensitivity without losing accuracy.

- Separately, report the gain of verdict-weighted over equal-weight aggregation. That gain measures dilution, which is a different problem from position bias.

- Report inference cost for each method.

## F. Limitations. The shared classifier between weak labels and aggregation (circularity), and the selection bias from the 25-sentence filter (see H). If any LLM-produced labels are used in training, report what proportion of the training signal came from which source, and confirm that no LLM label touched a test fold.

## G. Annotation scale and reliability. *(Changed: split the trigger.)*

- Both annotators label the pilot 50 and report Cohen’s Kappa (above 0.6 acceptable, below 0.4 revise the guidelines).

- The second annotator also labels a random 100 of the 500.

- Resolve disagreements by discussion, and mark reviews with no verdict as “none”.

- If the fold-to-fold spread exceeds about 5 points, treat it as noise and expand to 800–1000 labels.

- If the detector fails to beat the last-sentence baseline across folds with the intervals clearly separated, report it as a finding about the detector, not a reason to label more.

- Report confidence intervals.

## H. Selection bias. *(Changed: window check wording.)*

- State that findings apply to long reviews (at least 25 sentences) in Video_Games.

- Report counts after each filter and compare kept and discarded reviews.

- Add a second category (about 200 annotated reviews), optionally test a 15-sentence threshold, and otherwise present the single-category scope as a limitation.

- Token-length audit: for each whole-review model’s own tokenizer (Longformer and the LLMs), report the maximum, mean and distribution of review lengths in tokens against that model’s context window. If any review exceeds a window, exclude it and state the count.

- For the sentence-level RoBERTa, check that every individual sentence fits within 512 tokens.

- This closes the alternative explanation that a model failed because the text was truncated, not because the verdict was buried.

## I. LLM variance.

- Use at least 2–3 LLMs, fix the temperature at 0 or the lowest possible, and run each condition about 3 times.

- Use 3–5 prompt variants, identical across conditions, and randomise condition order.

- Report 95% bootstrap intervals, including a paired bootstrap on the verdict-move minus control-move difference.

- Record model versions, dates and settings.

- The full factorial is not affordable: 7 conditions × 3 runs × 5 prompts × 3 models is 315 calls per review. So conditions, models and runs are run as a full design with one primary prompt, and the prompt variants are run on a random 50-review subset with the primary model only. The thesis states explicitly that the prompt sweep was run on a subset and why.

## J. Quick pilot (before the full experiment). *(Changed: interval-based decision rules.)*

Data:

- The 50 double-annotated reviews, which have human verdict labels and a Kappa.

- If Kappa is good (above 0.6), extend to about 200 reviews.

Models: 2–3 LLMs (including a smaller one), a sentiment-capable Longformer, and the sentence-level baseline for reference.

Conditions, on the same reviews:

1. Original.

2. Verdict moved to start.

3. Verdict moved to middle.

4. Verdict moved to end.

5. Control: a random non-verdict sentence moved to start, middle and end.

Measurements:

- Verdict match. How often the LLM names the same sentence as the human annotators.

- Flip rate. The share of reviews whose sentiment label changes, minus the control flip rate.

- Run-to-run agreement. From about 3 runs per condition. This also gives the noise floor used to size the confidence intervals on the difference.

- Prompt sensitivity. The effect under each of the 3–5 prompt variants.

- Naturalness. The proportion of perturbed reviews judged still coherent.

Decision rules, applied to the 95% interval of the net flip rate (after subtracting the control), fixed in advance:

- Upper bound below 5%: position bias is small. Shift the emphasis to dilution, the dataset and the detector, and report the null result with its intervals.

- Lower bound above 5%: the problem is real at least at that level. If the point estimate is above 10%, continue with the full plan.

- Interval straddles 5%: inconclusive. Extend the pilot, with more reviews, longer padded contexts and weaker models.

Suggested rules for verdict match (to agree with your supervisor):

- LLM match with humans at or above the detector’s expected level (for example about 70%): present the detector as a cheap, consistent and local alternative, or use the LLM as an additional training source only, never for test labels.

- LLM match clearly lower: the detector’s accuracy advantage is part of the story.

Checks before moving on:

- Pilot Kappa is above 0.6, otherwise revise the guidelines first.

- Movement edits are checked for broken references, such as pronouns, and the coherence rate is recorded.

- The equal-weight average baseline, and the verdict-weighted pipeline, return a flip rate of exactly zero, and the shuffle test in B passes.

- Every review fits inside the context window of every whole-review model, and every sentence fits inside 512 tokens for RoBERTa.

- Thresholds are written down and agreed in advance, so the interpretation can’t change after seeing the numbers.
