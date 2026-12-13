# Open questions and decisions

Write your answer after each `->`. Claude Code must not decide these on its own.
`docs/PROTOCOL.md` (your updated plan) is the source of truth; these are the details it leaves open.

## Decided (2026-12-13)
- Stage A is weak-supervision training of the verdict detector on ~20,000 reviews whose verdict sentence is guessed by the star heuristic (the sentence whose sentiment is closest to the stars), not chosen by a person. There is no MLM pretraining stage.
- The detector starts from a sentiment-trained RoBERTa, not `roberta-base`.
- The protocol is "updated plan perplexity.docx", now copied into `docs/PROTOCOL.md`.
- Position buckets in B are descriptive only, not a leak test (plan B).
- Disagreements are resolved by discussion; the second annotator also labels a random 100 of the 500 (plan G).
- LLM design: 2–3 LLMs, temperature 0, ~3 runs per condition, 3–5 prompt variants on a random 50-review subset with the primary model only (plan I).
- Pilot decision rules use the 95% interval of the net flip rate around 5%, continue at a point estimate above 10% (plan J).
- Reviews that exceed a model's window are excluded and counted (plan H).
- Weak labels: `nlptown/bert-base-multilingual-uncased-sentiment` scores each sentence as predicted stars (1–5); the sentence whose predicted stars are closest to the review's real stars becomes the pseudo verdict (~20,000 reviews).
- Detector: SiEBERT (`siebert/sentiment-roberta-large-english`) trained on those pseudo-labels (stage A), then fine-tuned on the 500 human labels with 5-fold CV (stage B).
- Laptop: Mac M5 (Apple Silicon, MPS, no CUDA). GitHub user: Hossam-Badran.
- Sentence sentiment model for the classical method and the verdict-weighted pipeline: `cardiffnlp/twitter-roberta-base-sentiment-latest` (different from the nlptown weak labeller, avoiding circularity).
- Python 3.12 on the laptop, same as Colab (decided 2026-12-13; 3.9.6 is too old for current libraries).
- Model selection (N4, option b): stage B carves a product-grouped validation split out of the 4 training folds; it chooses best.pt and the none threshold. The held-out test fold never chooses anything. Stage A uses a product-grouped weak-label validation split for best.pt.
- Detector head (N6): SiEBERT's 2-class sentiment head is dropped; a fresh linear scorer sits on the `<s>` vector.
- Single entrypoint for every stage, including non-training ones (prepare, weak_label, predict, experiment): `python -m src.train --config ...`.
- Config paths carry a root prefix (`run:`, `data:`, `repo:`), resolved by `src/utils/paths.py`.

## Decided (2026-12-14)
- Q1 Segmenter: pySBD, version pinned in requirements.txt and written into the corpus metadata. Before segmenting, `<br>` tags are replaced with newlines, and newlines are sentence boundaries.
- Q2 De-duplication: drop exact duplicates of the text after lowercasing and whitespace normalisation (keep the earliest by timestamp), and drop repeat reviews by the same `user_id` on the same `parent_asin`. Report the counts.
- Q3 Human sample: at most one review per product, stratified equally across star ratings 1-5.
- N1 Title: excluded from the sentences and from every model's input; kept only as metadata.
- N2 Reservation: about 1,100 reviews (one per product, fixed seed) are reserved before the weak pool is drawn.
- N12 Weak-pool sampling: `stratified_rating`, equal per star; if a star level runs short, take all of it and report the shortfall.
- N13 Long sentences: exclude reviews containing a sentence over 512 RoBERTa tokens (SiEBERT tokenizer, special tokens included); reported as a filter in filter_counts.json.
- Q4 Weak-label rule: predicted stars = expected value of p(1..5); ties go to the sentence with the higher max probability.
- Q5 Drop a weak-pool review if its closest sentence is more than 1.0 star away from the review's stars; report the count.
- N3 The pilot 50 and the ~200 extension are the first reviews of the 500 in `reserve_rank` order. Folds: StratifiedGroupKFold by stars, grouped by parent_asin.
- N11 Inner validation: 15% of training-fold products (stage B); 5% of weak-pool products (stage A).

## A Data and weak labels
1. Sentence segmenter and version (pySBD / spaCy / NLTK punkt)? -> decided 2026-12-14 (see Decided)
2. De-duplication rule? -> decided 2026-12-14 (see Decided)
3. How the 500 human reviews are sampled (uniform, or stratified by stars)? -> decided 2026-12-14 (see Decided)
4. Weak-label details: predicted stars as the expected value (sum of p(k)·k) or the argmax class (proposed: expected value), and tie-break when two sentences are equally close (proposed: the more confident one)? -> decided 2026-12-14 (see Decided)
5. Drop weak-pool reviews where no sentence clearly matches the stars? -> decided 2026-12-14 (see Decided)
6. Learning rate, epochs, batch size for stages A and B? ->
7. Seeds (placeholder [13, 42, 2026])? ->

## B Detector
8. "none" threshold: on raw score or softmax probability, tuned on training folds only? ->

## C/D Aggregation
9. Review label rule for equal-weight averaging, and its threshold? ->
10. Gold review label from stars (proposed 1–2 negative, 4–5 positive, 3 excluded)? ->
11. Verdict weight in the verdict-weighted pipeline (fixed value vs detector probability), and fallback when the detector says none? ->

## E Movement
12. Exact "middle" index for even and odd sentence counts? ->
13. Verdict already at the target position: count as no flip, or drop from that condition? ->
14. Control sentences per review (proposed 1)? ->
15. Longformer: which public sentiment-fine-tuned checkpoint, or a brief fine-tune on a disjoint review set? ->
16. Naturalness check: sample size and who judges? ->

## G Annotation
17. Kappa unit: one label per review, or a binary label per sentence? ->
18. What to do when kappa is between 0.4 and 0.6? ->
19. Who is the second annotator? ->
20. Hide the star rating from annotators (proposed yes)? ->

## H Scope
21. Second category for ~200 annotated reviews (which one), and test the 15-sentence threshold or not? ->

## I LLMs
22. Which 2–3 LLMs (incl. a smaller one), and their versions? ->
23. Primary prompt text, and number of prompt variants (3–5)? ->
24. How LLM answers become labels, and what happens when one can't be parsed? ->

## J Pilot
25. Date your supervisor agreed the thresholds? ->

## N New questions raised in PLAN.md (2026-12-13)
1. N1 Title: Amazon 2023 stores `title` apart from `text`, and titles are often verdict-like ("Great alt to pro controller"). Is the title a sentence of the review (counted toward the 25, movable, a verdict candidate), or excluded? -> decided 2026-12-14 (see Decided)
2. N2 Reservation size: the weak pool must exclude every product that will ever be annotated (pilot 50, a fresh 50 if kappa < 0.4, the 500, a possible expansion to 800-1000 under G). How many reviews' products to reserve up front: 500, or about 1,100? -> decided 2026-12-14 (see Decided)
3. N3 Pilot overlap and fold stratification: are the pilot 50 (and the ~200 extension) a subset of the 500? Product-grouped folds stratified (StratifiedGroupKFold by none / position bucket / stars) or plain GroupKFold? -> decided 2026-12-14 (see Decided)
4. N4 Model selection in stage B -> decided 2026-12-13: option (b), see Decided above.
5. N5 `review_id`: the raw data has none. Proposal: `sha1(user_id|asin|parent_asin|timestamp)[:16]`. The annotation template says `product_id`: rename to `parent_asin`, or keep and map? ->
6. N6 Detector head -> decided 2026-12-13: drop SiEBERT's sentiment head, fresh linear scorer.
7. N7 Disagreement slice: how is "how much the sentences inside one review disagree" measured (e.g. std of cardiffnlp p_pos - p_neg, or share of sentences whose polarity opposes the stars), and with which bins? ->
8. N8 Guideline TO CONFIRMs not listed above: mixed-overall sentences (verdict or `none`?); one verdict per review vs several; two candidates with opposite directions -> `none`? ->
9. N9 Verdict index in E (`e_movement.yaml: verdict_index_source`): is the moved sentence always the human-resolved verdict? ->
10. N10 Seeds x folds budget: 5 folds x 3 seeds x {main, ablation} = 30 RoBERTa-large stage-B runs. All of them, or seeds for the main run only? ->
11. N11 Validation split sizes (follows from N4): what fraction of the 4 training folds' products forms the stage-B inner validation split, and what fraction of the weak pool's products forms the stage-A validation split? -> decided 2026-12-14 (see Decided)
12. N12 Weak-pool sampling (raised in step 4): how are the ~20,000 weak-pool reviews drawn from the long reviews of non-reserved products? Implemented options: `uniform` (simple random sample), `stratified_rating` (equal per star, like the human sample), `one_per_product`. Until this is set, `reserve_split` reserves the annotation pool but does not draw the weak pool. -> decided 2026-12-14 (see Decided)
13. N13 Sentences over 512 tokens (raised in step 4): protocol H requires every sentence to fit RoBERTa's 512 tokens; `prepare` counts the reviews that contain a longer sentence (`filter_counts.json`). Nothing is truncated. Exclude those reviews (and report the count, as H does for whole-review windows), or something else? -> decided 2026-12-14 (see Decided)

