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

## A Data and weak labels
1. Sentence segmenter and version (pySBD / spaCy / NLTK punkt)? ->
2. De-duplication rule? ->
3. How the 500 human reviews are sampled (uniform, or stratified by stars)? ->
4. Weak-label details: predicted stars as the expected value (sum of p(k)·k) or the argmax class (proposed: expected value), and tie-break when two sentences are equally close (proposed: the more confident one)? ->
5. Drop weak-pool reviews where no sentence clearly matches the stars? ->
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
