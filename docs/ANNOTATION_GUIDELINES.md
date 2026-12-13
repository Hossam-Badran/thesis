# Annotation Guidelines: the Verdict Sentence

**v0.2, 2026-12-13.** Protocol section G (see `docs/PROTOCOL.md`). Examples are illustrative drafts.
Write and agree these guidelines **before** annotating anything.

## 1. The task

You get one long review (25 sentences or more), already split into numbered sentences
(numbering starts at 0, as in the data file). Find the **one sentence that, on its own, states the
writer's overall opinion of the product**. Write its number, or write `none`.

Do not change the sentence split. If a split looks wrong, annotate anyway and say so in `notes`.

## 2. Definition

A **verdict sentence** is a sentence that:

1. is about the **product as a whole** (the game, console, accessory), not one part of it; and
2. states the writer's **overall** evaluation (good/bad, recommend/do not recommend, would buy
   again / would not); and
3. can be understood **on its own**: if you showed only this sentence to someone, they could say
   whether the writer liked the product overall.

The verdict can be anywhere: beginning, middle or end. Do not prefer a sentence because of where
it is.

## 3. Verdict vs. strong but local opinion

Long reviews are full of strong opinions about **one aspect** (graphics, story, price, shipping,
controls). These are **not** verdicts, however strong the words.

Ask: *Is this sentence about the whole product, or about one part of it?*

- "The soundtrack is the best I have ever heard." → one aspect (music). Not a verdict.
- "Shipping took three weeks, which is unacceptable." → not even about the product. Not a verdict.
- "Overall this is one of the best games I have played this year." → whole product. Verdict.

A sentence about the whole product but with no clear direction ("I have mixed feelings about
it.") is not a verdict for positive/negative purposes. TO CONFIRM: annotate mixed-overall
sentences as the verdict, or as `none`?

## 4. Examples (illustrative only; invented sentences, not from the dataset)

| # | Sentence | Verdict? | Why |
|---|---|---|---|
| 1 | "Despite all my complaints above, I'm happy with it and would buy it again." | **Yes** | Whole product, overall direction clear, stands alone. |
| 2 | "Bottom line: skip this one unless it drops below ten dollars." | **Yes** | Overall recommendation (negative), stands alone. |
| 3 | "The boss fights are absolutely incredible." | **No** | Strong, but about one aspect only. |
| 4 | "The load times are painfully slow on the base console." | **No** | Strong negative, local to one aspect. |
| 5 | "I bought this for my nephew's birthday last week." | **No** | Narration, no opinion. |
| 6 | "So yes, I recommend it, but read the next part first." | **Yes** | Overall recommendation, even though it sits mid-review and more follows. |

A review whose sentences are only like 3, 4 and 5 ("the graphics are nice, the story is long,
the price is high") has **no verdict**: write `none`.

## 5. The "none" rule

**If no single sentence on its own tells you the overall opinion, write `none`. Don't invent.**

- Do not combine two sentences into a verdict in your head.
- Do not pick the "most positive" sentence because the stars are 5. Ignore the star rating while
  choosing (TO CONFIRM: hide the star rating from annotators? Proposed: yes).
- Reviews labelled `none` are not used in the movement experiment.

## 6. Ties: more than one candidate (TO CONFIRM)

Some reviews state the verdict twice (e.g. once at the start and once at the end). Proposed rule:

- Pick the sentence that is **most explicit and most self-contained** about the overall opinion.
- If two are equally good, pick the one you judge clearest and list the other index in `notes`
  as `alt=<index>`.
- If two candidates disagree in direction (one positive overall, one negative overall), write
  `none` and explain in `notes`.

TO CONFIRM: keep one verdict per review (proposed, matches the softmax-over-sentences detector),
or allow several?

## 7. Confidence

- `3` = sure: clear verdict, no real competitor.
- `2` = fairly sure: a competing sentence exists, or the wording is slightly indirect.
- `1` = unsure: a guess between candidates, or close to `none`.

## 8. Output format

One row per review per annotator in `data/annotation/annotation_template.csv`:

| Column | Content |
|---|---|
| `review_id` | review identifier from the data file |
| `product_id` | product id (`parent_asin`) |
| `n_sentences` | number of sentences shown |
| `verdict_index` | 0-based index of the verdict sentence, or `none` |
| `confidence` | 1, 2 or 3 |
| `notes` | free text: alternatives (`alt=<index>`), segmentation problems, doubts |
| `annotator` | annotator id (initials) |

## 9. Agreement (Cohen's kappa)

1. Two annotators (the student and a colleague) annotate the **same 50 reviews**, each alone,
   without discussing them.
2. Compute Cohen's kappa. It measures agreement after removing agreement expected by chance.
3. Reading: **> 0.6 good**; **< 0.4 the definition is unclear**: revise these guidelines, then
   annotate a fresh set of 50 and recompute.
4. Also report raw agreement and the confusion between "index" and `none`.
5. TO CONFIRM: kappa unit. Option (a): one category per review (`verdict_index` or `none`).
   Option (b): one binary label per sentence (verdict / not verdict) over all sentences.
6. Disagreements are resolved **by discussion** between the two annotators (protocol G).
   Kappa between 0.4 and 0.6: TO CONFIRM (the plan says only >0.6 acceptable, <0.4 revise).
7. After a good kappa, extend the pilot to about 200 reviews (protocol J), then the full 500 (protocol B).
8. The second annotator also labels a **random 100 of the 500**, and agreement is reported on them too (protocol G).
9. If fold-to-fold spread in B exceeds about 5 points, expand to 800–1000 labels (protocol G).
