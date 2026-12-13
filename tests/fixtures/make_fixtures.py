"""Generate tests/fixtures/reviews.jsonl: 50 synthetic, PRE-SEGMENTED long reviews (no segmenter needed).

Run: python tests/fixtures/make_fixtures.py   (deterministic; the output is committed)

Each line: review_id, parent_asin, rating, sentences (list[str], >= 25), verdict_index (int or null),
provenance (who produced the verdict label: human / weak_nlptown / llm).
Contains on purpose: reviews sharing a product, `none` reviews, duplicate sentences inside a review,
and sentences of very different lengths (so batches pad differently).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).with_name("reviews.jsonl")

ASPECTS = ["graphics", "story", "soundtrack", "controls", "load times", "price", "multiplayer mode",
           "boss fights", "map design", "voice acting", "frame rate", "menus", "side quests", "tutorial"]
POS = ["great", "excellent", "really polished", "surprisingly good", "a joy"]
NEG = ["terrible", "clunky", "disappointing", "painfully slow", "a mess"]
NARRATION = [
    "I bought this for my nephew's birthday last week.",
    "We played it over the holidays.",
    "It arrived two days after I ordered it.",
    "I have played the earlier games in the series.",
    "My brother finished it before I did.",
    "I mostly played in short sessions after work.",
    "Ok.",
]
VERDICT_POS = ["Overall this is one of the best games I have played this year.",
               "Despite all my complaints above, I'm happy with it and would buy it again."]
VERDICT_NEG = ["Bottom line: skip this one unless it drops below ten dollars.",
               "All things considered, I would not recommend this game to anyone."]


def aspect_sentence(rng: random.Random) -> str:
    aspect = rng.choice(ASPECTS)
    words = rng.choice(POS + NEG)
    filler = " ".join(rng.choice(["and", "honestly", "really", "for the most part", "I think"]) for _ in range(rng.randint(0, 12)))
    return f"The {aspect} {'are' if aspect.endswith('s') else 'is'} {words}{(' ' + filler) if filler else ''}."


def main() -> None:
    rng = random.Random(2026)
    products = [f"P{i:03d}" for i in range(20)]
    lines = []
    for i in range(50):
        n = rng.randint(25, 40)
        rating = rng.choice([1, 2, 3, 4, 5])
        sentences = [aspect_sentence(rng) if rng.random() < 0.7 else rng.choice(NARRATION) for _ in range(n)]
        if i % 5 == 0:  # duplicate sentence inside the review
            sentences[rng.randrange(n)] = sentences[0]
        verdict_index = None
        if i % 10 != 9:  # every 10th review: no verdict
            verdict_index = rng.randrange(n)
            sentences[verdict_index] = rng.choice(VERDICT_POS if rating >= 3 else VERDICT_NEG)
        provenance = "human" if i < 35 else ("weak_nlptown" if i < 45 else "llm")
        lines.append({
            "review_id": f"R{i:03d}",
            "parent_asin": products[i % 20] if i < 40 else products[rng.randrange(20)],
            "rating": rating,
            "sentences": sentences,
            "verdict_index": verdict_index,
            "provenance": provenance,
        })
    OUT.write_text("".join(json.dumps(x) + "\n" for x in lines))
    print(f"wrote {len(lines)} reviews to {OUT}")


if __name__ == "__main__":
    main()
