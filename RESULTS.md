# Results log
One line per completed run. Commit before every Colab run so `git_sha.txt` is real.

| date | run_name | protocol section | git sha | what it tested | result |
|---|---|---|---|---|---|
| 2026-12-14 | prepare_v1 | A, H | 315ecab | Dedup (Q2) + pySBD 0.3.4 segmentation (Q1) + >=25-sentence filter on 4,624,615 raw Video_Games lines | 74,286 long reviews, 16,635 products (1★ 6,283 / 2★ 7,191 / 3★ 11,899 / 4★ 20,598 / 5★ 28,315). Dropped: 3,618 empty, 600,653 text duplicates, 9,295 user+product repeats, 3,936,763 below 25 sentences. 6 reviews contain a sentence > 512 SiEBERT tokens (N13). Counts: DATA_ROOT/processed/video_games_v1/filter_counts.json |
| 2026-12-14 | reserve_v1 | A, B, G | 315ecab | Annotation reserve (Q3, N2): 1,100 reviews, one per product, 220 per star, seed 2026 | 1,100 products reserved; first 500 by reserve_rank = 100 per star; 0 reserved reviews have a > 512-token sentence. Weak-eligible: 64,387 reviews / 15,535 products. Weak pool not drawn (N12 open) |
