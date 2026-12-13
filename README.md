# Buried Verdicts: thesis code

Python 3.12 (`.python-version`), same on laptop and Colab.

Laptop (VS Code + Claude Code) -> GitHub -> Colab (GPU) -> Google Drive (runs, checkpoints).
Notebooks hold no logic; all code is in `src/`.

## Status
`PLAN.md` approved 2026-12-13. Done: step 1 (utils: paths, config, seeding, logging), step 2 (checkpoint, resumable sampler), step 3 (fixtures + the six invariant tests), step 4 (data: prepare, reserve_split, weak_label, folds, datasets).
Next: step 5 (models). Decided 2026-12-14: N3, N11, N12, N13, Q4, Q5. Corpus version: video_games_v2.

## Setup (laptop)
```bash
make install      # installs requirements.txt into .venv (uses uv if present)
make test         # pytest
```

## Paths
| | Data | Runs |
|---|---|---|
| Laptop | `~/thesis-data` | `~/runs` |
| Colab | `/content/drive/MyDrive/thesis/data` | `/content/drive/MyDrive/thesis/runs` |

Override with `DATA_ROOT` / `RUN_ROOT` / `LOCAL_RUN_ROOT`. Run outputs never go in the repo.
Paths inside configs carry a root prefix: `run:weak_v1/best.pt`, `data:raw/Video_Games.jsonl`,
`repo:data/annotation/annotations.csv` (see `src/utils/paths.py`). On Colab, checkpoints are written
to `/content/runs_local` first, then copied to Drive.

## Commands
Data (step 4, implemented):
```bash
python -m src.train --config configs/prepare.yaml       --set run_name=prepare_v1   # dedup + segment + filter counts
python -m src.train --config configs/reserve_split.yaml --set run_name=reserve_v1   # 1,100 reserved, weak pool once N12 is set
python -m src.train --config configs/weak_label.yaml    --set run_name=weak_label_v1  # nlptown p(stars) per sentence (GPU)
```
Outputs go to `DATA_ROOT/processed/video_games_v2/` (v2 adds the N13 long-sentence filter). Every stage resumes when re-run with the same command.

Training (steps 6+, not implemented yet):
```bash
make smoke                                   # 20-step CPU run, must pass before Colab
python -m src.train --config configs/stage_a_weak.yaml  --set run_name=weak_v1 --resume auto
python -m src.train --config configs/stage_b_human.yaml --set run_name=det_from_weak_v1 \
    --set model.init_from=run:weak_v1/best.pt --resume auto
python -m src.train --config configs/stage_b_human.yaml --set run_name=det_base   # baseline: no weak stage
bash scripts/pull_run.sh det_from_weak_v1
```
Run names: `<stage>_<what_changed>_<value>`.

## Checkpoint rules
Save optimiser + scheduler + scaler + RNG + sampler state; atomic write; `last.pt`,
`best.pt`, last k step files; save local then copy to Drive; `--resume auto` by default;
refuse to resume on config-hash mismatch unless `--force-resume`.

## Daily loop
1. Edit with Claude Code. 2. `make smoke`. 3. Commit + `git push`.
4. Colab: re-run cell 2 (pull) and cell 5 (train). 5. Log the run in `RESULTS.md`.
