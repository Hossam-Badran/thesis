# Buried Verdicts: thesis code

Python 3.12 (`.python-version`), same on laptop and Colab.

Laptop (VS Code + Claude Code) -> GitHub -> Colab (GPU) -> Google Drive (runs, checkpoints).
Notebooks hold no logic; all code is in `src/`.

## Status
Scaffold only. Implementation has not started. Next: Claude Code writes `PLAN.md`
from `CLAUDE_CODE_PROMPT.md`, you review it, then it implements.

## Paths
| | Data | Runs |
|---|---|---|
| Laptop | `~/thesis-data` | `~/runs` |
| Colab | `/content/drive/MyDrive/thesis/data` | `/content/drive/MyDrive/thesis/runs` |

Override with `DATA_ROOT` / `RUN_ROOT`. Run outputs never go in the repo.

## Commands (once implemented)
```bash
make smoke                                   # 20-step CPU run, must pass before Colab
python -m src.train --config configs/stage_a_weak.yaml  --set run_name=weak_v1 --resume auto
python -m src.train --config configs/stage_b_human.yaml --set run_name=det_from_weak_v1 \
    --set model.init_from=runs/weak_v1/best.pt --resume auto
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
