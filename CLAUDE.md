# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A course submission (AIML, IIT Kanpur) building data-driven tropical cyclone track forecasters on the
IBTrACS best-track archive (1980–2024), predicting (lat, lon) at +6h/+12h/+24h/+48h/+72h horizons.
The write-up is `paper.tex`/`paper.pdf` (a full academic-style paper); `REPORT.md` is the detailed
project report with results tables, and `AUDIT.md` is a bug/leakage audit of the original pipeline.
**Read `REPORT.md` and `AUDIT.md` before touching the pipeline** — they document exactly which bugs
were found and how they were fixed; don't reintroduce them.

## Two pipeline generations — don't confuse them

This repo contains two versions of the same pipeline. The `_new` files in the repo root are the
**current, corrected pipeline** and are what `REPORT.md` and `paper.tex` describe. `README.md`
describes the **original, pre-fix** pipeline and is stale relative to `REPORT.md`/`AUDIT.md` — treat
`REPORT.md` as the canonical current documentation, not `README.md`.

- **Current (root, `_new` suffix)**: `eda_new.ipynb` → `feat_eng_new.py` → `{train_wp_new,
  train_all_new, train_with_era5_new, lstm_allbasin}.ipynb`. Writes to `output/` (singular).
- **Legacy/buggy (`old_backup_files/`)**: `eda.ipynb`, `feat_eng.py`, `train_wp.ipynb`,
  `train_with_era5.ipynb`. Kept only as the "before" reference for the bugs catalogued in
  `AUDIT.md` (e.g. `df_final_cleaned` vs `df_cleaned` mismatch, random storm split, unshifted
  rolling windows, `fillna(0)` placing missing lags at (0°,0°) in the Gulf of Guinea). Do not
  extend these files — port fixes to the `_new` versions instead. Writes to `outputs/` (plural).

## Data pipeline (current / `_new`)

```
datasets/ibtracs_all.csv          (raw IBTrACS, all storms 1980–2024)
   → eda_new.ipynb                (season filter, per-storm interpolation capped at limit=4
                                    steps/24h, drop storms >80% missing WMO_WIND/WMO_PRES)
datasets/ibtracs_clean_new.csv    (~265k rows, 14 cols)
   → feat_eng_new.py              (9 feature groups, ~265k rows, 138 cols)
datasets/ibtracs_feat_new.csv
   ├─→ train_wp_new.ipynb         (Western Pacific only: RF, XGBoost, Ridge)
   ├─→ train_all_new.ipynb        (all 6 basins: RF, XGBoost, Ridge)
   ├─→ train_with_era5_new.ipynb  (+ ERA5 atmospheric steering features)
   └─→ lstm_allbasin.ipynb        (all basins: stacked BiLSTM, GPU/Kaggle)
```

Run `feat_eng_new.py` as a script (`python feat_eng_new.py`), not imported — it hardcodes
`datasets/ibtracs_clean_new.csv` → `datasets/ibtracs_feat_new.csv` in `if __name__ == '__main__'`.
Function order inside `engineer_features()` matters: extrapolation features depend on velocity
columns from `create_motion_features`, and `create_targets` must run last (it shifts labels).

### Design decisions to preserve when modifying features or models

- **Persistence-extrapolated coordinates** (`LAT_extrap_{h}h = LAT + LAT_velocity * h`, same for
  LON) are the single most important feature group — rank #1–4 in feature importance across every
  model/basin combination. Any refactor of `feat_eng_new.py` must keep these intact.
- **Rolling/lag features use `shift(1)` before `.rolling()`** so the current observation is never
  included in its own "history" window — this was bug #5/#6 in the original pipeline (see
  `AUDIT.md` §2.3–2.4).
- **Train/test split is temporal and storm-level**: train on storms whose first observation is
  before 2019, test on storms starting ≥2019 (never a random row- or storm-level split — that
  leaks future storms into training, `AUDIT.md` §2.1).
- **Missing lag/motion values on a storm's first observation are imputed with the training-set
  median**, computed on train only and applied to both splits — never `fillna(0)`, which places a
  storm at (0°, 0°) (`AUDIT.md` §3.3).
- **LSTM predicts Δlat/Δlon (displacement from current position), not absolute coordinates.**
  Training on absolute coordinates across all 6 basins collapses the model to the global mean
  position (~1100 km error) because inter-basin variance dominates MSE loss (`REPORT.md` §5.4/8.4).
- **Evaluation metric is geodesic track RMSE/MAE in km** (Haversine, Earth radius 6371 km),
  reported alongside **Skill Score = 1 − RMSE_model / RMSE_persistence** against a zero-motion
  persistence baseline — R² is intentionally not the headline metric because storm positions are
  highly autocorrelated and even persistence scores near-1.0 R² (`AUDIT.md` §2.7).

## Environment / running notebooks

Python 3.12 in a local `.venv` (not committed to version control in the usual sense but present at
`.venv/`). Activate with `.venv/Scripts/activate` (PowerShell: `.venv\Scripts\Activate.ps1`), then
run notebooks via Jupyter or execute `feat_eng_new.py` directly with `python`. There is no
requirements.txt/pyproject.toml in the repo — dependencies (pandas, numpy, scikit-learn, xgboost,
torch, folium/plotly for the interactive storm maps) must be inferred from notebook imports if the
venv needs to be reproduced elsewhere.

There is no automated test suite. "Correctness" is verified by re-running the notebooks end-to-end
and checking that metrics in `train_wp_performance.csv` / `train_all_performance.csv` and the plots
in `output/` match what's reported in `REPORT.md`.

## Compiling the paper

`paper.tex` pulls figures from `output/train_wp_new/`, `output/train_all_new/`,
`output/lstm_allbasin/`, and `outputs/` (see `\graphicspath` near the top of the file) — regenerate
those directories via the notebooks before recompiling if figures change. Compile with a standard
`pdflatex`/`latexmk` pass; `paper.aux`/`paper.log`/`paper.out` are build artifacts alongside
`paper.pdf`.
