# Cyclone Track Prediction

## Group Details

**Group 1**

| Name | Roll Number |
|------|-------------|
| Varad Arun Patil | 251340014 |
| Abhinav | 251340002 |
| Gaini Om Prakash | 251340008 |
| Preety Jaiswal | 251340009 |

---

## Overview
This project builds data-driven models to predict cyclone (tropical storm) track positions (latitude, longitude) at multiple forecast horizons (6h, 12h, 24h, 48h, 72h). It uses the IBTrACS historical best-track dataset with engineered features to train machine learning regressors (Ridge Regression, Gradient Boosting, XGBoost) in a direct multi-horizon forecasting setup.

**Goal**: Minimize positional forecast error (RMSE and MAE in km) for each horizon.

---

## Repository Structure
```
eda.ipynb                          # Exploratory data analysis and cleaning
feat_eng.py                        # Feature engineering script
train_wp.ipynb                     # WP basin model training (submission baseline)
train_with_era5.ipynb              # ERA5-enhanced model training
train_wp_performance.csv           # Performance metrics (RMSE, MAE)
datasets/                          # All dataset files
  ├── ibtracs_all.csv              # Raw IBTrACS dataset
  ├── ibtracs_clean.csv            # Cleaned dataset
  ├── ibtracs_feat.csv             # Engineered features for WP-only model
  └── ibtracs_with_era5_spatial.csv # ERA5-enhanced features
outputs/                           # Visualizations and analysis outputs
  ├── storm_maps/                  # Interactive HTML storm track maps
  ├── error_metrics_barplots.png
  ├── error_metrics_progression.png
  ├── feature_importance_evolution.png
  ├── persistence_vs_ml_comparison.png
  ├── rmse_heatmap.png
  ├── skill_score_vs_persistence.png
  └── top_20_features_overall.png
```

---

## Workflow (Exact & Reproducible)

```mermaid
graph TD
  A[datasets/ibtracs_all.csv] --> B[eda.ipynb: EDA & Cleaning]
  B --> C[datasets/ibtracs_clean.csv]
  C --> D[feat_eng.py: Feature Engineering]
  D --> E[datasets/ibtracs_feat.csv]
  E --> F1[train_wp.ipynb: WP Basin Only]
  E --> G[ERA5 Imputation]
  G --> H[datasets/ibtracs_with_era5_spatial.csv]
  H --> F2[train_with_era5.ipynb: ERA5 Enhanced]
  F1 --> I[Metrics & Outputs]
```

### Step-by-Step Process

1. **Raw Data Ingestion**: Start with `datasets/ibtracs_all.csv` (IBTrACS historical cyclone tracks)

2. **EDA & Cleaning** (`eda.ipynb`):
   - Explore storm distributions, lifetimes, intensities
   - Remove duplicates and malformed records
   - Harmonize basin naming and timestamps
   - Enforce monotonic storm timelines
   - **Output**: `datasets/ibtracs_clean.csv`

3. **Feature Engineering** (`feat_eng.py`):
   - **Temporal features**: cyclical encodings (sin/cos of hour, day-of-year), season indicators
   - **Storm history**: lagged positions, motion vectors (Δlat/Δlon), speed, bearing, acceleration
   - **Kinematic features**: great-circle displacement over 6/12hr windows, smoothed directions
   - **Intensity features**: central pressure, max wind, intensity change rates (ΔP/Δt, ΔV/Δt)
   - **Spatial context**: basin encoding, distance to equator
   - **Output**: `datasets/ibtracs_feat.csv`

4. **Branch A — ERA5 Imputation** (optional):
   - Add environmental predictors: sea level pressure, vorticity, wind shear, humidity
   - Aggregate over spatial buffers (1°, 2°, 3° radii) using mean/min/gradient
   - **Output**: `datasets/ibtracs_with_era5_spatial.csv`
   - **Train**: `train_with_era5.ipynb`

5. **Branch B — WP Basin Only** (recommended for submission):
   - Use `datasets/ibtracs_feat.csv` (Western Pacific basin subset)
   - **Train**: `train_wp.ipynb`
   - **Output**: Best-performing models for submission

6. **Model Training**:
   - Models: Ridge Regression, Gradient Boosting, XGBoost, Random Forest
   - Strategy: Independent models per horizon (6h, 12h, 24h, 48h, 72h)
   - Split: Storm-level or chronological splits (no random row-level splits to avoid leakage)

7. **Evaluation**:
   - Metrics: RMSE (km) and MAE (km) using geodesic distance (Earth radius = 6371 km)
   - Visualizations: error progression, feature importance, skill scores vs persistence baseline
   - **Output**: `train_wp_performance.csv`, plots in `outputs/`

---
---

## Results & Performance Metrics

### Model Performance Summary

**All Basins (Global)**

| Horizon | Model | RMSE (km) | MAE (km) |
|---------|-------|-----------|----------|
| 6h | Ridge Regression | 17.78 | 13.72 |
| 12h | Ridge Regression | 39.35 | 29.43 |
| 24h | Gradient Boosting | 81.99 | 62.26 |
| 48h | Gradient Boosting | 190.63 | 151.89 |
| 72h | Gradient Boosting | 317.29 | 255.92 |

**WP Basin Only (Submission Baseline)**

| Horizon | Model | RMSE (km) | MAE (km) |
|---------|-------|-----------|----------|
| 6h | Gradient Boosting | 14.47 | 11.53 |
| 12h | Gradient Boosting | 32.07 | 24.14 |
| 24h | Gradient Boosting | 78.77 | 60.43 |
| 48h | Gradient Boosting | 191.13 | 153.00 |
| 72h | XGBoost | 331.72 | 268.97 |

**Key Findings**:
- WP Basin-only models show **better performance at short-to-medium horizons** (6-24h) compared to global models
- Gradient Boosting is the dominant model across most horizons
- Error grows approximately linearly with forecast horizon (expected behavior for track prediction)
- Full metrics available in `train_wp_performance.csv`

### Outputs for Submission

**Metrics & Data**:
- `train_wp_performance.csv`: Complete performance metrics for all models and horizons
- `datasets/ibtracs_feat.csv`: Engineered features used for training
- `datasets/ibtracs_with_era5_spatial.csv`: ERA5-enhanced features (optional)

**Visualizations** (in `outputs/`):
- `error_metrics_barplots.png`: RMSE/MAE comparison across models
- `error_metrics_progression.png`: Error growth with forecast horizon
- `feature_importance_evolution.png`: Top features per horizon
- `rmse_heatmap.png`: Horizon × model performance heatmap
- `persistence_vs_ml_comparison.png`: ML vs baseline comparison
- `skill_score_vs_persistence.png`: Skill improvement over persistence
- `top_20_features_overall.png`: Most important predictors
- `storm_maps/`: Interactive HTML maps of example storm tracks

---

## Reproducibility Instructions

### For the Grader

1. **Verify data files exist**:
   - `datasets/ibtracs_all.csv` (raw data)
   - `datasets/ibtracs_clean.csv` (cleaned data)
   - `datasets/ibtracs_feat.csv` (engineered features)

2. **Run notebooks in order**:
   ```
   1. eda.ipynb           # Data exploration & cleaning
   2. feat_eng.py         # Feature engineering (or use existing datasets/ibtracs_feat.csv)
   3. train_wp.ipynb      # WP basin training (SUBMISSION BASELINE)
   4. train_with_era5.ipynb  # Optional: ERA5-enhanced models
   ```

3. **Check outputs**:
   - Metrics in `train_wp_performance.csv` match reported values
   - Visualizations generated in `outputs/`
   - Storm maps in `outputs/storm_maps/`

### Technical Details

**Distance Computation**: Geodesic (great-circle) distance using Haversine formula with Earth radius = 6371 km

**Train/Test Split**: Storm-level chronological split (no data leakage):
- Training: ~80-90% of storms (earlier years)
- Testing: ~10-20% of storms (recent years)
- Split ensures no overlap of individual storms between train/test

**Models Trained**:
- Ridge Regression (linear baseline)
- Gradient Boosting (sklearn GradientBoostingRegressor)
- XGBoost (xgboost.XGBRegressor)
- Random Forest (sklearn RandomForestRegressor)

---

## Notes for Professor

**Submission Baseline**: The **WP Basin-only model** (`train_wp.ipynb`) is provided as the primary submission because:
1. Better performance at operationally critical short horizons (6-24h)
2. Simpler pipeline without external ERA5 data dependency
3. More robust to real-time forecasting constraints

**ERA5 Branch**: Included as supplementary analysis showing that additional environmental data does not consistently improve forecast skill in current implementation. Future work could explore selective feature integration.

**Model Selection**: Best model chosen per horizon based on validation RMSE (results stored in `train_wp_performance.csv`).

---

## Submission Checklist

- [x] `train_wp.ipynb` — WP basin training notebook (executable)
- [x] `train_with_era5.ipynb` — ERA5-enhanced training (executable)  
- [x] `eda.ipynb` — Data exploration (executable)
- [x] `feat_eng.py` — Feature engineering script
- [x] `datasets/` — All dataset files (raw, cleaned, engineered)
- [x] `train_wp_performance.csv` — Complete metrics
- [x] `outputs/` — All visualizations and storm maps
- [x] `README.md` — This file

---