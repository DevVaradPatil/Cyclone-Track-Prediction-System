# Pipeline Audit: Cyclone Track Forecasting
### Files Reviewed: `eda.ipynb` · `feat_eng.py` · `train_wp.ipynb` · `train_with_era5.ipynb`

---

## Table of Contents
1. [Critical Bugs (Break Execution or Silently Corrupt Results)](#1-critical-bugs)
2. [Data Leakage & Fake Performance Boosters](#2-data-leakage--fake-performance-boosters)
3. [Methodological Weaknesses (Not Bugs, but Serious Concerns)](#3-methodological-weaknesses)
4. [Minor Issues & Code Smells](#4-minor-issues--code-smells)
5. [Suggested Improvements](#5-suggested-improvements)

---

## 1. Critical Bugs

### 1.1 `eda.ipynb` — Bad-storm removal has no effect on the saved file
**Severity: High**

`df_final_cleaned` is assigned at the end of **Step 4**:
```python
df_final_cleaned = df_processed.copy()   # ← set here
```
The bad-storm removal (Step 5) is then applied to `df_cleaned`, a different variable:
```python
df_cleaned = df_processed[~all_key_missing].copy()
df_cleaned = df_cleaned[~df_cleaned['SID'].isin(bad_storms)].copy()   # ← only df_cleaned updated
```
But **Step 6 saves `df_final_cleaned`**, which was set before the removal:
```python
df_final_cleaned.to_csv('ibtracs_clean.csv', index=False)   # df_final_cleaned ≠ df_cleaned
```
**Effect:** The "remove storms with >80% missing critical values" step is never applied to the saved `ibtracs_clean.csv`. Downstream feature engineering and training use potentially dirty storms.

---

### 1.2 `train_with_era5.ipynb` — Feature importance cell references wrong dictionary keys
**Severity: High (runtime crash)**

The feature importance cell accesses:
```python
models_dict = all_results['models'][horizon]          # KeyError — key is 'trained_models'
feature_names = all_results['feature_names'][horizon]  # KeyError — key never set
```
The training cell stores results as `all_results['trained_models']`. `feature_names` is never stored. Both will raise `KeyError` on execution.

Additionally, the feature importance analysis in `train_wp.ipynb` does:
```python
model_lat = trained_models[model_name]['lat']   # AttributeError
```
In `train_wp.ipynb`, models are stored as single multi-output objects (not `{'lat': ..., 'lon': ...}` dicts). This crashes at feature importance time.

---

### 1.3 `train_wp.ipynb` — `era5_features_in_model` used but never defined
**Severity: Medium (runtime crash)**

The ERA5 vs IBTrACS contribution block contains:
```python
if era5_features_in_model:   # NameError — variable never set in this notebook
```
This causes a `NameError` at execution unless ERA5 features happen to exist in the dataframe (in which case the block is still semantically wrong).

---

## 2. Data Leakage & Fake Performance Boosters

### 2.1 No temporal train/test split — **biggest inflated-metric risk**
**File:** `train_wp.ipynb`, `train_with_era5.ipynb`

Both notebooks randomly split storms by `SID`:
```python
train_storms, test_storms = train_test_split(valid_storms, test_size=0.1, random_state=42)
```
Since the dataset spans 1980–2024, storms from **1980 can appear in the test set while 2024 storms train the model**. This means:
- The model is only being tested on how well it generalises *across storms*, not *across time*.
- Real deployment requires forecasting **future storms** — temporal generalisation is never measured.
- Metrics reported are systematically optimistic relative to operational performance.

A storm from 1985 in the test set has the same atmospheric climatology era as many training storms, making the test too easy.

---

### 2.2 `year` is a feature — temporal proxy leakage
**File:** `feat_eng.py` → `train_wp.ipynb`, `train_with_era5.ipynb`

`year` is extracted as a feature in `create_temporal_features` and included in `selected_features` under the `temporal` category. Because the train/test split is random (not temporal), the model can learn year-specific patterns from the training set (e.g., "storms in year X tend to recurve") and apply them to nearby test-set years. This does not generalise to operational use where the model must forecast into unseen years.

---

### 2.3 Rolling window features include the current observation
**File:** `feat_eng.py`

All rolling windows use `min_periods=1` with no `.shift()` before rolling, so the "6h rolling mean" actually contains the **current** observation:
```python
df[f'{col}_roll6h_mean'] = df.groupby('SID')[col].transform(
    lambda x: x.rolling(window=2, min_periods=1).mean()   # includes current time step
)
```
For a **feature**, this is technically not leakage (current values are valid inputs). However it makes almost every rolling feature highly correlated with the raw current value, which inflates feature importance for tree-based models and makes the feature set appear more informative than it is. At 6h horizon the "6h roll mean" is essentially just the current value—it adds nothing novel.

---

### 2.4 Rolling window sizes are mislabelled (all windows are larger than claimed)
**File:** `feat_eng.py`

With 6-hourly observations, the correct window sizes should be:

| Claimed label | `window=` used | Actual time coverage |
|---|---|---|
| 6h roll | 2 | 12 h (current + 1 prev) |
| 12h roll | 3 | 18 h |
| 24h roll | 5 | 30 h |
| 48h roll | 9 | 54 h |

This means "24h rolling std" is actually 30h of data, and the model implicitly gets access to a longer history than the label implies, slightly inflating its ability to smooth out noise.

---

### 2.5 One-hot encoding on full dataset before split
**File:** `feat_eng.py` → all training notebooks

`pd.get_dummies` is applied to the **entire dataset** before any train/test split:
```python
basin_dummies = pd.get_dummies(df['BASIN'], prefix='BASIN', dtype=int)
```
Category columns (BASIN, NATURE, TRACK_TYPE) are encoded using the full data's unique values. If the test set contains categories not in the training set, they would be missing — but more relevantly, the encoding schema is determined by the full dataset, which is a mild form of leakage. In practice the impact is low since basins are well-known, but it is methodologically incorrect.

---

### 2.6 `total_distance_km` is a cumulative sum (storm-age proxy)
**File:** `feat_eng.py`

```python
df['total_distance_km'] = df.groupby('SID')['displacement_km'].transform('cumsum')
```
This encodes how old the storm is (how far it has traveled from genesis). It is highly correlated with `storm_age_hours` and indirectly with target latitude/longitude for recurving tracks. It is not leakage per se, but its importance can mislead feature analysis — it ranks highly not because it predicts displacement but because it proxies storm trajectory stage.

---

### 2.7 R² is a misleading metric for track prediction
**File:** `train_wp.ipynb`, `train_with_era5.ipynb`

```python
lat_r2 = r2_score(true_lat, pred_lat)
lon_r2 = r2_score(true_lon, pred_lon)
```
Storm track positions are highly autocorrelated — the future position is very close to the current position, especially at 6h. Even a **persistence model** (predict the current position as the future position) achieves very high R² on lat/lon. Reporting R²(LAT) and R²(LON) close to 1.0 is therefore not evidence of a good model; it merely reflects that positions change slowly. The track distance MAE/RMSE in km is the relevant metric, which is computed but placed secondary.

---

### 2.8 Aggressive 90:10 test split in `train_wp.ipynb`
**File:** `train_wp.ipynb`

```python
train_storms, test_storms = train_test_split(valid_storms, test_size=0.1, random_state=42)
```
Only 10% of storms are held out for testing, vs 20% in `train_with_era5.ipynb`. A smaller test set:
- Has higher variance in metric estimates.
- Tends to produce slightly better-looking metrics (fewer representative edge cases).
- Makes comparison to the ERA5 notebook's reported numbers unfair (different effective test size).

---

### 2.9 `intensity_category` is derived from `WMO_WIND`, a target-correlated predictor
**File:** `feat_eng.py`

```python
df['intensity_category'] = df['WMO_WIND'].apply(get_intensity_category)
```
This is a binned monotonic transform of `WMO_WIND`. Both `intensity_category` and `WMO_WIND` are included simultaneously in the feature set. This is not leakage, but it means the model has two correlated proxies for the same information — one of which rides on the other's contribution, inflating apparent feature count without adding information.

---

## 3. Methodological Weaknesses

### 3.1 No baseline/persistence model comparison
Neither training notebook computes a **persistence baseline** (predict current position as the future position). For 6h forecasting, a persistence model typically achieves ~50–80 km RMSE. Without this benchmark, reported model errors have no context — we cannot tell whether 60 km RMSE at 6h is good or trivially matched by guessing.

---

### 3.2 No cross-validation
A single random split with `random_state=42` is used everywhere. There is no k-fold (or time-series) cross-validation. This means:
- Reported metrics depend heavily on which ~10% of storms happen to be in the test set.
- There is no uncertainty estimate around reported RMSE/MAE values.

---

### 3.3 Missing value imputation with 0 is incorrect for spatial features
**File:** `train_wp.ipynb`, `train_with_era5.ipynb`

```python
X_train = X_train.fillna(0)
X_test  = X_test.fillna(0)
```
Filling `LAT`, `LON`, `LAT_lag1`, `LON_lag1` etc. with 0 places those records at the equator-prime meridian intersection (0°, 0°), which is in the Gulf of Guinea — completely outside any storm basin. This biases the model for records that are first observations of storms (where lag features are NaN). A correct approach would use `-9999` as a sentinel and wrap in an indicator column, or drop the first observation of each storm before training.

---

### 3.4 Separate LAT and LON models (train_with_era5.ipynb) ignore spatial covariance
**File:** `train_with_era5.ipynb`

LAT and LON are trained with completely separate models:
```python
model_lat.fit(X_train_scaled, y_train_lat)
model_lon.fit(X_train_scaled, y_train_lon)
```
This means neither model is aware that the predicted position must be physically consistent — e.g., a storm moving northeast should have both positive Δlat and positive Δlon. By ignoring the joint covariance, the compound track error can exceed what a joint model would produce.

In `train_wp.ipynb` the models are multi-output (correct), but `train_with_era5.ipynb` uses separate models — inconsistent treatment between the two notebooks.

---

### 3.5 Identical `random_state=42` across all horizons means test sets overlap
Because `valid_storms[6h] ⊂ valid_storms[12h] ⊂ ... ⊂ valid_storms[72h]` and all splits use `random_state=42`, the test storms for the 6h model are a subset of the test storms for the 72h model. This is not per-se wrong, but it means the reported errors at different horizons are correlated — they are measured on overlapping storm populations, making it hard to assess whether a model genuinely improves with access to a larger training set.

---

### 3.6 EDA interpolates ALL missing wind/pressure values indiscriminately
**File:** `eda.ipynb`

```python
group_copy[column] = group_copy[column].interpolate(method='time', limit_direction='both')
group_copy[column] = group_copy[column].fillna(method='ffill').fillna(method='bfill')
```
For storms from the pre-satellite era (1980s) with large gaps in WMO_WIND/WMO_PRES, interpolation manufactures plausible but fictitious observations. The model then trains on these synthetic data points as if they were real observations. There is no `limit=` parameter to cap how far interpolation extends across a gap.

---

### 3.7 Storm-based split does not account for spatiotemporal clustering
Storms in the same basin, year, and month are climatologically similar. A random 90:10 storm split does not prevent the training set from containing storms climatologically identical to test storms (e.g., two WP typhoons from August 2010, one in each split). True held-out evaluation would require leaving out entire years or seasons.

---

## 4. Minor Issues & Code Smells

### 4.1 `wind_pres_ratio` and `wind_pres_gradient` are nearly identical
**File:** `feat_eng.py`
```python
df['wind_pres_ratio']    = df['WMO_WIND'] / (df['WMO_PRES'] + 1e-6)
df['wind_pres_gradient'] = df['WMO_WIND'] / (df['WMO_PRES'] + 1e-5)
```
These differ only in the epsilon added to the denominator. Both will produce virtually identical values since WMO_PRES >> 1e-5. One of them is redundant.

---

### 4.2 `acceleration` in `create_trajectory_features` duplicates `STORM_SPEED_change` in `create_motion_features`
**File:** `feat_eng.py`
```python
# In create_motion_features:
df['STORM_SPEED_change'] = df.groupby('SID')['STORM_SPEED'].diff()

# In create_trajectory_features:
df['acceleration'] = df.groupby('SID')['STORM_SPEED'].diff()
```
These produce identical columns under different names. One is dead weight in the feature set.

---

### 4.3 `pressure_curvature` is dropped then recomputed in adjacent features
**File:** `feat_eng.py`
The first derivative of pressure is created, used for a 2nd derivative, then the first derivative is dropped:
```python
df['WMO_PRES_1st_deriv'] = df.groupby('SID')['WMO_PRES'].diff()
df['pressure_curvature'] = df.groupby('SID')['WMO_PRES_1st_deriv'].diff()
df.drop(['WMO_PRES_1st_deriv'], axis=1, inplace=True)
```
`WMO_PRES_change` is computed separately in the same function and is the same thing as `WMO_PRES_1st_deriv`. The code could reuse it.

---

### 4.4 `lat_lon_interaction` (LAT × LON) is dimensionally meaningless
**File:** `feat_eng.py`
The comment says "proxy for climatological SST patterns." The product of degrees-latitude and degrees-longitude has no physical meaning. Proper SST proxying would require the actual SST field (available via ERA5) or at least a monotonic basin-specific transform.

---

### 4.5 `dayofyear` and `dayofyear_sin/cos` are redundant with `month_sin/cos` + `day`
**File:** `feat_eng.py`
`dayofyear` encodes the same seasonal cycle as `month`. `dayofyear_sin/cos` largely subsumes `month_sin/cos`. All four are included, creating collinearity without additional information.

---

### 4.6 `DIST2LAND` is loaded in EDA but dropped in feature engineering
**File:** `eda.ipynb` includes `DIST2LAND` in `required_columns`, but `feat_eng.py` never uses `DIST2LAND` in any feature group. This potentially useful predictor (proximity to land affects intensity and track) is simply discarded.

---

### 4.7 Inconsistent model dictionaries between notebooks
`train_wp.ipynb` has `GradientBoostingRegressor` commented out. `train_with_era5.ipynb` includes it. The summary cells in `train_wp.ipynb` (e.g., the final table) hard-code all four model names including `Gradient Boosting`, which will raise a `KeyError` or show NaN rows when that model is absent.

---

### 4.8 `angular_momentum` (LAT × LON_velocity - LON × LAT_velocity) mixes coordinate units
**File:** `feat_eng.py`
`LAT`, `LON` are in degrees; `LAT_velocity`, `LON_velocity` are in degrees/hour. The resulting `angular_momentum` has units of degrees²/hour, which has no physical meaning as angular momentum (which requires radians and metres). It is just a mathematical combination with no meteorological interpretation.

---

## 5. Suggested Improvements

### 5.1 Use a temporal holdout for honest evaluation
Train on storms from 1980–2018 and test on 2019–2024. This mirrors operational use where the model forecasts **future** storms, not random past storms.

### 5.2 Add a persistence baseline
Before reporting model RMSE, compute the RMSE of the naive persistence forecast (predict current position as future position at each horizon). All models should comfortably beat this baseline; if they don't, the model is not useful.

### 5.3 Fix df_final_cleaned → df_cleaned inconsistency in EDA
The saved `ibtracs_clean.csv` should use `df_cleaned` (the one that had bad storms removed), not `df_final_cleaned`.

### 5.4 Shift rolling features by 1 to avoid including current observation
```python
lambda x: x.shift(1).rolling(window=4, min_periods=1).mean()  # true 24h lookback
```
This ensures rolling features represent purely historical context, not the current value repackaged.

### 5.5 Fix rolling window sizes to match their labels
| Desired window | Correct `window=` value |
|---|---|
| 6h (1 past obs) | 1 (shift only; just use lag1) |
| 12h (2 obs) | 2 |
| 24h (4 obs) | 4 |
| 48h (8 obs) | 8 |

### 5.6 Replace 0-fill for spatial NaNs with a dedicated missing indicator
Create a binary `{feature}_is_missing` flag and impute with the training-set median (or per-storm last valid value). Do not place storms at coordinate (0, 0).

### 5.7 Use Skill Score instead of (or alongside) R²
Report the **Skill Score** relative to persistence:
```
SS = 1 - RMSE_model / RMSE_persistence
```
A positive skill score confirms the model adds value over doing nothing.

### 5.8 Joint lat/lon prediction in train_with_era5.ipynb
Either use `MultiOutputRegressor` consistently, or use a single `XGBRegressor` / `RandomForestRegressor` with a 2-column target array, so the model can capture the covariance between predicted latitude and longitude. This is already done correctly in `train_wp.ipynb` — apply the same approach to `train_with_era5.ipynb`.

### 5.9 Add cross-validation
Use `sklearn.model_selection.cross_val_score` with a custom time-series split or `GroupShuffleSplit` (grouping by storm) for robust metric estimates with confidence intervals.

### 5.10 Include DIST2LAND as a feature
Distance to land affects both track (land interaction, friction) and intensity (landfall weakening). It is already loaded in EDA and available in `ibtracs_clean.csv` — it should be added to the feature set in `feat_eng.py`.

### 5.11 Remove or justify `year` as a feature
Either drop `year` from features to avoid temporal overfitting, or handle it by anchoring training only to post-2000 data (where satellite coverage is uniform and `year` carries less spurious signal).

### 5.12 Drop first-observation rows from training
The first observation of each storm has NaN for all lag and motion features. These rows are filled with 0 and included in training, teaching the model an incorrect "first observation" pattern. Dropping them produces a cleaner training set at mild cost to sample size.

### 5.13 Remove the redundant `wind_pres_gradient` feature and unify `acceleration`/`STORM_SPEED_change`
These duplicates waste feature space and confuse feature importances.

---

## Summary Table

| # | File | Severity | Category | Issue |
|---|---|---|---|---|
| 1.1 | `eda.ipynb` | 🔴 High | Bug | Saved file skips bad-storm removal (`df_final_cleaned` ≠ `df_cleaned`) |
| 1.2 | `train_with_era5.ipynb` | 🔴 High | Bug | `all_results['models']` / `all_results['feature_names']` KeyError crash |
| 1.2 | `train_wp.ipynb` | 🔴 High | Bug | Feature importance crashes accessing `model['lat']` on multi-output model |
| 1.3 | `train_wp.ipynb` | 🟠 Med | Bug | `era5_features_in_model` NameError |
| 2.1 | Both training | 🔴 High | Fake boost | Random storm split — no temporal generalisation measured |
| 2.2 | Both training | 🟠 Med | Fake boost | `year` feature allows temporal memorisation |
| 2.3 | `feat_eng.py` | 🟠 Med | Fake boost | Rolling features include current observation |
| 2.4 | `feat_eng.py` | 🟡 Low | Misleading | Rolling window sizes mislabelled (all larger than claimed) |
| 2.5 | `feat_eng.py` | 🟡 Low | Leakage | One-hot encoding on full dataset before split |
| 2.7 | Both training | 🟠 Med | Misleading | R² metric is near-trivially high for autocorrelated positions |
| 2.8 | `train_wp.ipynb` | 🟠 Med | Fake boost | 90:10 split inflates metrics vs 80:20 in ERA5 notebook |
| 3.1 | Both training | 🔴 High | Missing | No persistence baseline — reported errors have no context |
| 3.2 | Both training | 🟠 Med | Weakness | No cross-validation — metrics depend on single random seed |
| 3.3 | Both training | 🟠 Med | Bug/Bias | Missing lag features filled with 0 (misplaces storm at 0°,0°) |
| 3.4 | `train_with_era5.ipynb` | 🟠 Med | Weakness | Separate LAT/LON models ignore joint covariance |
| 3.6 | `eda.ipynb` | 🟡 Low | Bias | Unlimited interpolation over large gaps manufactures data |
| 4.1 | `feat_eng.py` | 🟡 Low | Redundancy | `wind_pres_ratio` ≈ `wind_pres_gradient` (duplicate feature) |
| 4.2 | `feat_eng.py` | 🟡 Low | Redundancy | `acceleration` ≡ `STORM_SPEED_change` |
| 4.6 | `feat_eng.py` | 🟡 Low | Missing | `DIST2LAND` loaded but never used |
| 4.7 | `train_wp.ipynb` | 🟡 Low | Bug | Gradient Boosting commented out but hard-coded in summary table |

---
*Audit date: 2026-02-20*
