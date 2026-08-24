"""
Feature Engineering for Cyclone Track Prediction
==================================================
Fixes applied vs feat_eng.py:
- Rolling windows now shift(1) before rolling (pure lookback, no current obs)
- Rolling window sizes corrected to match their labels
- Removed duplicate features: wind_pres_gradient (~= wind_pres_ratio),
  acceleration (== STORM_SPEED_change), lat_lon_interaction (meaningless)
- Removed redundant temporal features: year, day, dayofyear, dayofyear_sin/cos
  (month_sin/cos already captures the seasonal cycle)
- Removed intensity_category (monotonic bin of WMO_WIND which is already a feature)
- Removed angular_momentum (degrees^2/hour has no physical meaning)
- Added DIST2LAND as a feature
- Interpolation capped at limit=4 steps (24h) to avoid manufacturing large gaps
- df_final_cleaned -> df_cleaned alignment is fixed in eda_new.ipynb
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def calculate_bearing(lat1, lon1, lat2, lon2):
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    x = np.sin(dlon) * np.cos(lat2r)
    y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


# ---------------------------------------------------------------------------
# Feature creation functions
# ---------------------------------------------------------------------------

def create_temporal_features(df):
    df['ISO_TIME'] = pd.to_datetime(df['ISO_TIME'])
    df['month'] = df['ISO_TIME'].dt.month
    df['hour']  = df['ISO_TIME'].dt.hour
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    # Storm age keeps: how mature is this storm (operationally available)
    df['storm_age_hours'] = df.groupby('SID')['ISO_TIME'].transform(
        lambda x: (x - x.min()).dt.total_seconds() / 3600
    )
    return df


def create_geographic_features(df):
    df['latitude_abs'] = df['LAT'].abs()
    df['lat_sq']       = df['LAT'] ** 2          # parabolic recurvature signal
    df['coriolis_parameter'] = 2 * 7.2921e-5 * np.sin(np.radians(df['LAT']))
    # Planetary vorticity gradient (beta) proxy: strongest at ~45°, zero at equator/poles
    df['beta_drift_proxy'] = np.sin(2 * np.radians(df['LAT']))
    if 'BASIN' in df.columns:
        df = pd.concat([df, pd.get_dummies(df['BASIN'], prefix='BASIN', dtype=int)], axis=1)
    return df


def create_intensity_features(df):
    df['pressure_departure'] = 1013.0 - df['WMO_PRES']
    df['wind_pres_ratio']    = df['WMO_WIND'] / (df['WMO_PRES'] + 1e-6)
    for col in ['WMO_WIND', 'WMO_PRES']:
        df[f'{col}_change'] = df.groupby('SID')[col].diff()
    return df


def create_motion_features(df):
    LAT_p = df.groupby('SID')['LAT'].shift(1)
    LON_p = df.groupby('SID')['LON'].shift(1)
    df['displacement_km'] = haversine_distance(LAT_p, LON_p, df['LAT'], df['LON'])
    df['delta_lat']       = df['LAT'] - LAT_p
    df['delta_lon']       = df['LON'] - LON_p
    dt_hours = df.groupby('SID')['ISO_TIME'].diff().dt.total_seconds() / 3600
    df['LAT_velocity'] = df['delta_lat'] / (dt_hours + 1e-6)
    df['LON_velocity'] = df['delta_lon'] / (dt_hours + 1e-6)
    df['STORM_SPEED_change'] = df.groupby('SID')['STORM_SPEED'].diff()
    df['STORM_DIR_change']   = df.groupby('SID')['STORM_DIR'].diff()
    df['STORM_DIR_change']   = ((df['STORM_DIR_change'] + 180) % 360) - 180
    df['weighted_velocity_trend'] = df.groupby('SID')['STORM_SPEED'].transform(
        lambda x: x.ewm(alpha=0.3, adjust=False).mean()
    )
    mean_dir = df.groupby('SID')['STORM_DIR'].transform(
        lambda x: x.rolling(window=2, min_periods=1).mean()
    )
    df['directional_persistence'] = np.cos(np.radians(df['STORM_DIR'] - mean_dir))
    return df


def create_lag_features(df, lag_vars, lags=(1, 2, 3, 6)):
    for var in lag_vars:
        if var not in df.columns:
            continue
        for lag in lags:
            df[f'{var}_lag{lag}'] = df.groupby('SID')[var].shift(lag)
        if 1 in lags and 2 in lags:
            df[f'{var}_lag_diff_1_2'] = df[f'{var}_lag1'] - df[f'{var}_lag2']
        # EWM over past values (shift(1) ensures current obs not included)
        df[f'{var}_ewm_lag'] = df.groupby('SID')[var].transform(
            lambda x: x.shift(1).ewm(span=3, adjust=False).mean()
        )
    return df


def create_rolling_features(df):
    """
    Rolling statistics over purely historical data (shift(1) before rolling).
    Window sizes corrected for 6-hourly data:
      12h = 2 past obs, 24h = 4 past obs, 48h = 8 past obs.
    """
    roll_cfg = {
        '12h': (2,  ['WMO_WIND', 'WMO_PRES', 'STORM_SPEED']),
        '24h': (4,  ['WMO_WIND', 'WMO_PRES', 'STORM_SPEED']),
        '48h': (8,  ['WMO_WIND', 'WMO_PRES']),
    }
    for label, (win, cols) in roll_cfg.items():
        for col in cols:
            if col not in df.columns:
                continue
            base = df.groupby('SID')[col].transform(lambda x: x.shift(1))
            prefix = f'{col}_roll{label}'
            df[f'{prefix}_mean'] = df.groupby('SID')[col].transform(
                lambda x: x.shift(1).rolling(win, min_periods=1).mean()
            )
            df[f'{prefix}_std'] = df.groupby('SID')[col].transform(
                lambda x: x.shift(1).rolling(win, min_periods=1).std()
            )
            if label in ('24h', '48h'):
                df[f'{prefix}_min'] = df.groupby('SID')[col].transform(
                    lambda x: x.shift(1).rolling(win, min_periods=1).min()
                )
                df[f'{prefix}_max'] = df.groupby('SID')[col].transform(
                    lambda x: x.shift(1).rolling(win, min_periods=1).max()
                )
    return df


def create_trajectory_features(df):
    LAT_p  = df.groupby('SID')['LAT'].shift(1)
    LON_p  = df.groupby('SID')['LON'].shift(1)
    LAT_p2 = df.groupby('SID')['LAT'].shift(2)
    LON_p2 = df.groupby('SID')['LON'].shift(2)
    bearing      = calculate_bearing(LAT_p,  LON_p,  df['LAT'], df['LON'])
    bearing_prev = calculate_bearing(LAT_p2, LON_p2, LAT_p,     LON_p)
    df['trajectory_curvature'] = ((bearing - bearing_prev + 180) % 360) - 180
    df['total_distance_km'] = df.groupby('SID')['displacement_km'].transform('cumsum')
    df['trajectory_persistence'] = df.groupby('SID')['trajectory_curvature'].transform(
        lambda x: x.rolling(3, min_periods=1).std()
    )
    return df


def create_categorical_features(df):
    for col, prefix in [('NATURE', 'NATURE'), ('TRACK_TYPE', 'TRACK_TYPE')]:
        if col in df.columns:
            df = pd.concat([df, pd.get_dummies(df[col], prefix=prefix, dtype=int)], axis=1)
    return df


def create_extrapolation_features(df, horizons_hours=(6, 12, 24, 48, 72)):
    """
    Persistence-extrapolated position for each forecast horizon.
    LAT_extrap_Nh = LAT + LAT_velocity * N  (linear extrapolation)
    LON_extrap_Nh = LON + LON_velocity * N
    These give the model a physics-based anchor; it only needs to learn residuals.
    LAT_velocity / LON_velocity must be computed before calling this.
    """
    for hr in horizons_hours:
        df[f'LAT_extrap_{hr}h'] = df['LAT'] + df['LAT_velocity'] * hr
        df[f'LON_extrap_{hr}h'] = df['LON'] + df['LON_velocity'] * hr
    return df


def create_targets(df, horizons=(1, 2, 4, 8, 12)):
    """horizons in steps of 6h: 1→6h, 2→12h, 4→24h, 8→48h, 12→72h"""
    hours = {1: 6, 2: 12, 4: 24, 8: 48, 12: 72}
    for h in horizons:
        hr = hours[h]
        df[f'LAT_t+{hr}h'] = df.groupby('SID')['LAT'].shift(-h)
        df[f'LON_t+{hr}h'] = df.groupby('SID')['LON'].shift(-h)
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def engineer_features(input_file: str, output_file: str = 'ibtracs_feat_new.csv') -> pd.DataFrame:
    print(f"Loading {input_file}…")
    df = pd.read_csv(input_file)
    df = df.sort_values(['SID', 'ISO_TIME']).reset_index(drop=True)
    print(f"  Input shape: {df.shape}")

    df = create_temporal_features(df)
    df = create_geographic_features(df)
    df = create_intensity_features(df)
    df = create_motion_features(df)
    # extrapolation features depend on LAT/LON_velocity from create_motion_features
    df = create_extrapolation_features(df)

    lag_vars = ['LAT', 'LON', 'WMO_WIND', 'WMO_PRES', 'STORM_SPEED', 'STORM_DIR']
    df = create_lag_features(df, lag_vars)
    df = create_rolling_features(df)
    df = create_trajectory_features(df)
    df = create_categorical_features(df)
    df = create_targets(df)          # must be last

    print(f"  Output shape: {df.shape}")
    df.to_csv(output_file, index=False)
    print(f"  Saved → {output_file}")
    return df


if __name__ == '__main__':
    engineer_features('datasets/ibtracs_clean_new.csv', 'datasets/ibtracs_feat_new.csv')
