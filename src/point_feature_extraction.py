import numpy as np
import pandas as pd

from utils import scale_data


def handle_nans(data, max_small_gap=9, daily_size=90):
    data_clean = data.copy()

    # Boolean mask for February 29
    leap_mask = (data.index.month == 2) & (data.index.day == 29)

    # Drop leap-day rows
    data_clean = data_clean[~leap_mask]
    
    # Drop laitedata_617
    if 'value_laitedata_617' in data_clean.columns:
        print('Faulty sensor in dataset, dropping column.')
        data_clean = data_clean.drop(columns=['value_laitedata_617'])
    
    for col in data_clean.columns:
        s = data_clean[col].copy()
        
        # Identify runs of NaNs
        is_nan = s.isna()
        groups = (is_nan != is_nan.shift()).cumsum()  # group NaN and non-NaN blocks
        nan_blocks = s[is_nan].groupby(groups[is_nan])
        
        for _, idx in nan_blocks.groups.items():
            block_len = len(idx)

            if block_len <= max_small_gap:
                # --- Small gap: interpolate ---
                s.loc[idx] = np.nan  # leave for interpolation
            else:
                # --- Large gap: fill from previous day ---
                # Shift back by one day (90 items)
                s.loc[idx] = s.shift(daily_size).loc[idx]

        # Now interpolate remaining small gaps
        s = s.interpolate(limit=max_small_gap, limit_direction='both')

        data_clean[col] = s

    return data_clean


def rolling_distance(a, b, window_size = pd.Timedelta('30d')):
    timesteps = window_size.days*90
    s = (pd.Series(a) - pd.Series(b))**2
    
    distances = s.rolling(window=int(timesteps), min_periods=90).apply(
        lambda x: np.sqrt(x.sum()))
    
    return distances


def make_measurement_features(data, scale=False, scaler=None):
    data_feats = data.copy()
    data_feats = handle_nans(data_feats)

    if scale:
        data_feats, scaler = scale_data(data_feats, scaler=scaler)

    total_avg = data_feats.mean(axis=1)

    for col in data.columns:
        machine = col.split('_', 1)[1]

        series = data_feats[col]

        moving_mean = series.rolling(90*30, min_periods=90).mean()
        moving_std = series.rolling(90*30, min_periods=90).std()
        moving_max = series.rolling(90*30, min_periods=90).max()
        moving_dist = rolling_distance(series, total_avg)
        
        data_feats[f'avg_{machine}'] = moving_mean
        data_feats[f'std_{machine}'] = moving_std
        data_feats[f'max_{machine}'] = moving_max
        data_feats[f'dist_{machine}'] = moving_dist

    data_feats['total_avg'] = total_avg
    data_feats.bfill(inplace=True)

    return data_feats, scaler


def extract_time(data):
    data_new = data.copy()
    data_new['day'] = np.array(data.index.day)
    data_new['month'] = np.array(data.index.month)
    data_new['dayofyear'] = np.array(data.index.dayofyear)
    #data_new['year'] = np.array(data.index.year)
    #data_new['week'] = np.array(data.index.isocalendar().week)
    
    return data_new


def preprocess(raw_data, scale=True, scaler=None):
    data = raw_data.copy()

    data = handle_nans(data)
    data, scaler = make_measurement_features(data, scale=scale, scaler=scaler)
    data = extract_time(data)

    return data, scaler

