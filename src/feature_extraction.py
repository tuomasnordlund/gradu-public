import numpy as np
import pandas as pd

from utils import scale_data
from config import configs
from globals import ALT_NAMES_BY_MACHINE, TEST_MACHINES

from sklearn.decomposition import PCA, KernelPCA

feature_config = configs['feature_config']

def check_configs(feat_config):
    """Some sanity checks for configurations."""
    if (feat_config['data_type'] != 'point') & (feat_config['data_type'] != 'sub'):
        print('Data type must be either \"point\" or \"sub\".')
        return False
    if feat_config['pca_type'] is not None:
        if (feat_config['pca_type'] != 'linear') & (feat_config['pca_type'] != 'kernel'):
            print('PCA type must be either \"linear\" or \"kernel\".')
            return False
        
    if (feat_config['pca_type'] is None) & (feat_config['pca_n_components'] < 2):
        print('Trying to perform PCA with < 2 components.')
        return False
    if feat_config['data_type'] == 'sub':
        if (feat_config['multi_index'] == False) & (feat_config['pca_type'] is None):
            print('Use either MultiIndex or PCA when stacking subsequences.')
            return False
    return True


def handle_series_nans(data_orig: pd.Series, multi_index, 
                       max_small_gap=9, max_gap=90, daily_size=90):
    # Trim NaNs from head/tail
    data = data_orig.loc[data_orig.first_valid_index():data_orig.last_valid_index()].copy()

    # Identify runs of NaNs
    is_nan = data.isna()
    groups = (is_nan != is_nan.shift()).cumsum()  # group NaN and non-NaN blocks
    nan_blocks = data[is_nan].groupby(groups[is_nan])
    
    for _, idx in nan_blocks.groups.items():
        block_len = len(idx)

        if block_len <= max_small_gap:
            # Small gap: interpolate
            data.loc[idx] = np.nan  # leave for interpolation
        elif block_len <= max_gap:
            # Large gap: fill from previous day
            data.loc[idx] = data.shift(daily_size).loc[idx]

    # Now interpolate remaining small gaps
    data = data.interpolate(limit=max_small_gap, limit_direction='both')

    first_day = data.index[0].strftime('%Y-%m-%d')
    first_vals = data.loc[first_day]

    if multi_index:
        # Get first day and drop values if not full day    
        if len(first_vals) != 90:
            data = data.drop(index=first_vals.index)
    else:
        # Handle case where first day has a large gap
        if first_vals.isna().sum() > 0:
            data = data.drop(index=first_vals.index)
        # Drop the sensor if gaps bigger than `max_gap` remain
        if data.isna().sum() > 0:
            return None
        
    return data


def rolling_distance(a, b, window_size):
    s = (pd.Series(a) - pd.Series(b))**2
    distances = s.rolling(window=window_size, min_periods=90).apply(
        lambda x: np.sqrt(x.sum()))
    
    return distances


def get_feature_df(data_orig: pd.Series, total_mean):
    series = data_orig.copy()

    def get_window_size(val, default):
        """Check if window size is defined. """
        if isinstance(val, bool):
            return default*90
        else: return val*90

    feat_dict = {}
    # ====== Feature engineering ======
    window_size = feature_config['window_size']

    # Rolling mean, standard deviation and maxima and difference series
    for feat in ['mean', 'std', 'max']:
        if feature_config[feat]:
            window = get_window_size(feature_config[feat], window_size)
            func = getattr(series.rolling(window, min_periods=90), feat)
            moving_val = func()
            feat_dict[feat] = moving_val

            if feature_config[f'{feat}_diff']:
                diff = moving_val.diff(feature_config[f'{feat}_diff']*90).abs()
                feat_dict[f'{feat}_diff'] = diff
    
    # Rolling distance and difference series
    if feature_config['dist']:
        window = get_window_size(feature_config['dist'], window_size)
        moving_dist = rolling_distance(series, total_mean, window)
        feat_dict['dist'] = moving_dist

        if feature_config['dist_diff']:
            if isinstance(feature_config['dist_diff'], int):
                lags = list(feature_config['dist_diff'])
            else:
                lags = feature_config['dist_diff']
            
            for lag in lags:
                feat_dict[f'dist_diff_{lag}d'] = moving_dist.diff(lag*90).abs()
    
    # Sensor group mean and rolling standard deviation
    if feature_config['total_avg']:
        feat_dict['total_avg'] = total_mean
    if feature_config['total_std']:
        window = get_window_size(feature_config['total_std'], window_size)
        moving_total_std = total_mean.rolling(window, min_periods=90).std()
        feat_dict['total_std'] = moving_total_std
    
    # Time features
    for feature in feature_config['time_features']:
        time_feat_arr = np.array(getattr(series.index, feature, None))
        if time_feat_arr[0] is not None:
            feat_dict[feature] = time_feat_arr

    df_features = pd.DataFrame(feat_dict, index=series.index)

    # Fill NaNs
    df_features.fillna(0, inplace=True)

    return df_features


def make_subsequences(series):
    series = series.loc[series.first_valid_index():series.last_valid_index()]

    # Get individual days
    dates = series.index.normalize().unique()

    # Get only full days (drop the rest from the end)
    vals = series.values
    n_over = len(vals) % 90
    if n_over > 0:
        vals = vals[:-n_over]
        dates = dates[:-1]

    # Reshape data, assuming that first value begins a new day
    data_reshaped = pd.DataFrame(vals.reshape((-1,90)), index=dates)
    return data_reshaped


def preprocess_subsequences(df_sensor_orig, df_feats_orig, pca):
    df_sensor, df_feats = df_sensor_orig.copy(), df_feats_orig.copy()

    # Find and drop days with NaNs (previous NaN handling can fail)
    nan_indices = df_sensor.loc[df_sensor.isnull().any(axis=1)].index
    df_sensor = df_sensor.dropna()

    # Scale measurements
    df_sensor, _ = scale_data(df_sensor)

    if pca is not None:
        # Reduce dimensions with `pca`
        df_sensor_reduced = pca.fit_transform(df_sensor)
        df_sensor = pd.DataFrame(
            df_sensor_reduced, 
            index = df_sensor.index,
            columns=[f'pca{i+1}' for i in range(df_sensor_reduced.shape[1])]
        )

    # Get last row of each day in features DataFrame
    df_feats = df_feats.groupby(df_feats.index.normalize()).tail(1)
    df_feats.index = df_feats.index.normalize()

    # Drop the same days as from the measurements DataFrame
    df_feats = df_feats.drop(index=nan_indices)

    # Ensure equal lengths
    if df_feats.index[-1] != df_sensor.index[-1]:
        df_feats = df_feats.drop(
            index=df_feats.index[-1])

    return df_sensor, df_feats


def preprocess(raw_data):
    # Sanity check for configurations
    if not check_configs(feature_config):
        return
    
    data = raw_data.copy()

    max_gap = feature_config['max_gap']
    concat_axis=1

    # Calculate mean for whole group for each timestamp
    total_mean = data.mean(axis=1)

    sensors = []
    for col in data.columns:
        series = data[col].copy()
        
        # Get sensor name
        sensor_name = series.name.split('_', 1)[1]
        alt_name = ALT_NAMES_BY_MACHINE[sensor_name]

        series = series.rename('value')

        # ======= Handling missing values =======
        series = handle_series_nans(series, max_gap=max_gap*90)
        if series is None:
            continue

        # ======= Generating features =======
        df_features = get_feature_df(series, total_mean)

        # ======= Sensor dataset formation =======
        if feature_config['pca_type'] == 'linear':
            pca = PCA(n_components=feature_config['pca_n_components'])
        elif feature_config['pca_type'] == 'kernel':
            pca = KernelPCA(n_components=feature_config['pca_n_components'])
        else:
            pca = None

        if feature_config['data_type'] == 'sub':
            series = make_subsequences(series)
            series, df_features = preprocess_subsequences(series, df_features, pca)

            pca = None      # No need to do PCA later

        else:
            series, _ = scale_data(series)
        
        df_features, _ = scale_data(series)
        df_full = pd.concat([series, df_features], axis=1)
        
        # ======= Set appropriate index/column labels =======
        if feature_config['multi_index']:
            # Set sensor as another index level
            tuples = list(zip(df_full.index, [alt_name]*len(series.index)))
            idx = pd.MultiIndex.from_tuples(tuples, names=["time", "sensor"])
            df_full.index = idx

            # Make response variable
            if alt_name == '3A':
                cutoff = pd.Timestamp("2024-05-01")
                y_true = (df_full.index >= cutoff).astype(int)
            elif np.isin(sensor_name, TEST_MACHINES):
                y_true = np.nan
            else:
                y_true = np.zeros(df_full.shape[0])
            df_full['y'] = y_true

            concat_axis = 0
        
        else:
            df_full = df_full.rename({col: f'{col}_{sensor_name}' for col in df_full.columns})
            cutoff = pd.Timestamp("2024-05-01")
            y_true = (df_full.index >= cutoff).astype(int)
        
        sensors.append(df_full)
    
    df = pd.append(sensors, axis=concat_axis)

    if not feature_config['multi_index']:
        valid = data.dropna(how='any')
        first_valid = valid.index[0]
        last_valid = valid.index[-1]

        print("First valid:", first_valid)
        print("Last valid:", last_valid)

        data = data.loc[first_valid:last_valid].copy()

    if pca is not None:
        index = df.index
        df = pca.fit_transform(df)
        df = pd.DataFrame(
            df, index = index,
            columns=[f'pca{i+1}' for i in range(df.shape[1])]
        )
    

    return df
    



