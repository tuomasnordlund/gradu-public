import numpy as np
import pandas as pd

from utils import scale_data, load_data
from config import configs
from globals import ALT_NAMES_BY_MACHINE, TEST_MACHINES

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
        
    #if (feat_config['pca_type'] is not None) & (feat_config['pca_n_components'] < 2):
    #    print('Trying to perform PCA with < 2 components.')
    #    return False
    
    if feat_config['data_type'] == 'sub':
        if (feat_config['multi_index'] == False) & (feat_config['pca_type'] is None):
            print('Use either MultiIndex or PCA when stacking subsequences.')
            return False
        
        elif feat_config['multi_index'] == False:
            print('Stacking subsequences without MultiIndexing will cut all dates after 2024-05-01!')
    
    return True


def handle_series_nans(data_orig: pd.Series, data_type, multi_index,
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

    if data_type=='point':
        # Handle case where first day has a large gap
        first_day = data.index[0].strftime('%Y-%m-%d')
        first_vals = data.loc[first_day]

        if first_vals.isna().sum() > 0:
            data = data.drop(index=first_vals.index)
    
        # Drop the sensor if gaps bigger than `max_gap` remain
        if data.isna().sum() > 0:
            return None
        
    return data


def rolling_distance(a, b, window_size):
    s = (pd.Series(a) - pd.Series(b))**2
    distances = s.rolling(window=window_size, min_periods=7*90).apply(
        lambda x: np.sqrt(x.sum()))
    
    return distances


def get_feature_df(data_orig: pd.Series, total_mean):
    """
    Creates features to dataset according to `config.py`.
    NaNs in rolling window features are filled with backward 
    propagation strategy. In differenced series the expectation 
    is that the difference varies around zero, so NaNs are 
    filled with zeros.
    """
    series = data_orig.copy()

    def get_window_size(val, default):
        """Check if window size is defined. """
        if isinstance(val, bool):
            return default*90
        else: return val*90

    feat_dict = {}
    # ====== Feature engineering ======
    window_size = feature_config['window_size']

    # Rolling mean and standard deviation and difference series
    for feat in ['mean', 'std']:
        if feature_config[feat]:
            window = get_window_size(feature_config[feat], window_size)
            func = getattr(series.rolling(window, min_periods=7*90), feat)
            moving_val = func()
            feat_dict[feat] = moving_val.bfill()

            if feature_config[f'{feat}_diff']:
                diff = moving_val.diff(feature_config[f'{feat}_diff']*90)
                feat_dict[f'{feat}_diff'] = diff.fillna(0)
    
    # Rolling mean of daily maxima and difference series
    if feature_config['max']:
        window = get_window_size(feature_config['max'], window_size)
        moving_val = series.rolling('1D').max()
        moving_val = moving_val.rolling(window, min_periods=7*90).mean()
        feat_dict['max'] = moving_val.bfill()
        
        if feature_config['max_diff']:
            diff = moving_val.diff(feature_config['max_diff']*90)
            feat_dict['max_diff'] = diff.fillna(0)
    
    # Rolling distance and difference series
    if feature_config['dist']:
        window = get_window_size(feature_config['dist'], window_size)
        moving_dist = rolling_distance(series, total_mean, window)
        feat_dict['dist'] = moving_dist.bfill()

        if feature_config['dist_diff']:
            if isinstance(feature_config['dist_diff'], int):
                lags = list(feature_config['dist_diff'])
            else:
                lags = feature_config['dist_diff']
            
            for lag in lags:
                feat_dict[f'dist_diff_{lag}d'] = moving_dist.diff(lag*90).fillna(0)
    
    # Sensor group mean and rolling standard deviation
    if feature_config['total_avg']:
        feat_dict['total_avg'] = total_mean
    if feature_config['total_std']:
        window = get_window_size(feature_config['total_std'], window_size)
        moving_total_std = total_mean.rolling(window, min_periods=7*90).std()
        feat_dict['total_std'] = moving_total_std.bfill()
    
    # Time features
    for feature in feature_config['time_features']:
        time_feat_arr = np.array(getattr(series.index, feature, None))
        if time_feat_arr[0] is not None:
            feat_dict[feature] = time_feat_arr

    df_features = pd.DataFrame(feat_dict, index=series.index)

    return df_features


def remove_leap_days(df):
    mask = ((df.index.month == 2) & (df.index.day == 29))

    if np.any(mask):
        leap_day_index = df[mask].index
        df = df[~mask]

        if leap_day_index.strftime('%Y-%m-%d')[0] in df.index:
            df = df.drop(index=leap_day_index)

    return df


def resample_data(data_orig):
    """
    Resamples data to daily points. 
    
    For measurement columns and inter-sensor average the resampling is done with mean. Rest of the columns are rolling features or time features with little to no intra-day variation so we can resample them by taking the last daily value. This avoids taking a mean of means (although visual inspection tells us this makes little difference); also because of `sensor_id` column might exists.
    """
    if len(data_orig) == 0:
        return data_orig
    
    data = data_orig.copy()

    if hasattr(data, 'to_frame'):
        # Resample measurement series into daily means
        data_resampled = data.resample('1D').mean()

    else:
        # Resample inter-sensor average to daily means
        if 'total_avg' in data.columns:
            mean_resampled = data['total_avg'].resample('1D').mean()
            # Resample rest by taking the last value
            last_resampled = data.drop(columns='total_avg').resample('1D').last()
            # Combine
            data_resampled = pd.concat([mean_resampled, last_resampled], axis=1)
        else:
            data_resampled = data.resample('1D').last()

    # Apply after risky operations
    data_resampled = remove_leap_days(data_resampled)
        
    return data_resampled


def make_subsequences(series_orig):
    series = series_orig.loc[series_orig.first_valid_index():series_orig.last_valid_index()].copy()

    # Drop first and last day if not full days
    for idx in [0, -1]:
        date = series.index[idx].strftime('%Y-%m-%d')
        date_vals = series.loc[date]
        if len(date_vals) != 90:
            series = series.drop(index=date_vals.index)

    # Get values and individual days
    vals = series.values
    dates = series.index.normalize().unique()

    # Reshape data, assuming that first value begins a new day
    data_reshaped = pd.DataFrame(vals.reshape((-1,90)), index=dates, columns=[f't{i}' for i in range(90)])
     
    # Drop leap day if it once again appears in the data
    data_reshaped = remove_leap_days(data_reshaped)
    
    return data_reshaped, series.index


def preprocess_subsequences(df_sensor_orig, orig_indices, df_feats_orig):
    df_sensor, df_feats = df_sensor_orig.copy(), df_feats_orig.loc[orig_indices].copy()

    # Find and drop days with NaNs (previous NaN handling can fail)
    nan_indices = df_sensor.loc[df_sensor.isnull().any(axis=1)].index
    df_sensor = df_sensor.dropna()

    # Resample to daily data
    df_feats = resample_data(df_feats)

    # Drop the same days as from the measurements DataFrame
    df_feats = df_feats.drop(index=nan_indices)

    # Ensure equal lengths
    if df_feats.index[-1] != df_sensor.index[-1]:
        df_feats = df_feats.drop(
            index=df_feats.index[-1])

    return df_sensor, df_feats


def get_verbose():
    data_type = feature_config['data_type']
    pca_type = feature_config['pca_type']
    multi_index = feature_config['multi_index']

    value_feature_count = 1
    sensor_feature_count = 0
    general_feature_count = 0
    n_sensors = 9

    if data_type=='point':
        n_sensors -= 1

    print('Data type: ', data_type)
    print('MultiIndexing: {mtype}'.format(mtype='yes' if multi_index else 'no'))

    if pca_type is not None:
        print("{type} PCA will be applied.".format(type=pca_type))
    else:
        print('PCA will not be applied.')
    
    if data_type=='point' and pca_type is not None:
        print('Data will have {} columns + response variable.'.format(feature_config['pca_n_components']))
        return
    
    for feat in ['mean', 'std', 'max', 'dist']:
        feat_diff = feature_config[f'{feat}_diff']
        if feature_config[feat]:
            sensor_feature_count += 1

            if feat_diff:
                if isinstance(feat_diff, list):
                    sensor_feature_count += len(feat_diff)
                else:
                    sensor_feature_count += 1
    
    if pca_type is None:
        if data_type=='point':
            value_feature_count = n_sensors
        else:
            value_feature_count = 90
    else:
        value_feature_count = feature_config['pca_n_components']
    
    if not multi_index:
        value_feature_count *= n_sensors
        sensor_feature_count *= n_sensors

    for feat in ['total_avg', 'total_std']:
        if feature_config[feat]:
            general_feature_count += 1
    
    general_feature_count += len(feature_config['time_features'])

    n_cols_total = value_feature_count+sensor_feature_count+general_feature_count

    print('Data will have {} columns + response variable.'.format(n_cols_total))
    return
    
    
        
                


def preprocess(raw_data, use_scaled_features, verbose=False):
    # Sanity check for configurations
    if not check_configs(feature_config):
        return
    
    if verbose:
        get_verbose()

    data = raw_data.copy()

    max_gap = feature_config['max_gap']
    data_type = feature_config['data_type']
    multi_index = feature_config['multi_index']
    concat_axis=1

    # Scale data for deriving features in scaled space
    if use_scaled_features:
        data, _ = scale_data(data)

    # Calculate means for whole group for each timestamp
    total_mean = data.mean(axis=1)

    # Initialize cutoff for response variable
    if '3A' in [ALT_NAMES_BY_MACHINE[col.split('_', 1)[1]] for col in data.columns]: # Faulty sensor in true data
        cutoff = pd.Timestamp("2024-05-01")
    elif 'S0' in [ALT_NAMES_BY_MACHINE[col.split('_', 1)[1]] for col in data.columns]: # Faulty sensor in synthetic data
        # Sensor starts displaying signs of change after half the time has passed
        cutoff = data.index[int(len(data.index)/2)]

    sensors = []
    y_true = []
    for col in data.columns:
        series = data[col].copy()
        
        # Get sensor name
        sensor_name = series.name.split('_', 1)[1]
        alt_name = ALT_NAMES_BY_MACHINE[sensor_name]
        print('Preprocessing sensor: {} ({})...'.format(sensor_name, alt_name))

        # Drop sensor with large gap
        if alt_name == '1C':
            continue

        series = series.rename('value')

        # ======= Handling missing values =======
        series = handle_series_nans(series, data_type=data_type, multi_index=multi_index, max_gap=max_gap*90)
        if series is None:
            print('Missing value gaps could not be resolved, continuing.')
            continue

        # ======= Generating features =======
        df_features = get_feature_df(series, total_mean)

        # ======= Sensor dataset formation =======
        if data_type == 'sub':
            series, indices = make_subsequences(series)
            series, df_features = preprocess_subsequences(series, indices, df_features)
        
        else:
            series = resample_data(series)
            df_features = resample_data(df_features)
        
        if len(df_features) == 0:
            df_full = series.copy()
        else:
            df_full = pd.concat([series, df_features], axis=1)

        # ======= Set appropriate index/column labels =======
        if feature_config['multi_index']:
            # Add sensor name as column
            df_full['sensor_id'] = alt_name

            # Make response variable
            if (alt_name == '3A') or (alt_name == 'S0'): 
                y_true_sensor = (df_full.index >= cutoff).astype(int) 
            else:
                y_true_sensor = np.zeros(df_full.shape[0])

            y_true += list(y_true_sensor)

            # Set sensor as another index level
            tuples = list(zip(df_full.index, [alt_name]*len(series.index)))
            
            idx = pd.MultiIndex.from_tuples(tuples, names=["time", "sensor"])
            df_full.index = idx
            
            concat_axis = 0
        
        else:
            cols_no_rename = ['total_avg', 'total_std'] + feature_config['time_features']
            df_full = df_full.rename(
                columns={col: f'{col}_{alt_name}' for col in df_full.columns if col not in cols_no_rename}
            )
        
        sensors.append(df_full)
    
    df = pd.concat(sensors, axis=concat_axis)

    # Only one column for time features, total average, etc.
    if any(df.columns.duplicated()):
        df = df.loc[:,~df.columns.duplicated(keep='last')].copy()

    if not feature_config['multi_index']:
        valid = df.dropna(how='any')

        #base = df.index.get_loc(valid.index[0])
        #mask = pd.Index(base).union(pd.Index(base - 1)).union(pd.Index(base + 1))
        #print(df.iloc[mask])

        first_valid = valid.index[0]
        last_valid = valid.index[-1]

        df = df.loc[first_valid:last_valid].copy()
        
        y_true = (df.index >= cutoff).astype(int)

        print('Only valid indices between {} and {} selected.'.format(df.index[0], df.index[-1]))

        # TODO: Järjestetäänkö sarakkeet?
    
    # Add response variable
    df['y'] = y_true

    return df


if __name__=="__main__":
    data = preprocess(load_data('data_simul20.csv'), True)
    #print(data.head())
    #print(data.tail())

    #data = load_data('data_total.csv')
    #df = preprocess(data, verbose=True)
    #print('Final shape: ', df.shape)
    #print("# of nans: ", sum(df.drop(columns='y').isna().sum()))
    #print('Columns: ', df.columns)
    #print('Imports successful')
    

    

    



