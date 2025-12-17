from config import configs

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from pathlib import Path

import json
import hashlib
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

config_str = json.dumps(configs, sort_keys=True)
config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]

def make_results_dir(data_type, test_type, machine=None):
    """
    `data_type`    : 'point' or 'sub'
    `test_type`    : 'unsupervised', 'semisupervised' or 'normal'
    `machine_name` : name of machine if trained on single sensor
    """
    # Make result path and directory
    if not np.isin(data_type, ['point', 'sub']):
        print(f"\"{data_type}\" not a valid data type.")
        return
    
    if not np.isin(test_type, ['unsupervised', 'semisupervised', 'normal']):
        print(f"\"{test_type}\" not a valid test type.")
        return
    
    results_dir = PROJECT_ROOT / "data" / "results" / data_type / test_type / f"run_{config_hash}"
    if machine:
        results_dir = results_dir / machine
    results_dir.mkdir(parents=True, exist_ok=True)

    return results_dir


def save_dataset(input_data, input_name, group_name=None, 
                 target_data=None, target_name=None):
    # Define dataset path
    dataset_dir = PROJECT_ROOT / "data" / "processed"
    
    # Save dataset of a single sensor in the group subfolder
    if group_name is not None:
        dataset_dir = dataset_dir / group_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    print(f'Saving {input_name} to {dataset_dir}...')

    input_data.to_csv(dataset_dir /input_name)

    if target_data is not None:
        target_data.to_csv(dataset_dir / target_name)


def load_data(dataset_name, group=None):
    dataset_dir = PROJECT_ROOT / "data" / "processed"

    if group is not None:
        dataset_dir = dataset_dir / group

    dataset_path = dataset_dir / dataset_name
    res = pd.read_csv(dataset_path, parse_dates=['time'])
    #res['time'] = pd.to_datetime(res['time'])

    if np.isin('sensor', res.columns):
        res = res.set_index(['time', 'sensor'])
    else:
        res = res.set_index('time')
    # MultiIndex must be recreated to parse date
    """
    if isinstance(index_cols, list):
        res = pd.read_csv(dataset_path, index_col=index_cols)
        res.index = res.index.set_levels([pd.to_datetime(res.index.levels[0]), 
                                            res.index.levels[1]])
    else:
        res = pd.read_csv(dataset_path, index_col=index_cols, parse_dates=True)
        res.index = pd.to_datetime(res.index)
    """
    return res
    

def save_results(res, filename, results_dir):
    # Make path for result file
    res_path = results_dir / filename
    res.to_csv(res_path)


def save_config(results_dir):
    # Save full config
    with open(results_dir / "config.json", "w") as f:
        json.dump(configs, f, indent=4)


def log_metadata(data_hash, results_dir):
    # Save metadata (mainly the dataset hash used in the run)
    log = { 'dataset_hash': data_hash } # Can be extended with more metadata
    with open(results_dir / "metadata.json", "w") as f:
        json.dump(log, f, indent=4)


def load_results(model_name, data_type, test_type, machine_name=None):
    """
    `data_type`    : 'point' or 'subsequence'
    `test_type`    : 'unsupervised', 'semisupervised' or 'normal'
    `machine_name` : name of machine if trained on single sensor
    """
    if not np.isin(data_type, ['point', 'subsequence', 'combined']):
        print(f"\"{data_type}\" not a valid data type.")
        return
    
    if not np.isin(test_type, ['unsupervised', 'semisupervised', 'normal']):
        print(f"\"{test_type}\" not a valid test type.")
        return
    
    # Make result path and directory
    results_dir = PROJECT_ROOT / "data" / "results" / data_type / test_type
    if machine_name:
        results_dir = results_dir / machine_name

    # Make path for result file
    res_path = results_dir / f"{model_name}.csv"
    #print("Reading CSV from:", res_path)

    if test_type == 'semisupervised':
        res = pd.read_csv(res_path, index_col=['time', 'sensor'])
        res.index = res.index.set_levels([pd.to_datetime(res.index.levels[0]), 
                                            res.index.levels[1]])
    
    else:
        res = pd.read_csv(res_path, index_col='time', parse_dates=True)
        res.index = pd.to_datetime(res.index)

    return res


def load_cv_results(data_type, model_name):
    cv_results_dir = PROJECT_ROOT / "data" / "results" / data_type / "semisupervised"
    res_path = cv_results_dir / f"{model_name}_cv_res.csv"
    return pd.read_csv(res_path, index_col=0)




def scale_data(data, scaler=None):
    # If scaler is not provided, create a new one;
    # data will first be fit and then transformed
    if scaler is None:
        scaler = MinMaxScaler()
        transform_func = getattr(scaler, 'fit_transform')
    
    # If scaler is provided, will assume that 
    # fit has already been called
    else:
        transform_func = getattr(scaler, 'transform')

    # If data is a Series, it can be transformed into a df
    if hasattr(data, "to_frame"):
        data = data.to_frame()
    
        scaled_vals = pd.Series(    # Data was Series so we return Series
            transform_func(         # Call transformation function
                data).flatten(),    # scaled data has to be flattened
            index = data.index,     # Preserve index
            name=data.columns[0])
    
    else:
        scaled_vals = pd.DataFrame(     # Data was a df so return df
            transform_func(data),       # Call transformation function
            index=data.index,           # Preserve index and columns
            columns=data.columns
        )
    
    return scaled_vals, scaler



if __name__ == "__main__":
    load_results('IsoForest', data_type='point', test_type='unsupervised')