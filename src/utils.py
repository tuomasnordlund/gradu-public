from config import configs

import pandas as pd
import numpy as np

import json
import hashlib
from datetime import datetime
from pathlib import Path
from joblib import dump, load

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import BaseCrossValidator

import os

os.environ['OMP_NUM_THREADS'] = '1'


PROJECT_ROOT = Path(__file__).resolve().parents[1]

config_str = json.dumps(configs['feature_config'], sort_keys=True)
config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]

#
# =================== CLASSES ===================
#
class PCAAnomalyDetector:
    """
    PCA-based anomaly detector.

    A sample is anomalous if its PCA reconstruction error exceeds a threshold.

    Parameters
    ----------
    n_components : int, float, or None
        Number of PCA components. Can also be variance ratio like 0.95.
    threshold : float or None
        Manual anomaly threshold. If None, computed automatically.
    precentile : int or None
        Percentile of errors considered as anomalies. Alternative to manual threshold.
    n_std : float
        Number of standard deviations above mean reconstruction error.
    random_state : int or None
        Random seed.
    """

    def __init__(
        self,
        n_components=0.95,
        threshold=None,
        percentile=None,
        n_std=2.0,
        random_state=None
    ):
        self.n_components = n_components
        self.threshold = threshold
        self.percentile = percentile
        self.n_std = n_std
        self.random_state = random_state

        self.pca = None
        self.threshold_ = None
        self.train_errors_ = None

    def fit(self, X, y=None):
        """
        Fit PCA model and compute anomaly threshold.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : added for compatibility 
        """
        X = np.asarray(X)

        self.pca = PCA(
            n_components=self.n_components,
            random_state=self.random_state
        )
        self.pca.fit(X)

        errors = self.score_samples(X)
        self.train_errors_ = errors

        if self.threshold is not None:
            self.threshold_ = self.threshold
        else:
            if self.percentile is not None:
                self.threshold_ = np.percentile(errors, self.percentile)
            else:
                self.threshold_ = np.percentile(errors, 99)

        return self

    def reconstruct(self, X):
        """
        Reconstruct samples from PCA latent space.
        """
        X = np.asarray(X)

        Z = self.pca.transform(X)
        X_hat = self.pca.inverse_transform(Z)

        return X_hat

    def score_samples(self, X):
        """
        Compute reconstruction error for each sample.

        Returns
        -------
        errors : np.ndarray of shape (n_samples,)
        """
        X = np.asarray(X)

        X_hat = self.reconstruct(X)

        errors = np.mean((X - X_hat) ** 2, axis=1)
        return errors

    def predict(self, X, y=None):
        """
        Predict anomalies.

        Returns
        -------
        labels : np.ndarray
            1 = anomaly, 0 = normal
        """
        scores = self.score_samples(X)
        return (scores > self.threshold_).astype(int)

    def fit_predict(self, X, y=None):
        """
        Fit and predict on same dataset.
        """
        self.fit(X)
        return self.predict(X)

    def decision_function(self, X):
        """
        Signed anomaly score.

        Positive => anomaly
        Negative => normal
        """
        scores = self.score_samples(X)
        return scores - self.threshold_


class KMeansAD:
    """
    KMeans-based anomaly detector.

    A sample is anomalous if its distance to the nearest cluster center
    exceeds a threshold.

    Parameters
    ----------
    n_clusters : int
        Number of KMeans clusters.
    threshold : float or None
        Manual anomaly threshold. If None, threshold is computed automatically.
    precentile : int or None
        Percentile of errors considered as anomalies. Alternative to manual threshold.
    n_std : float
        Number of standard deviations above mean distance for auto threshold.
    random_state : int or None
        Random seed for reproducibility.
    """
    def __init__(self,
        n_clusters=8,
        threshold=None,
        percentile=None,
        #n_std=2.0,
        random_state=None
    ):
        self.n_clusters = n_clusters
        self.threshold = threshold
        self.percentile = percentile
        #self.n_std = n_std
        self.random_state = random_state

        self.kmeans = None
        self.cluster_centers_ = None
        self.threshold_ = None
        self.train_distances_ = None
    

    def fit(self, X, y=None):
        X = np.asarray(X)

        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state
        )
        self.kmeans.fit(X)

        self.cluster_centers_ = self.kmeans.cluster_centers_

        distances = self.score_samples(X)
        self.train_distances_ = distances

        if self.threshold is not None:
            self.threshold_ = self.threshold
        else:
            if self.percentile is not None:
                self.threshold_ = np.percentile(self.train_distances_, self.percentile)
            else:
                self.threshold_ = np.percentile(self.train_distances_, 99)


    def score_samples(self, X):
        """
        Return anomaly scores = distance to nearest centroid.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        distances : np.ndarray of shape (n_samples,)
        """
        X = np.asarray(X)

        # Shape: (n_samples, n_clusters)
        distances = np.linalg.norm(
            X[:, np.newaxis, :] - self.cluster_centers_[np.newaxis, :, :],
            axis=2
        )

        return distances.min(axis=1)
    
    def predict(self, X):
        """
        Predict anomalies.

        Returns
        -------
        labels : np.ndarray
            1 = anomaly, 0 = normal
        """
        scores = self.score_samples(X)
        return (scores > self.threshold_).astype(int)
    
    def fit_predict(self, X, y=None):
        """
        Fit and predict on same dataset.
        """
        self.fit(X)
        return self.predict(X)

    def decision_function(self, X):
        """
        Signed anomaly score.

        Positive => anomaly
        Negative => normal
        """
        scores = self.score_samples(X)
        return scores - self.threshold_


import numpy as np
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.mixture import GaussianMixture


class GMMAnomalyDetector(BaseEstimator, OutlierMixin):
    """
    Gaussian Mixture Model anomaly detector.

    A sample is anomalous if its negative log-likelihood
    exceeds a threshold.

    Parameters
    ----------
    n_components : int
        Number of Gaussian mixture components.
    covariance_type : str
        One of {'full', 'tied', 'diag', 'spherical'}.
    threshold : float or None
        Manual anomaly threshold.
    precentile : int or None
        Percentile of errors considered as anomalies. Alternative to manual threshold.
    n_std : float
        Number of std deviations above mean score for auto threshold.
    random_state : int or None
        Random seed.
    """

    def __init__(
        self,
        n_components=3,
        covariance_type="full",
        threshold=None,
        percentile=None,
        n_std=2.0,
        random_state=None
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.threshold = threshold
        self.percentile = percentile
        self.n_std = n_std
        self.random_state = random_state

    def fit(self, X, y=None):
        """
        Fit GMM and compute anomaly threshold.
        """
        X = np.asarray(X)

        self.gmm_ = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=self.random_state
        )

        self.gmm_.fit(X)

        scores = self.score_samples(X)
        self.train_scores_ = scores

        if self.threshold is not None:
            self.threshold_ = self.threshold
        else:
            if self.percentile is not None:
                self.threshold_ = np.percentile(scores, self.percentile)
            else:
                self.threshold_ = np.percentile(scores, 99)

        return self

    def score_samples(self, X):
        """
        Return anomaly scores.

        Higher = more anomalous.

        Uses negative log-likelihood.
        """
        X = np.asarray(X)

        # sklearn GMM returns log-likelihood
        log_likelihood = self.gmm_.score_samples(X)

        return -log_likelihood

    def decision_function(self, X):
        """
        Signed anomaly score.

        Positive => anomaly
        Negative => normal
        """
        return self.score_samples(X) - self.threshold_

    def predict(self, X):
        """
        Predict anomalies.

        Returns
        -------
        labels : np.ndarray
            1 = anomaly, 0 = normal
        """
        scores = self.score_samples(X)
        return np.where(scores > self.threshold_, 1, 0)

    def fit_predict(self, X, y=None):
        """
        Fit and predict on same data.
        """
        self.fit(X, y)
        return self.predict(X)


class SensorMinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, sensor_col):
        self.sensor_col = sensor_col
        
    def fit(self, X, y=None):
        self.scalers_ = {}
        for sensor in X[self.sensor_col].unique():
            subset = X[X[self.sensor_col] == sensor].drop(columns=self.sensor_col)
            self.scalers_[sensor] = {
                "min": subset.min(),
                "max": subset.max()
            }
        return self
    
    def transform(self, X):
        X = X.copy()
        for sensor, params in self.scalers_.items():
            cols = X.drop(columns=self.sensor_col).columns
            X[cols] = X[cols].astype(float)

            mask = X[self.sensor_col] == sensor
            X.loc[mask] = (
                (X.loc[mask] - params["min"]) /
                (params["max"] - params["min"])
            )
        #return X.drop(columns=self.sensor_col).values
        return X

    def set_output(self, *, transform = None):
        return super().set_output(transform=transform)


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=self.columns)
    
    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return None
        return [col for col in input_features if col not in self.columns]


class GroupedTimeSeriesSplit(BaseCrossValidator):

    def __init__(self, n_splits, sensor_id=None):
        self.n_splits = n_splits
        self.sensor_id = sensor_id

    def split(self, X, y, groups=None):

        if self.sensor_id is not None:
            #X = X[X['sensor_id'] == self.sensor_id].copy()

            # Column 'sensor_id' should not exist anymore, so use 
            # MultiIndex to find the values for the faulty sensor
            X_sensor = X.xs(self.sensor_id, level='sensor').copy()
            X = X.droplevel('sensor')
            y = y.droplevel('sensor')
        
        else:
            # We are not using MultiIndex
            X_sensor = X
            
        dates = X.index.unique().sort_values()

        # We split based on the positives so that each fold both
        # contains positives and have the training and validation sets 
        # in chronological order
        positives = y[y == 1]
        pos_dates = positives.index.sort_values()

        fold_sizes = len(pos_dates) // (self.n_splits + 1)

        for i in range(self.n_splits):
            train_start = dates[i*fold_sizes]
            train_end = pos_dates[(i + 1) * fold_sizes - 1]
            
            val_start = pos_dates[(i + 1) * fold_sizes]
            if i < self.n_splits - 1:
                val_end = pos_dates[(i + 2) * fold_sizes - 1]
            else: 
                val_end = dates[-1]

            train_idx = X_sensor[
                (X_sensor.index >= train_start) & 
                (X_sensor.index <= train_end)].index

            val_idx = X_sensor[
                (X_sensor.index >= val_start) &
                (X_sensor.index <= val_end)
            ].index

            #print('Validation set: {} - {}'.format(val_idx[0], val_idx[-1]))

            # CV splitter needs to yield integer indices
            yield X.index.get_indexer_for(train_idx), X.index.get_indexer_for(val_idx)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
#
# =================== UTILITY FUNCTIONS ===================
#

def make_results_dir(test_type, config_hash, machine=None):
    """
    `test_type`    : 'unsupervised' or 'supervised'
    `machine_name` : name of machine if trained on single sensor
    """
    # Make result path and directory
    if not np.isin(test_type, ['unsupervised', 'supervised']):
        print(f"\"{test_type}\" not a valid test type.")
        return
    
    results_dir = PROJECT_ROOT / "data" / "results" / test_type / f"run_{config_hash}"
    if machine:
        results_dir = results_dir / machine
    results_dir.mkdir(parents=True, exist_ok=True)

    return results_dir


def save_dataset(input_data, input_name, test_type=None, group_name=None, 
                 target_data=None, target_name=None):
    # Define dataset path
    dataset_dir = PROJECT_ROOT / "data" / "processed"
    
    if test_type is not None:
        dataset_dir = dataset_dir / test_type

    # Save dataset of a single sensor in the group subfolder
    if group_name is not None:
        dataset_dir = dataset_dir / group_name
        
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    print(f'Saving {input_name} to {dataset_dir}...')

    input_data.to_csv(dataset_dir /input_name)

    if target_data is not None:
        target_data.to_csv(dataset_dir / target_name)


def load_data(dataset_name, test_type=None, group=None):
    dataset_dir = PROJECT_ROOT / "data" / "processed"

    if test_type is not None:
        dataset_dir = dataset_dir / test_type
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


def save_model(model, filename, results_dir):
    """ Saves a trained model (or pipeline) as a joblib file. """
    # Make sure filename contains the proper suffix
    if 'joblib' not in filename.split('.')[-1]:
        filename = filename + '.joblib'
    
    models_dir = results_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / filename
    with open(model_path, "wb") as f:
        dump(model, f, protocol=5)
    print(f'- Model {filename} saved.')


def load_model(model_name, test_type, config_hash):
    """
    Loads the requested model from folder defined by test type 
    and configuration hash.
    """
    model_path = PROJECT_ROOT / "data" / "results" / test_type / f'run_{config_hash}' / 'models' / f'{model_name}.joblib'
    with open(model_path, "wb") as f:
        model = load(f)
    return model


def save_config(results_dir):
    # Save full config
    with open(results_dir / "config.json", "w") as f:
        json.dump(configs, f, indent=4)


def log_metadata(data_hash, results_dir):
    # Save metadata (mainly the dataset hash used in the run)
    log = { 'dataset_hash': data_hash } # Can be extended with more metadata
    with open(results_dir / "metadata.json", "w") as f:
        json.dump(log, f, indent=4)


def load_results(res_name, test_type, config_hash, machine_name=None):
    """
    `test_type`    : 'unsupervised' or 'supervised'
    `machine_name` : name of machine if trained on single sensor
    """

    if not np.isin(test_type, ['unsupervised', 'supervised']):
        print(f"\"{test_type}\" not a valid test type.")
        return
    
    # Make result path and directory
    results_dir = PROJECT_ROOT / "data" / "results" / test_type / f'run_{config_hash}'
    if machine_name:
        results_dir = results_dir / machine_name

    # Make path for result file
    res_path = results_dir / res_name
    #print("Reading CSV from:", res_path)

    # Check if MultiIndex has been used in this run
    with open(results_dir / 'config.json') as f:
        config = json.load(f)

    if config['feature_config']['multi_index']:
        res = pd.read_csv(res_path, index_col=['time', 'sensor'])
        res.index = res.index.set_levels([pd.to_datetime(res.index.levels[0]), 
                                            res.index.levels[1]])
    
    else:
        res = pd.read_csv(res_path, index_col='time', parse_dates=True)
        res.index = pd.to_datetime(res.index)

    return res


def load_cv_results(res_name, config_hash):
    cv_results_dir = PROJECT_ROOT / "data" / "results" / "supervised" / f'run_{config_hash}'
    res_path = cv_results_dir / res_name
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