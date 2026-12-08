from config import configs
from globals import MACHINES, TEST_MACHINES, MODELS
from utils import load_data, save_results, save_dataset, make_results_dir, save_config, log_metadata, save_model
from utils import SensorMinMaxScaler, DropColumns, GroupedTimeSeriesSplit
from feature_extraction import preprocess

from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import numpy as np
import pandas as pd

import json
import hashlib

import os
os.environ['OMP_NUM_THREADS'] = '1'

general_config = configs['general_config']
data_load_config = configs['data_load_config']
models_config = configs['models_config']
feature_config = configs['feature_config']

# Scaled features can only be used with unsupervised methods
if general_config['test_type'] == 'supervised':
    general_config['use_scaled_features'] = False

# Add information about scaling to feature config
if general_config['use_scaled_features'] and general_config['test_type'] == 'unsupervised':
    feature_config['use_scaled_features'] = True

feature_config_str = json.dumps(feature_config, sort_keys=True)
feature_config_hash = hashlib.md5(feature_config_str.encode()).hexdigest()[:8]


def get_data_split(data, test_type, multi_index, train_size, faulty_sensor=None):
    if test_type=='unsupervised':
        X_train = data.drop(columns='y')
        y_test = data['y']
        X_test, y_train = None, None
         
    elif test_type=='supervised':
        if multi_index:
            #mask = (data.index.get_level_values(1) != TEST_MACHINES[0]) & (data.index.get_level_values(1) != TEST_MACHINES[1])

            # Data is split based on the timestamps in faulty sensor
            dates = data.xs(faulty_sensor, level='sensor').index.unique().sort_values()
            train_test_cutoff = dates[int(len(dates)*train_size)]
            print('Train-test cutoff at time ', train_test_cutoff)

            # Sensor 2C is considered ambiguous, so we drop it from training data
            data_train = data.iloc[data.index.get_level_values(1) != '2C']
            mask = (data_train.index.get_level_values(0) < train_test_cutoff)

            X_train = data_train.iloc[mask].drop(columns='y')
            y_train = data_train['y'].iloc[mask]

            mask = (data.index.get_level_values(0) < train_test_cutoff)
            X_test = data.iloc[~mask].drop(columns='y')
            y_test = data['y'].iloc[~mask]
        
        else:
            train_test_cutoff = data.index[int(len(data.index)*train_size)] # Same as train_test_split(test_size=0.1)
            print('Train-test cutoff at time ', train_test_cutoff)

            X = data.drop(columns='y')
            y = data['y']

            X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, shuffle=False)

    return X_train, X_test, y_train, y_test



def train_model(model, model_name, data_type, multi_index, X_train, X_test=None, 
                y_train=None, faulty_sensor=None, machine=None):
    
    # Initialize PCA
    if feature_config['pca_type'] == 'linear':
        pca = PCA(n_components=feature_config['pca_n_components'])
    elif feature_config['pca_type'] == 'kernel':
        pca = KernelPCA(n_components=feature_config['pca_n_components'])
    else:
        pca = None
    
    # Initialize scaler 
    # (for each sensor separately use SensorMinMaxScaler 
    # in MultiIndex loop with DropColumns; does not work though)
    if 'SVM' in model_name:
        scaler = StandardScaler()
    else: 
        scaler = MinMaxScaler()

    if multi_index:

        # Define column dropper
        #column_dropper = DropColumns(columns=['sensor_id'])
        column_dropper = ColumnTransformer(
            [("drop", "drop", ["sensor_id"])],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )

        if data_type=='sub':
            measurement_columns = [f't{i}' for i in range(90)]
            engineered_columns = (
                X_train.columns
                    .difference(measurement_columns)
                    .difference(['sensor_id'])
            )

            # PCA is applied to subsequences only
            col_transformer = ColumnTransformer([
                ('measurements', pca, measurement_columns),
                ('engineered', 'passthrough', engineered_columns)
            ])

            preprocessor = Pipeline([
                ('drop_sensor', column_dropper),
                ('scaler', scaler),
                ('col_transform', col_transformer)
            ])
                        
        else:
            # For point data, `sensor_id` is dropped after it has been
            # used in scaling
            preprocessor = Pipeline([
                ('drop_sensor', column_dropper),
                ('scaler', scaler),
                ('pca', pca)
            ])

    else:
        #print('No MultiIndex, use standard preprocessing pipeline.')
        preprocessor = Pipeline([
            ('scaler', scaler),
            ('pca', pca)
        ])

    # Remove the PCA preprocessing step if PCA is used in anomaly detection
    if model_name == 'PCA':
        preprocessor.steps = [step for step in preprocessor.steps if (step[0] != 'pca' and step[0] != 'col_transform')]

    # Define the pipeline with preprocessing and model
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    pipe.set_output(transform='pandas')
    
    # Unsupervised
    if X_test is None:
        y_pred = pipe.fit_predict(X_train)

        if hasattr(model, 'decision_function'):
            scores = pipe.decision_function(X_train)
        elif hasattr(model, 'negative_outlier_factor_'):
            scores = pipe.named_steps['model'].negative_outlier_factor_
        else:
            scores = np.zeros(X_train.shape[0])

        y_pred = pd.DataFrame({'preds': y_pred, 'scores': scores}, index=X_train.index)

        cv_results=None
    
    # Supervised
    else:
        if models_config['tune_hyperparams'][data_type]:
            params = models_config['params']
            n_splits = models_config['tune_hyperparams'][data_type]
            scoring = models_config['tune_hyperparams']['scoring']

            # Use custom splitter to ensure that each fold has instances of both classes
            cv = GroupedTimeSeriesSplit(n_splits=3)
            
            cv = GroupedTimeSeriesSplit(n_splits=n_splits, sensor_id=faulty_sensor)
            
            grid = GridSearchCV(pipe, params[model_name], cv=cv, 
                                scoring=scoring, return_train_score=True,
                                verbose=2, error_score="raise")
            grid.fit(X_train, y_train)

            pipe = grid.best_estimator_
            cv_results = grid.cv_results_
        
        else:
            pipe.fit(X_train, y_train)
            cv_results = None

        y_pred = pipe.predict(X_test)

        if hasattr(pipe, 'predict_proba'):
            scores = pipe.predict_proba(X_test)
            scores = pd.DataFrame(scores, columns=pipe.classes_)[1].values
        else:
            scores = np.zeros(X_test.shape[0])

        y_pred = pd.DataFrame({'preds': y_pred, 'scores': scores}, index=X_test.index)

    return y_pred, cv_results, pipe


def main():
    test_type = general_config['test_type']
    dataset_name = general_config['dataset_name']
    train_size = general_config['train_size']
    use_scaled_features = general_config['use_scaled_features']
    faulty_sensor = None

    # If no name is given, run all datasets
    if dataset_name is None:
        dataset_names = [
            'data_true.csv', 'data_simul20.csv', 'data_simul40.csv', 'data_simul60.csv'
        ]
    # If no exact name is given, run all simulated datasets
    elif dataset_name=='data_simul.csv':
        dataset_names = ['data_simul20.csv', 'data_simul40.csv', 'data_simul60.csv']
    else:
        dataset_names = [dataset_name]
    

    for dataset_name in dataset_names:

        # Load data
        raw_data = load_data(dataset_name)

        # Get and set some configurations
        data_type = feature_config['data_type']
        multi_index = feature_config['multi_index']
        models = models_config['models'][test_type]

        print(f'Running modeling program for {data_type} data.')
        print('Feature config hash: ', feature_config_hash)
        if multi_index:
            print('Data is MultiIndex')

            faulty_sensor = general_config['faulty']
            if faulty_sensor is None:
                faulty_sensor = '3A' if 'true' in dataset_name else 'S0'
                
            print(f'Faulty sensor: {faulty_sensor}')

        # Load data with this config or make new dataset and save
        dataset_name = dataset_name.split('.')[0]
        filename = f"{dataset_name}_{feature_config_hash}.csv"
        try:
            data = load_data(filename, test_type=test_type)
            print('Data loaded.')
        except:
            print('No data found with these configurations, preprocessing...')

            data = preprocess(raw_data, use_scaled_features)
            if data is not None:
                save_dataset(data, filename, test_type=test_type)
            else:
                print('Configurations are incompatible, terminating.')
        
        # Get or create result directory
        results_dir = make_results_dir(test_type, feature_config_hash)

        # Save relevant data
        save_config(results_dir)
        log_metadata(feature_config_hash, results_dir)
        
        # Make appropriate split
        X_train, X_test, y_train, y_test = get_data_split(data, test_type, multi_index, 
                                                        train_size, faulty_sensor)
        y_name = 'y_simul.csv' if 'simul' in dataset_name else 'y_true.csv'
        save_results(y_test, y_name, results_dir)

        print(f'Running {test_type} models...')

        # Iterate through models
        for model_name in models:
            model = MODELS[model_name]

            print('Training: ', model_name)
            y_pred, cv_results, trained_model = train_model(model, model_name, data_type, multi_index, 
                                            X_train, X_test, y_train, faulty_sensor)

            suffix = dataset_name.split('_')[1]
            
            save_results(y_pred, f'{model_name}_{suffix}.csv', results_dir)
            if cv_results is not None:
                save_results(pd.DataFrame(cv_results), f'{model_name}_{suffix}_cv_res.csv', results_dir)
            
            save_model(trained_model, f'{model_name}_{suffix}.joblib', results_dir)




            if general_config['run_individual_sensors'] and test_type=='unsupervised':
                for machine in MACHINES:
                    print('-- Machine: ', machine)
                    
                    X_sensor = X_train.copy()

                    if multi_index:
                        # Get machine with Index
                        if machine in X_sensor.index.get_level_values('sensor'):
                            mask = X_sensor.index.get_level_values('sensor') == machine
                            X_sensor = X_sensor.iloc[mask]
                        else:
                            continue
                        
                    else:
                        if any([machine in col for col in X_sensor.columns]):
                            # Drop features based on other sensors
                            machines_excl = [m for m in MACHINES if m != machine]
                            for m in machines_excl:
                                cols = [col for col in X_train.columns if m in col]
                                X_sensor = X_sensor.drop(columns=cols)
                        else:
                            continue

                    train_model(model, model_name, X_sensor, machine=machine)
    
    return


if __name__ == "__main__":
    #print('Code working')
    main()
    
    
