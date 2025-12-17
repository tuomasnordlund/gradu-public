from config import configs
from globals import MACHINES, TEST_MACHINES, MODELS
from utils import load_data, save_results, save_dataset, make_results_dir, save_config, log_metadata
from feature_extraction import preprocess

from sklearn.model_selection import GridSearchCV

import numpy as np
import pandas as pd

import json
import hashlib

data_load_config = configs['data_load_config']
models_config = configs['models_config']
feature_config = configs['feature_config']

feature_config_str = json.dumps(feature_config, sort_keys=True)
feature_config_hash = hashlib.md5(feature_config_str.encode()).hexdigest()[:8]


def get_data_split(data, test_type, multi_index):
    if test_type=='unsupervised':
        X_train = data.drop(columns='y')
        X_test, y_train = None, None

    elif test_type=='normal':
        # TODO: täydennä
        # X_train, X_test = preprocess(data, data_type=data_type)
        # return X_train, X_test
        print('Not implemented yet.')
        return
         
    elif test_type=='semisupervised':
        if multi_index:
            mask = (data.index.get_level_values(1) != TEST_MACHINES[0]) & (data.index.get_level_values(1) != TEST_MACHINES[1])

            X_train = data.iloc[mask].drop(columns='y')
            X_test = data.iloc[~mask].drop(columns='y')
            y_train = data['y'].iloc[mask]
        
        else:
            print('Semisupervised learning not possible without MultiIndex.')
            return None

    return X_train, X_test, y_train



def train_model(model, model_name, data_type, test_type, X_train, X_test=None, 
                y_train=None, machine=None):
    
    # Unsupervised
    if X_test is None:
        y_pred = model.fit_predict(X_train)
        y_pred = pd.DataFrame({'preds': y_pred}, index=X_train.index)
        cv_results=None
    
    # Normal only
    elif y_train is None:
        # TODO: LOF pitää ajaa `novelty=True`
        model.fit(X_train)
        y_pred = model.predict(X_test)
        y_pred = pd.DataFrame({'preds': y_pred}, index=X_test.index)
        cv_results=None
    
    # Semisupervised
    else:
        if models_config['tune_hyperparams'][data_type]:
            params = models_config['params']
            cv = models_config['tune_hyperparams'][data_type]
            scoring = models_config['tune_hyperparams']['scoring']
            
            grid = GridSearchCV(model, params[model_name], cv=cv, 
                                scoring=scoring, return_train_score=True)
            grid.fit(X_train, y_train)

            clf = grid.best_estimator_
            cv_results = grid.cv_results_
            y_pred = clf.predict(X_test)
            
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_results=None

        y_pred = pd.DataFrame({'preds': y_pred}, index=X_test.index)

    filename = f'{model_name}.csv'
    
    return y_pred, pd.DataFrame(cv_results)


def main(raw_data_name, test_type, run_individual_sensors):

    # Load raw data
    raw_data = load_data(raw_data_name)

    # Get some configurations
    data_type = feature_config['data_type']
    multi_index = feature_config['multi_index']
    models = models_config['models'][test_type][data_type]

    print(f'Running modeling program for {data_type} data.')
    print(f'Running {test_type} models...')

    # Load data with this config or make new dataset and save
    filename = f"data_preprocessed_{feature_config_hash}.csv"
    try:
        data = load_data(filename)  
    except:
        data = preprocess(raw_data)
        if data is not None:
            save_dataset(data, filename)
        else:
            print('Configurations are incompatible, terminating.')
    
    # Get or create result directory
    results_dir = make_results_dir(data_type, test_type)

    # Save relevant data
    save_config(results_dir)
    log_metadata(feature_config_hash, results_dir)
    
    # Make appropriate split
    X_train, X_test, y_train = get_data_split(data, test_type, multi_index)

    # Iterate through models
    for model_name in models:
        model = MODELS[model_name]

        print('Training: ', model_name)
        y_pred, cv_results = train_model(model, model_name, data_type, test_type, X_train, X_test, y_train)
        
        save_results(y_pred, f'{model_name}.csv', results_dir)
        if cv_results is not None:
            save_results(cv_results, f'{model_name}_cv_res.csv', results_dir)
        
        if run_individual_sensors and test_type=='unsupervised':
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
    #main(unsup=False, normal_only=False, semisup=True, 
    #     data_type='combined')
    #main(unsup=False, normal_only=False, semisup=True, 
    #     data_type='point')

    main('data_total.csv', 'semisupervised', run_individual_sensors=False)
    
