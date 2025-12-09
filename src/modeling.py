from config import configs
from globals import MACHINES, TEST_MACHINES
from utils import load_data, save_results
from src.feature_extraction import preprocess

from sklearn.model_selection import GridSearchCV

import numpy as np
import pandas as pd

import json
from datetime import datetime
from pathlib import Path

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = Path("data/results") / f"run_{run_id}"
run_dir.mkdir(parents=True, exist_ok=True)

# Save full config
with open(run_dir / "config.json", "w") as f:
    json.dump(configs, f, indent=4)

data_load_config, models_config = configs['data_load_config'], configs['models_config']


def get_data(data_type, test_type):
    label_suffix = data_load_config[test_type][data_type]['label_suffix']
    index_cols = data_load_config[test_type][data_type]['index_cols']
    drop_y = data_load_config[test_type][data_type]['drop_y']
    
    data = load_data(f'data_{data_type}_features{label_suffix}.csv', index_cols=index_cols)

    if drop_y:
        data = data.drop(columns='y')

    if test_type=='unsupervised':
        X = data
        return X

    elif test_type=='normal':
        # TODO: täydennä
        # X_train, X_test = preprocess(data, data_type=data_type)
        # return X_train, X_test
        print('Not implemented yet.')
        return
         
    elif test_type=='semisupervised':
        mask = (data.index.get_level_values(1) != TEST_MACHINES[0]) & (data.index.get_level_values(1) != TEST_MACHINES[1])

        X_train = data.iloc[mask].drop(columns='y')
        X_test = data.iloc[~mask].drop(columns='y')
        y_train = data['y'].iloc[mask]

        return X_train, X_test, y_train



def train_model(model, model_name, data_type, test_type, X_train, X_test=None, 
                y_train=None, machine=None):
    
    # Unsupervised
    if X_test is None:
        y_pred = model.fit_predict(X_train)
        y_pred = pd.DataFrame({'preds': y_pred}, index=X_train.index)
    
    # Normal only
    elif y_train is None:
        model.fit(X_train)
        y_pred = model.predict(X_test)
        y_pred = pd.DataFrame({'preds': y_pred}, index=X_test.index)
    
    # Semisupervised
    else:
        if models_config['tune_hyperparams'][data_type]:
            params = models_config['params']
            scoring = models_config['scoring']
            grid = GridSearchCV(model, params[model_name], scoring=scoring,
                                return_train_score=True)
            grid.fit(X_train, y_train)

            clf = grid.best_estimator_
            cv_results = grid.cv_results_
            y_pred = clf.predict(X_test)

            save_results(pd.DataFrame(cv_results), 
                         f'{model_name}_cv_res.csv', 
                         data_type, test_type, machine)
            
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        y_pred = pd.DataFrame({'preds': y_pred}, index=X_test.index)

    filename = f'{model_name}.csv'
    
    save_results(y_pred, filename, 
                data_type=data_type, test_type=test_type, 
                machine_name=machine)
    


def main(unsup, normal_only, semisup, data_type):
    print(f'Running modeling program for {data_type} data.')

    # ============ UNSUPERVISED MODELING FOR THE WHOLE DATA ============
    # Data has already been preprocessed
    if unsup:
        print('Running unsupervised models...')
        test_type='unsupervised'

        #X = load_data('data_point_features.csv')
        X = get_data(data_type, test_type)
        models = models_config['models'][test_type][data_type]

        for model_name, model in models.items():
            print('Training: ', model_name)
            train_model(model, model_name, X)
            
            for machine in MACHINES:
                print('-- Machine: ', machine)
                
                cols = [col for col in X.columns if machine in col]
                cols += ['total_avg']
                
                X_sensor = X[cols]

                train_model(model, model_name, X_sensor, machine=machine)
    

    # ============ TRAINING ON NORMAL DATA ONLY ============
    if normal_only:
        # Data has to be preprocessed after splitting
        print('\nRunning model training on normal data only...')
        test_type='unsupervised'
        models = models_config['models'][test_type][data_type]

        X_total = load_data('cleaned_total.csv')

        X_prev = X_total[X_total.index < '2024-01-01'].copy()
        X_next = X_total[X_total.index >= '2024-01-01'].copy()

        print('Preprocessing < 2024 data...')
        X_prev, scaler = preprocess(X_prev, scale=True)

        print('Preprocessing subsequent data...')
        X_next, _ = preprocess(X_next, scale=True, scaler=scaler)

        print('Data before 2024: ', X_prev.shape)
        print('Data 2024 and after: ', X_next.shape)

        for model_name, model in models.items():
            print('Training: ', model_name)
            train_model(model, model_name, X_prev, X_next)

            for machine in MACHINES:
                print('-- Machine: ', machine)
                cols = [col for col in X_total.columns if machine in col]
                cols += ['total_avg']

                X_sensor_prev = X_prev[cols]
                X_sensor_next = X_next[cols]

                train_model(model, model_name, 
                            X_sensor_prev, X_sensor_next,
                            machine=machine)

    # ============= SEMISUPERVISED MODELING ================
    if semisup:
        print('\nRunning semisupervised models...')

        #if data_type == 'point':
        #    data = load_data('point_features_labeled.csv', index_cols=[0,1])
        #elif data_type == 'sub':
        #    data = load_data('sub_total_features.csv', index_cols=[0,1])
        #mask = (data.index.get_level_values(1) != MACHINES_TEST[0]) & (data.index.#get_level_values(1) != MACHINES_TEST[1])

        #X_train = data.iloc[mask].drop(columns='y')
        #X_test = data.iloc[~mask].drop(columns='y')
        #y_train = data['y'].iloc[mask]
        #y_test = data['y'].iloc[~mask]

        test_type = 'semisupervised'
        X_train, X_test, y_train = get_data(data_type, test_type)

        models = models_config['models'][test_type][data_type]

        for model_name, model in models.items():
            print('Training: ', model_name)
            train_model(model, model_name, data_type, test_type,
                         X_train, X_test, y_train)


    return


if __name__ == "__main__":
    #main(unsup=False, normal_only=False, semisup=True, 
    #     data_type='combined')
    main(unsup=False, normal_only=False, semisup=True, 
         data_type='point')
    
