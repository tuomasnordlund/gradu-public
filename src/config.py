import numpy as np

configs = {
    'general_config': {
        'dataset_name': None, # None runs all datasets
        'test_type': 'supervised',
        'train_size': 0.9, # size of training set
        'faulty': None, # None uses S0 for simulated, 3A for true data
        'run_individual_sensors': False,
        'use_scaled_features': False
    },

    'models_config': {
        'models': {
            'unsupervised': ['IsoForest', 'LOF', 'PCA', 'KMeans','DBSCAN', 'GaussianMixture', 'OneClassSVM'], # AE, VAE, VAE-LSTM
            'supervised': ['RandomForest', 'AdaBoost', 'KNeighbors', 'LogisticRegression', 'MLP', 'XGBoost', 'SVM'],

            #'normal': {
            #    'point': ['LOF'], # AE, VAE
            #    'sub': ['LOF', 'OneClassSVM']
            #},
            
        },

        'params': {
            'RandomForest': {'model__n_estimators': [20, 50, 100, 150]},

            'AdaBoost': {'model__n_estimators': [20, 50, 100, 150], 
                         'model__learning_rate': [1.0, 5.0, 10.0]},

            'KNeighbors': {'model__n_neighbors': [5, 10, 15]},

            'LogisticRegression': {'model__C': list(np.logspace(-8, 3, 5)), 
                                   'model__l1_ratio': [0, 0.5, 1], 
                                   'model__solver': ['saga'], 
                                   'model__penalty': ['elasticnet']},

            'SVM': {'model__C': list(np.logspace(-8, 3, 5)), 
                    'model__gamma': ['scale', 'auto']},

            'MLP': {'model__alpha': [0.1, 0.5, 1, 4]},

            'XGBoost': {'model__learning_rate': [0.1, 0.4, 0.8]}
        },

        'tune_hyperparams': {
            'point': 3, 'sub': 3,
            'scoring': 'roc_auc' #'accuracy'
        }
    },

    # data_type      : 'point' or 'sub'
    # pca_type       : 'linear', 'kernel' or None
    # window_size    : Window length in days; can be overwritten
    # multi_index    : if True, stacks sensors row-wise
    # max_gap        : Maximum gap of missing values tolerated (in days)
    # _diff features : False, int or list for lag(s)
    # time_features  : Must be found in index
    #
    # All features are rolling features except `total_avg`, which is 
    # the exact mean of all sensors at each timestep
    #
    # TODO: add shifted values?
    'feature_config': {
        # General configurations
        'data_type': 'sub',
        'pca_type': 'linear',
        'pca_n_components': 0.9,
        'window_size': 30,
        'multi_index': True,
        'max_gap': 1,

        # Features
        'mean': True,
        'mean_diff': 365,
        'std': True,
        'std_diff': False,
        'max': True,
        'max_diff': 365,
        'dist': True,
        'dist_diff': [30, 365],
        'total_avg': True,
        'total_std': 60,
        'time_features': ['dayofyear', 'month']
    },

    'data_load_config': {
        'unsupervised': {
            'point': {
                "label_suffix": "",
                "index_cols": 0,
                "drop_y": False
            },
            'sub': {
                "label_suffix": "",
                "index_cols": [0,1],
                "drop_y": False
            },
            'combined': {
                "label_suffix": "_labeled",
                "index_cols": [0,1],
                "drop_y": True
            }
        },
        'normal': {
            'point': {
                "label_suffix": "",
                "index_cols": 0,
                "drop_y": False
            },
            'sub': {
                "label_suffix": "",
                "index_cols": [0,1],
                "drop_y": False
            },
            'combined': {
                "label_suffix": "_labeled",
                "index_cols": [0,1],
                "drop_y": True
            }
        },
        'semisupervised': {
            'point': {
                "label_suffix": "_labeled",
                "index_cols": [0,1],
                'drop_y': False
            },
            'sub': {
                "label_suffix": "_labeled",
                "index_cols": [0,1],
                "drop_y": False
            },
            'combined': {
                "label_suffix": "_labeled",
                "index_cols": [0,1],
                "drop_y": False
            }
        }

    }
}