import numpy as np

configs = {
    'models_config': {
        'models': {
            'unsupervised': {
                'point': ['IsoForest', 'LOF', 'KMeans','DBSCAN'], # AE, VAE, VAE-LSTM
                'sub': ['IsoForest', 'LOF', 'KMeans', 'DBSCAN', 'OneClassSVM']
            },

            'normal': {
                'point': ['LOF'], # AE, VAE
                'sub': ['LOF', 'OneClassSVM']
            },

            'semisupervised': {
                'point': ['RandomForest', 'AdaBoost', 'KNeighbors', 'LogisticRegression'],
                'sub': ['RandomForest', 'AdaBoost', 'KNeighbors', 'LogisticRegression', 'SVM']
            }
        },

        'params': {
            'RandomForest': {'n_estimators': [20, 50, 100, 150]},
            'AdaBoost': {'n_estimators': [20, 50, 100, 150], 'learning_rate': [1.0, 5.0, 10.0]},
            'KNeighbors': {'n_neighbors': [5, 10, 15]},
            'LogisticRegression': {'C': list(np.logspace(-8, 3, 5)), 'l1_ratio': [0, 0.5, 1], 'solver': ['saga'], 'penalty': ['elasticnet']},
            'SVM': {'C': list(np.logspace(-8, 3, 5)), 'gamma': ['scale', 'auto']}
        },

        'tune_hyperparams': {
            'point': 3, 'sub': 5,
            'scoring': 'roc_auc'
        }
    },

    'feature_config': {
        # General configurations
        'data_type': 'sub',      # 'point' or 'sub'
        'pca_type': 'linear',    # 'linear', 'kernel' or None
        'pca_n_components': 3,   
        'window_size': 30,       # Window length in days; can be overwritten
        'multi_index': True,     # If true, sensors are stacked
        'max_gap': 1,            # Maximum gap of missing values to tolerate in days

        # Features
        'mean': True,             # Rolling average
        'mean_diff': 365,         # False, int or list for lag(s)
        'std': True,
        'std_diff': False,
        'max': True,
        'max_diff': 365,
        'dist': True,
        'dist_diff': [30, 365],
        'total_avg': True,
        'total_std': 60,         # Rolling total std; int overrides default window
        'time_features': ['dayofyear', 'month'] # Must be found in index
        # TODO: add shifted values?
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