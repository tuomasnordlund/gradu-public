import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.svm import OneClassSVM, SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

configs = {
    'models_config': {
        'models': {
            'unsupervised': {
                'point': {
                    'IsoForest': IsolationForest(n_estimators=50),
                    'LOF': LocalOutlierFactor(),
                },
                'sub': {
                    'IsoForest': IsolationForest(n_estimators=50),
                    'LOF': LocalOutlierFactor(),
                    'OneClassSVM': OneClassSVM()
                },
                'combined': {
                    'IsoForest': IsolationForest(n_estimators=50),
                    'LOF': LocalOutlierFactor(),
                    'OneClassSVM': OneClassSVM()
                }
            },

            'normal': {
                'point': {
                    'LOF': LocalOutlierFactor(novelty=True),
                },
                'sub': {
                    'LOF': LocalOutlierFactor(novelty=True),
                    'OneClassSVM': OneClassSVM()
                },
                'combined': {
                    'LOF': LocalOutlierFactor(novelty=True),
                    'OneClassSVM': OneClassSVM()
                }
            },

            'semisupervised': {
                'point': {
                    'RandomForest': RandomForestClassifier(),
                    'AdaBoost': AdaBoostClassifier(),
                    'KNeighbors': KNeighborsClassifier(),
                },
                'sub': {
                    'RandomForest': RandomForestClassifier(),
                    'AdaBoost': AdaBoostClassifier(),
                    'KNeighbors': KNeighborsClassifier(),
                    'SVM': SVC()
                },
                'combined': {
                    'RandomForest': RandomForestClassifier(),
                    'AdaBoost': AdaBoostClassifier(),
                    'KNeighbors': KNeighborsClassifier(),
                    'SVM': SVC()
                }
                
            }
        },

        'params': {
            'RandomForest': {'n_estimators': [20, 50, 100, 150]},
            'AdaBoost': {'n_estimators': [20, 50, 100, 150], 'learning_rate': [1.0, 5.0, 10.0]},
            'KNeighbors': {'n_neighbors': [5, 10, 15]},
            'SVM': {'C': np.logspace(-8, 3, 5), 'gamma': ['scale', 'auto']}
        },

        'tune_hyperparams': {
            'point': 3, 'sub': True, 'combined': True,
            'scoring': 'roc_auc'
        }
    },

    'feature_config': {
        # General configurations
        'data_type': 'combined', # 'point', 'sub' or 'combined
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