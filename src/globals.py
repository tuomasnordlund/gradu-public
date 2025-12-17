from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.svm import OneClassSVM, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

GROUPS = {
    'group_1': ['laitedata_199', 
                'laitedata_340', 
                'laitedata_617'],  # Host 199
    
    'group_2': ['laitedata_573', 
                'laitedata_581', 
                'laitedata_605'],  # Host 581
    
    'group_3': ['laitedata_216', 
                'laitedata_249', 
                'laitedata_302']  # Host 216
}

ALT_NAMES = {
    'group_1': ['1A', '1B', '1C'],
    'group_2': ['2A', '2B', '2C'],
    'group_3': ['3A', '3B', '3C']
}

ALT_NAMES_BY_MACHINE = {
    'laitedata_199': '1A', 
    'laitedata_340': '1B', 
    'laitedata_617': '1C',
    'laitedata_573': '2A', 
    'laitedata_581': '2B', 
    'laitedata_605': '2C',
    'laitedata_216': '3A', 
    'laitedata_249': '3B', 
    'laitedata_302': '3C'
}

MACHINES = list(ALT_NAMES_BY_MACHINE.keys())

GROUP_NAMES_FIN = {
    'group_1': 'ryhmä 1',
    'group_2': 'ryhmä 2',
    'group_3': 'ryhmä 3'
}

TEST_MACHINES = ['1A', '2C']

MODELS = {
    'IsoForest': IsolationForest(n_estimators=50),
    'LOF': LocalOutlierFactor(),
    'KMeans': KMeans(),
    'DBSCAN': DBSCAN(),
    'OneClassSVM': OneClassSVM(),
    'RandomForest': RandomForestClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'KNeighbors': KNeighborsClassifier(),
    'LogisticRegression': LogisticRegression(),
    'SVM': SVC()
    # AE, VAE, VAE-LSTM
}