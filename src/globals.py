from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.cluster import HDBSCAN
from utils import KMeansAD, PCAAnomalyDetector, GMMAnomalyDetector
from sklearn.svm import OneClassSVM, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier


from xgboost import XGBClassifier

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

for i in range(10):
    ALT_NAMES_BY_MACHINE[f'sensor{i}'] = f'S{i}'

MACHINE_BY_ALT_NAME = {v:k for k, v in ALT_NAMES_BY_MACHINE.items()}

MACHINES = list(ALT_NAMES_BY_MACHINE.keys())

GROUP_NAMES_FIN = {
    'group_1': 'ryhmä 1',
    'group_2': 'ryhmä 2',
    'group_3': 'ryhmä 3'
}

TEST_MACHINES = ['1A', '2C']

MODELS = {
    'IsoForest': IsolationForest(n_estimators=50, random_state=42),
    'LOF': LocalOutlierFactor(),
    'PCA': PCAAnomalyDetector(percentile=98, random_state=42),
    'KMeans': KMeansAD(percentile=98, random_state=42),
    'DBSCAN': HDBSCAN(min_cluster_size=20, algorithm='ball_tree'),
    'GaussianMixture': GMMAnomalyDetector(percentile=98, random_state=42),
    'OneClassSVM': OneClassSVM(nu=0.02),

    'RandomForest': RandomForestClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42),
    'KNeighbors': KNeighborsClassifier(),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'MLP': MLPClassifier(random_state=42, max_iter=500),
    'XGBoost': XGBClassifier(n_estimators=50, learning_rate=0.1, seed=42),
    'SVM': SVC(probability=True, random_state=42),
    # AE, VAE, VAE-LSTM
}