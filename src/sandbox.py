from utils import GMMAnomalyDetector, load_data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier

def rolling_distance(a, b, window_size):
    s = (pd.Series(a) - pd.Series(b))**2
    distances = s.rolling(window=window_size, min_periods=1).apply(
        lambda x: np.sqrt(x.sum()))
    
    return distances

def scaling_effects():
    # Simulate data
    rng = np.random.default_rng(42)

    x1 = rng.normal(50,10,100)
    x2 = x1 + rng.normal(1000,100,100)
    x3 = x1 - rng.normal(10,5,100)
    x4 = x1 + rng.normal(10,10,100) + np.arange(0,100,1)

    df = pd.DataFrame({'a': x1, 'b': x2, 'c': x3, 'd': x4})

    total_mean = df.mean(axis=1)

    ax = df.plot()
    ax.plot(total_mean, color='0.9')
    plt.show()

    # Prescale data
    scaler = MinMaxScaler()
    scaler.set_output(transform='pandas')
    df_scaled = scaler.fit_transform(df)

    total_mean_scaled = df_scaled.mean(axis=1)

    ax = df_scaled.plot()
    ax.plot(total_mean_scaled, color='0.9')
    plt.show()

    df_new = []
    df_new_scaled = []

    # Make sensor-specific features
    for i, col in enumerate(df.columns):
        # Unscaled
        s = df[col]
        maxes = s.rolling(10, min_periods=1).max()
        means = s.rolling(10, min_periods=1).mean()
        dist = rolling_distance(s, total_mean, 10)
        dist_diff = dist.diff(1)

        feats = pd.DataFrame({'value': s, 'max': maxes, 
                              'mean': means, 'dist': dist,
                              'diff': dist_diff,
                              'total_mean': total_mean, 'sensor': i}).fillna(0)
        df_new.append(feats)
        
        # Scaled
        s = df_scaled[col]
        maxes = s.rolling(10, min_periods=1).max()
        means = s.rolling(10, min_periods=1).mean()
        dist = rolling_distance(s, total_mean_scaled, 10)
        dist_diff = dist.diff(1)

        feats = pd.DataFrame({'value': s, 'max': maxes, 
                              'mean': means, 'dist': dist, 
                              'diff': dist_diff,
                              'total_mean': total_mean, 'sensor': i}).fillna(0)
        df_new_scaled.append(feats)
    
    # Make row-stacked DataFrames (unscaled and scaled)
    df_rstack = pd.concat(df_new, axis=0)
    df_rstack_prescaled = pd.concat(df_new_scaled, axis=0)

    # Rename columns as sensor-specific for column-stacked DFs
    no_rename = ['total_mean']
    dfs_renamed = []
    dfs_scaled_renamed = []

    for i, (sensor_feats, sensor_feats_scaled) in enumerate(zip(df_new, df_new_scaled)):
        sensor_feats.drop(columns='sensor', inplace=True)
        sensor_feats_scaled.drop(columns='sensor', inplace=True)

        mapper = {
            col: f'{col}_s{i}' for col in sensor_feats.columns if col not in no_rename
        }
        print(mapper)

        dfs_renamed.append(sensor_feats.rename(columns=mapper))
        dfs_scaled_renamed.append(sensor_feats_scaled.rename(columns=mapper))
    
    # Make column-stacked DataFrames (unscaled and scaled)
    df_cstack = pd.concat(dfs_renamed, axis=1)
    df_cstack_prescaled = pd.concat(dfs_scaled_renamed, axis=1)
    
    # Remove duplicate "total_mean" column
    df_cstack = df_cstack.loc[:,~df_cstack.columns.duplicated(keep='last')].copy()
    df_cstack_prescaled = df_cstack_prescaled.loc[:,~df_cstack_prescaled.columns.duplicated(keep='last')].copy()

    # Scale all DataFrames
    cols = df_rstack.drop(columns='sensor').columns
    df_rstack_scaled = df_rstack.copy()
    df_rstack_prescaled_scaled = df_rstack_prescaled.copy()

    df_rstack_scaled[cols] = scaler.fit_transform(df_rstack[cols])
    df_cstack_scaled = scaler.fit_transform(df_cstack)

    df_rstack_prescaled_scaled[cols] = scaler.fit_transform(df_rstack_prescaled[cols])
    df_cstack_prescaled_scaled = scaler.fit_transform(df_cstack_prescaled)


    # Plot row-stacked DataFrames
    feat = 'dist'

    fig, axs = plt.subplots(2,2)

    print(df_rstack['sensor'].unique())
    for i in df_rstack['sensor'].unique():
        print(i)
        df_rstack[df_rstack['sensor'] == i][feat].plot(ax=axs[0,0])
        df_rstack_scaled[df_rstack_scaled['sensor'] == i][feat].plot(ax=axs[0,1])
        df_rstack_prescaled[df_rstack_prescaled['sensor'] == i][feat].plot(ax=axs[1,0])
        df_rstack_prescaled_scaled[df_rstack_prescaled_scaled['sensor'] == i][feat].plot(ax=axs[1,1])
    
    axs[0,0].set_title('Raw feature')
    axs[0,1].set_title('Scaled feature')
    axs[1,0].set_title('Feature from prescaled data')
    axs[1,1].set_title('Pre- and postscaled feature')

    fig.suptitle('Row-stacked (MultiIndex)')
    fig.tight_layout()
    plt.show()

    # Plot column-stacked DataFrames
    fig, axs = plt.subplots(2,2)
    print(df_cstack.columns)
    cols = [col for col in df_cstack.columns if feat in col]
    print(cols)
    df_cstack[cols].plot(ax=axs[0,0])
    df_cstack_scaled[cols].plot(ax=axs[0,1])
    df_cstack_prescaled[cols].plot(ax=axs[1,0])
    df_cstack_prescaled_scaled[cols].plot(ax=axs[1,1])
    
    axs[0,0].set_title('Raw feature')
    axs[0,1].set_title('Scaled feature')
    axs[1,0].set_title('Feature from prescaled data')
    axs[1,1].set_title('Pre- and postscaled feature')

    fig.suptitle('Column-stacked')
    fig.tight_layout()
    plt.show()


def main(config_hash):
    #df = load_data(f'data_simul20_{config_hash}.csv', test_type='unsupervised')
    rng = np.random.default_rng(42)

    df = pd.DataFrame({'X': rng.normal(0,1,100), 'y': rng.binomial(1,0.2, 100)})
    #model = GMMAnomalyDetector()
    model = RandomForestClassifier()

    if 'sensor_id' in df.columns:
       df = df.drop(columns='sensor_id')
    
    X = df.drop(columns='y')
    y = df['y']

    model.fit(X, y)

    #y_hat = pd.Series(model.predict(X))
    #print(y_hat.value_counts())
    y_hat = model.predict_proba(X)
    print(y_hat[:5, np.where(model.classes_ == 1)])
    y_hat = pd.DataFrame(y_hat, columns=model.classes_)

    print(y_hat[1].head())
    


if __name__ == "__main__":
    #config_hash = '9b319374'
    #scaling_effects()
    #main(config_hash)
    #print(np.logspace(-8, 3, 5))
    """
    import string
    rng = np.random.default_rng(42)
    d = {k: vs for k, vs in zip(string.ascii_lowercase[:4], [rng.integers(low=1, high=5, size=4) for _ in range(4)])}
    print(d)

    df = pd.DataFrame(d)
    print(df)
    sums = df.sum(axis=1)

    df_frac = df.copy()
    
    for col in df.columns:
        df_frac[col] = df_frac[col] / sums
    frac_sums = df_frac.mean(axis=0)
    print(frac_sums)
    df = pd.concat([df, frac_sums.to_frame().T], ignore_index=True)

    print(df)
    """

    import sys, os, psutil
    print(sys.executable)
    import numpy as np, scipy.linalg, sklearn
    from sklearn.decomposition import PCA
    
    #np.linalg.svd(np.random.rand(50, 5))          # forces MKL to load
    #for m in psutil.Process().memory_maps():
    #    p = m.path.lower()
    #    if any(k in p for k in ("mkl", "vcomp", "omp", "blas", "lapack")):
    #        print(m.path)
    #print('Still running')

    import os
    for p in os.environ["PATH"].split(os.pathsep):
        print(p)

    import numpy as np;           print("numpy", np.__version__, flush=True)
    np.linalg.svd(np.random.rand(50, 5)); print("numpy svd ok", flush=True)
    import scipy.linalg;          print("scipy.linalg import ok", flush=True)
    scipy.linalg.svd(np.random.rand(50, 5)); print("scipy svd ok", flush=True)
    import sklearn;               print("sklearn import ok", flush=True)
    from sklearn.decomposition import PCA; print("PCA import ok", flush=True)
    PCA(n_components=2).fit(np.random.rand(50, 5)); print("PCA fit ok", flush=True)








