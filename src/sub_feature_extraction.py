import numpy as np
import pandas as pd

from utils import scale_data

def make_subsequences_no_timesteps(series):
    series = series.loc[series.first_valid_index():series.last_valid_index()]
    print('\nLength between valid indices: ', len(series))

    # Get first day and drop values if not full day
    first_day = series.index[0].strftime('%Y-%m-%d')
    print('First day: ', first_day)

    first_vals = series.loc[first_day]
    print('Length of first day: ', len(first_vals))
    
    if len(first_vals) != 90:
        series = series.drop(index=first_vals.index)
        print('Series length after dropping first day: ', len(series))
    
    # Get individual days
    dates = series.index.normalize().unique()

    # Get only full days (drop the rest from the end)
    vals = series.values
    n_over = len(vals) % 90
    print('# over: ', n_over)
    
    # If not divisible by 90, drop extra values and the last index
    if n_over > 0:
        vals = vals[:-n_over]
        dates = dates[:-1]


    # Reshape data, assuming that first value begins a new day
    data_reshaped = pd.DataFrame(vals.reshape((-1,90)), index=dates)

    return data_reshaped



def make_subsequences(data_orig, sensor):
    """
    Create a subsequence dataset of a single sensor where 
    one row corresponds to a single day of measurements.
    """
    # Take wanted measurements and corresponding timesteps
    df = data_orig[[f'value_{sensor}', 'timesteps']]
    
    # Crop data to begin from the first full day
    idx = df['timesteps'].argmin()
    df = df.iloc[idx:]
    
    # Assign a group number to each full cycle
    df['cycle'] = df.groupby('timesteps').cumcount()
    
    # Get dates for each cycle
    dates = df[df['timesteps'] == 45].index.normalize()
    #dates = dates.strftime('%Y-%m-%d')
    
    # Pivot the table
    reshaped = df.pivot(index='cycle', columns='timesteps', values=f'value_{sensor}')
    
    # Set dates as index and sort columns by timestep
    reshaped = reshaped.set_index(dates)
    reshaped = reshaped.sort_index(axis=1)
    
    return reshaped


def make_subsequences_no_timesteps(series):
    series = series.loc[series.first_valid_index():series.last_valid_index()]
    print('\nLength between valid indices: ', len(series))

    # Get first day and drop values if not full day
    first_day = series.index[0].strftime('%Y-%m-%d')
    print('First day: ', first_day)

    first_vals = series.loc[first_day]
    print('Length of first day: ', len(first_vals))
    
    if len(first_vals) != 90:
        series = series.drop(index=first_vals.index)
        print('Series length after dropping first day: ', len(series))
    
    # Get individual days
    dates = series.index.normalize().unique()

    # Get only full days (drop the rest from the end)
    vals = series.values
    n_over = len(vals) % 90
    print('# over: ', n_over)
    
    # If not divisible by 90, drop extra values and the last index
    if n_over > 0:
        vals = vals[:-n_over]
        dates = dates[:-1]


    # Reshape data, assuming that first value begins a new day
    data_reshaped = pd.DataFrame(vals.reshape((-1,90)), index=dates)

    return data_reshaped


def make_subsequence_datasets(dataset):
    # Initialize full dataset dictionary
    subseq_datasets = dict()

    # Iterate through original cleaned datasets
    for group in ['group_1', 'group_2', 'group_3']:

        # Initialize dictionary for in-group datasets
        ingroup_datasets = dict()

        # Iterate through sensons
        for sensor in GROUPS[group]:
            if '617' in sensor and 'value_laitedata_617' not in dataset.columns:
                print('Handling sensor 617 but sensor not found in dataset columns.')
                continue
            
            # Get values
            series = dataset[f'value_{sensor}']

            new_dataset = make_subsequences_no_timesteps(series)
            
            ingroup_datasets[sensor] = new_dataset
        
        subseq_datasets[group] = ingroup_datasets
    
    return subseq_datasets


