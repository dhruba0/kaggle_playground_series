import pandas as pd
import gc
import yaml
from joblib import Parallel, delayed
from tqdm import tqdm
from itertools import combinations
import warnings

from feature_creation import  process_columns, feature_eng
from model import model
def run_pipeline(config):
    warnings.simplefilter('ignore')

    train = pd.read_csv(config['train_path'])
    test = pd.read_csv(config['test_path'])
    original = pd.read_csv(config['external_data_path'])
    sub = pd.read_csv(config['submission_path'])

    num_cols = test.select_dtypes(exclude=['object', 'category']).columns

    # Find columns with cardinality less than num_rows / 100
    low_cardinality_numerical = [
        col for col in num_cols
        if train[col].round(0).nunique() < len(train) / 100
    ]

    train = feature_eng(train,original)
    test = feature_eng(test,original)

    interact_cols = pd.Series(config['encode_columns'] + low_cardinality_numerical).unique().tolist()

    results = Parallel(n_jobs=-1)(
    delayed(process_columns)(cols, train, test)
    for r in config['pair_size']
    for cols in tqdm(list(combinations(interact_cols, r)), desc=f"Processing pairs of size {r}")
    )

    gc.collect()
    # Add new columns to train and test
    for new_col_name, train_col, test_col in results:
        train[new_col_name] = train_col
        test[new_col_name] = test_col
    gc.collect()
    # Save column names
    encoded_columns = [name for name, _, _ in results]
    del results
    X = train.drop(columns=['Listening_Time_minutes','Episode_Title'])
    y = train['Listening_Time_minutes']

    features = list(X)
    Model = model(config,X,y,sub,test,encoded_columns)
    pred = Model.fit_predict()

    sub.Listening_Time_minutes = pred 
    sub.to_csv('output/submissions.csv')


if __name__ == "__main__":
  with open("config.yaml", "r") as file:
      config = yaml.safe_load(file)
  
  run_pipeline(config)
  print("pipeline ran successfully!!")

