import time
import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import lightgbm
import pandas as pd
import numpy as np
# pd.options.mode.copy_on_write = True
from cuml.preprocessing import TargetEncoder
from sklearn.model_selection import KFold
import lightgbm as lgb
import warnings
from xgboost import XGBRegressor
import pickle
import gc
import joblib
import os
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge

class model():
    def __init__(self,config,X,y,sub,test,encoded_columns):
        self.KFOLD = config['KFOLD']
        self.RANDOM_STATE = config['RANDOM_STATE']
        self.X = X
        self.y = y
        self.sub = sub 
        self.test = test
        self.encoded_columns = encoded_columns

    def fit_predict(self):
        cv = KFold(self.KFOLD, random_state=self.RANDOM_STATE, shuffle=True)
        y_pred_lgb = np.zeros(len(self.sub))
        oof_lgb = np.zeros(len(self.X))

        y_pred_xgb = np.zeros(len(self.sub))
        oof_xgb = np.zeros(len(self.X))

        i = 0
        for j, (idx_train, idx_valid) in enumerate(cv.split(self.X, self.y)):
            print(f"#Fold {i+1} #")  
            i += 1
            start = time.time()
            X_train, y_train = self.X.iloc[idx_train], self.y.iloc[idx_train]
            X_valid, y_valid = self.X.iloc[idx_valid], self.y.iloc[idx_valid]
            X_test = self.test[self.X.columns].copy()

            encoder = TargetEncoder(n_folds=7, seed=42, stat="mean")
            from sklearn.preprocessing import TargetEncoder

            # Runs on CPU
            encoder = TargetEncoder(cv=7, random_state=42)

            for col in encoded_columns:
                X_train[col] = encoder.fit_transform(X_train[[col]], y_train).astype('float32')
                X_valid[col] = encoder.transform(X_valid[[col]]).astype('float32')
                X_test[col] = encoder.transform(X_test[[col]]).astype('float32')
                
            gc.collect()
            del encoder
            breakpoint()
            # X_train = X_train.drop(['Listening_Time_minutes'],axis=1)
            
            model_lgb = lgb.LGBMRegressor(
                n_iter=1000,
                max_depth=-1,
                num_leaves=1024,
                colsample_bytree=0.25,
                subsample = 0.9,
                learning_rate=0.03,
                objective='l2',
                metric='rmse', 
                verbosity=-1,
                max_bin=1024,
                # device='gpu',
            )

            model_lgb.fit(
                X_train, y_train,
                eval_set=[(X_valid, y_valid)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=100),
                    lgb.log_evaluation(100)],
            ) 
            oof_lgb[idx_valid] = model_lgb.predict(X_valid)
            y_pred_lgb += model_lgb.predict(X_test)
            
            del model_lgb
            gc.collect()


            model_xgb = XGBRegressor(
                # tree_method='gpu_hist',   
                tree_method='hist', 
                n_jobs=-1,
                # predictor='gpu_predictor',
                max_depth=15,
                colsample_bytree=0.25,
                subsample=0.9,
                n_estimators=10_000,
                learning_rate=0.03,
                enable_categorical=True,
                early_stopping_rounds=100,  
                min_child_weight=10,
                # device='cuda'  
            )
            # breakpoint()
            model_xgb.fit(X_train.drop(columns = self.encoded_columns), y_train, eval_set=[(X_valid.drop(columns = self.encoded_columns), y_valid)], verbose=100)
           
            oof_xgb[idx_valid] = model_xgb.predict(X_valid)
            y_pred_xgb += model_xgb.predict(X_test)
            
            print(np.sqrt(mean_squared_error(y_valid,oof_xgb[idx_valid])))
            gc.collect()
            end = time.time()
            print(f"Time Elapsed: {end-start} seconds")

            del X_train, y_train,X_valid, y_valid, X_test,model_xgb
            

        y_pred_lgb /= self.KFOLD   
        y_pred_xgb /= self.KFOLD

        df_ensemble_train = pd.DataFrame({
            'lgb': oof_lgb,
            'xgb': oof_xgb
        })

        df_ensemble_test = pd.DataFrame({
            'lgb': y_pred_lgb,
            'xgb': y_pred_xgb
        })

        model_ridge = Ridge(alpha=0.0)
        model_ridge.fit(df_ensemble_train, y)


        y_pred = model_ridge.predict(df_ensemble_train)
        y_pred_test = model_ridge.predict(df_ensemble_test)


        rmse_train_ensemble = np.sqrt(mean_squared_error(y_pred, y))
        rmse_train_xgb = np.sqrt(mean_squared_error(oof_xgb,y))
        rmse_train_lgb = np.sqrt(mean_squared_error(oof_lgb,y))


        print(f"Lgbm Train RMSE: {rmse_train_lgb}")
        print(f"Xgboost Train RMSE: {rmse_train_xgb}")
        print(f"Ensemble Train RMSE: {rmse_train_ensemble}") 

        return y_pred_test





