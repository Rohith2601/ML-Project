#!/usr/bin/env python3
import sys, numpy as np, pandas as pd

def smape(y_true, y_pred):
    denom = (abs(y_true) + abs(y_pred)) / 2
    denom[denom == 0] = 1e-8
    return 100.0 * (abs(y_pred - y_true) / denom).mean()

if __name__ == "__main__":
    # usage:
    # python eval_smape.py prepared/y_train.npy prepared/oof_preds_transformed.npy
    # or:
    # python eval_smape.py sample_test_out.csv outputs/submissions/submission_xxx.csv
    a = sys.argv[1]; b = sys.argv[2]
    if a.endswith(".npy") and b.endswith(".npy"):
        y_true = np.load(a)
        y_pred = np.load(b)
    else:
        df_true = pd.read_csv(a)
        df_pred = pd.read_csv(b)
        # try to find column names
        if "price" in df_true.columns:
            y_true = df_true["price"].values
        else:
            y_true = df_true.iloc[:, -1].values
        if "price" in df_pred.columns:
            y_pred = df_pred["price"].values
        else:
            y_pred = df_pred.iloc[:, -1].values
    print("SMAPE:", smape(y_true, y_pred))
