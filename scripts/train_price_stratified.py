#!/usr/bin/env python3
import os, json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMRegressor
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

N_SPLITS = 5
SEED = 42

# load
X = np.load(os.path.join(PREP,"X_train_combined.npy"))
X_test = np.load(os.path.join(PREP,"X_test_combined.npy"))
y = np.load(os.path.join(PREP,"y_train.npy"))
print("Loaded shapes:", X.shape, X_test.shape, y.shape)

# bins (3 ranges)
q1 = np.quantile(y, 0.33)
q2 = np.quantile(y, 0.67)
def price_bin(v):
    if v <= q1: return 0
    if v <= q2: return 1
    return 2
y_bin = np.array([price_bin(v) for v in y])

# classifier to predict bin
clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
clf.fit(X, y_bin)
joblib.dump(clf, os.path.join(PREP, "price_range_clf.pkl"))
print("Saved classifier")

# Stratified CV OOF for regressors
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof = np.zeros(len(y))
test_preds = np.zeros(X_test.shape[0])
models = {0:[],1:[],2:[]}

# quick settings (adjust n_estimators for final runs)
BASE_N_EST = 300   # lower for smoke, increase to 800-1500 for final
LR = 0.05

for fold, (tr, val) in enumerate(skf.split(X, y_bin)):
    print("Fold", fold+1)
    X_tr, X_val = X[tr], X[val]
    y_tr, y_val = y[tr], y[val]
    y_bin_val = y_bin[val]

    # train three regressors (on SUBSETS)
    for b in [0,1,2]:
        # build mask on training indices (tr)
        if b == 0:
            mask_tr = (y[tr] <= q1)
        elif b == 1:
            mask_tr = (y[tr] > q1) & (y[tr] <= q2)
        else:
            mask_tr = (y[tr] > q2)

        # if too few samples, fall back to all training rows
        if np.sum(mask_tr) < 50:
            X_tr_b = X_tr
            y_tr_b = y_tr
        else:
            X_tr_b = X_tr[mask_tr]
            y_tr_b = y_tr[mask_tr]

        # sample_weight emphasize larger prices
        sample_weight = np.log1p(y_tr_b)
        # ensure weights non-zero
        sample_weight = np.maximum(sample_weight, 1.0)

        model = LGBMRegressor(n_estimators=BASE_N_EST, learning_rate=LR,
                             random_state=SEED, reg_alpha=0.1, reg_lambda=0.1,
                             num_leaves=31, n_jobs=-1)
        # NOTE: we do NOT pass early_stopping_rounds to .fit for compatibility.
        model.fit(X_tr_b, y_tr_b, sample_weight=sample_weight)
        models[b].append(model)
        joblib.dump(model, os.path.join(PREP, f"price_model_bin{b}_fold{fold+1}.pkl"))

    # OOF predictions: for validation rows use model for their true bin
    for j, i in enumerate(val):
        b = int(y_bin[i])
        pred = models[b][-1].predict(X[i].reshape(1, -1))
        oof[i] = float(pred[0])

    # test preds: average last-model predictions for each bin
    for b in [0,1,2]:
        test_preds += models[b][-1].predict(X_test) / (N_SPLITS * 3.0)

# metrics
rmse = np.sqrt(np.mean((oof - y)**2))
den = (np.abs(oof)+np.abs(y))/2
den[den==0] = 1e-8
smape = 100.0 * np.mean(np.abs(oof-y)/den)
print("OOF RMSE:", rmse)
print("OOF SMAPE:", smape)

np.save(os.path.join(PREP,"oof_price_strat.npy"), oof)
np.save(os.path.join(PREP,"test_price_strat.npy"), test_preds)

with open(os.path.join(OUT,"metrics_price_strat.json"), "w") as f:
    json.dump({"oof_rmse":float(rmse), "oof_smape":float(smape)}, f, indent=2)
print("Saved outputs and models.")
