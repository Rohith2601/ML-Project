#!/usr/bin/env python3
import os, json, joblib, numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

N_SPLITS = 5
SEED = 42
NUM_BOOST = 1200
EARLY_STOP = 100
VERBOSE = 100

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom[denom==0] = 1e-8
    return 100.0 * np.mean(np.abs(y_pred - y_true) / denom)

# Load features
X = np.load(os.path.join(PREP, "X_train_full.npy"))
X_test = np.load(os.path.join(PREP, "X_test_full.npy"))
y = np.load(os.path.join(PREP, "y_train.npy"))

# Target transform
ub = np.quantile(y, 0.995)
y_clipped = np.clip(y, 0.01, ub)
y_log = np.log1p(y_clipped)
qt = QuantileTransformer(output_distribution='normal', random_state=SEED)
y_trans = qt.fit_transform(y_log.reshape(-1,1)).flatten()
joblib.dump(qt, os.path.join(PREP, "target_transformer_full.joblib"))

# Stratified folds by price quantile
bins = pd.qcut(y, q=10, labels=False, duplicates='drop')
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof = np.zeros(len(y))
test_preds_acc = np.zeros(X_test.shape[0])

params = {
    "objective": "regression",
    "metric": "rmse",
    "verbosity": -1,
    "boosting_type": "gbdt",
    "seed": SEED,
    "learning_rate": 0.03,
    "num_leaves": 127,
    "min_data_in_leaf": 10,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.9,
}

for fold, (tr, val) in enumerate(skf.split(np.arange(len(y)), bins)):
    print("Fold", fold+1)
    X_tr, X_val = X[tr], X[val]
    y_tr, y_val = y_trans[tr], y_trans[val]
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    model = lgb.train(params, dtrain, num_boost_round=NUM_BOOST, valid_sets=[dtrain,dval],
                      callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOP), lgb.log_evaluation(period=VERBOSE)])
    # Predict and inverse-transform
    val_tr = model.predict(X_val, num_iteration=model.best_iteration)
    val_log = qt.inverse_transform(val_tr.reshape(-1,1)).flatten()
    val_pred = np.expm1(val_log)
    oof[val] = val_pred
    test_tr = model.predict(X_test, num_iteration=model.best_iteration)
    test_log = qt.inverse_transform(test_tr.reshape(-1,1)).flatten()
    test_pred = np.expm1(test_log)
    test_preds_acc += test_pred / N_SPLITS
    joblib.dump(model, os.path.join(PREP, f"lgb_model_full_fold{fold+1}.pkl"))

np.save(os.path.join(PREP, "oof_preds_transformed_full.npy"), oof)
np.save(os.path.join(PREP, "test_preds_transformed_full.npy"), test_preds_acc)

metrics = {
    "oof_smape": float(smape(y, oof)),
    "oof_rmse": float(np.sqrt(((oof - y)**2).mean()))
}
with open(os.path.join(OUT, "metrics_transformed_full.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("Metrics:", metrics)
print("Saved preds and models to prepared/")

