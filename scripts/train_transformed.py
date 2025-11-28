#!/usr/bin/env python3
"""
Train LightGBM on log1p + QuantileTransformer(target) with price-stratified CV.
Saves OOF/test preds (backtransformed) and target transformer.
"""
import os, json, joblib, numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error
import lightgbm as lgb

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# Config
N_SPLITS = 5
SEED = 42
NUM_BOOST = 200
EARLY_STOP = 20
VERBOSE = 100

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    # avoid divide by zero
    mask = denom == 0
    denom[mask] = 1e-8
    return 100.0 * np.mean(np.abs(y_pred - y_true) / denom)

def load_features():
    X = np.load(os.path.join(PREP, "X_train_combined.npy"))
    X_test = np.load(os.path.join(PREP, "X_test_combined.npy"))
    # add sentence embeddings if present
    sent_train_path = os.path.join(PREP, "X_train_sent.npy")
    sent_test_path  = os.path.join(PREP, "X_test_sent.npy")
    if os.path.exists(sent_train_path) and os.path.exists(sent_test_path):
        X_sent = np.load(sent_train_path)
        X_test_sent = np.load(sent_test_path)
        print("Concatenating sentence embeddings:", X_sent.shape)
        X = np.hstack([X, X_sent])
        X_test = np.hstack([X_test, X_test_sent])
    y = np.load(os.path.join(PREP, "y_train.npy"))
    return X, X_test, y

def prepare_target(y):
    # Winsorize upper tail at 99.5 percentile
    ub = np.quantile(y, 0.995)
    y_clipped = np.clip(y, 0.01, ub)
    y_log = np.log1p(y_clipped)
    qt = QuantileTransformer(output_distribution='normal', random_state=SEED)
    y_trans = qt.fit_transform(y_log.reshape(-1,1)).flatten()
    return y_trans, qt, y_log

def price_stratified_folds(y, n_splits=5, n_bins=10):
    # stratify using price quantiles on raw y
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates='drop')
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(skf.split(np.arange(len(y)), bins))

def main():
    X, X_test, y = load_features()
    print("Shapes X,y,X_test:", X.shape, y.shape, X_test.shape)
    y_trans, qt, y_log = prepare_target(y)
    joblib.dump(qt, os.path.join(PREP, "target_transformer.joblib"))
    folds = price_stratified_folds(y, n_splits=N_SPLITS, n_bins=10)
    oof = np.zeros(len(y))
    test_preds_accum = np.zeros(X_test.shape[0])
    models = []
    for i, (tr_idx, val_idx) in enumerate(folds):
        print("Fold", i+1)
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y_trans[tr_idx], y_trans[val_idx]
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        params = {
            "objective": "regression",
            "metric": "rmse",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "seed": SEED
        }
        model = lgb.train(params, dtrain, num_boost_round=NUM_BOOST, valid_sets=[dtrain,dval],
                          callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOP),
                                     lgb.log_evaluation(period=VERBOSE)])
        # predict in transformed space then inverse-transform to original
        val_pred_trans = model.predict(X_val, num_iteration=model.best_iteration)
        # inverse quantile -> log -> expm1
        val_pred_log = qt.inverse_transform(val_pred_trans.reshape(-1,1)).flatten()
        val_pred = np.expm1(val_pred_log)
        oof[val_idx] = val_pred
        # test preds
        test_pred_trans = model.predict(X_test, num_iteration=model.best_iteration)
        test_pred_log = qt.inverse_transform(test_pred_trans.reshape(-1,1)).flatten()
        test_pred = np.expm1(test_pred_log)
        test_preds_accum += test_pred / N_SPLITS
        models.append(model)
        joblib.dump(model, os.path.join(PREP, f"model_fold_{i+1}.pkl"))
    # Save
    np.save(os.path.join(PREP, "oof_preds_transformed.npy"), oof)
    np.save(os.path.join(PREP, "test_preds_transformed.npy"), test_preds_accum)
    # metrics
    metrics = {
        "oof_rmse": float(np.sqrt(((oof - y)**2).mean())),
        "oof_smape": float(smape(y, oof)),
        "oof_mean_true": float(np.mean(y)),
        "oof_mean_pred": float(np.mean(oof))
    }
    with open(os.path.join(OUT, "metrics_transformed.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics:", metrics)
    joblib.dump(models[-1], os.path.join(PREP, "lgb_model_last_fold_tfidf.pkl"))
    print("Saved models and preds to prepared/ and outputs/")
if __name__ == "__main__":
    main()
