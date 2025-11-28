#!/usr/bin/env python3
"""
Train per-bin regressors on the FULL training dataset and predict test set.
Saves:
 - prepared/price_range_clf.pkl (if created)
 - prepared/price_model_bin{b}_full.pkl  (one per bin)
 - prepared/test_price_strat_full.npy    (raw preds)
 - prepared/test_price_str_full_calibrated.npy (if calibrator exists)
 - outputs/submissions/submission_fulltrain_YYYYMMDD_HHMMSS.csv
"""
import os, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMRegressor
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
SUB = os.path.join(OUT, "submissions")
os.makedirs(PREP, exist_ok=True)
os.makedirs(SUB, exist_ok=True)

# Config - tune for speed/quality
SEED = 42
BASE_N_EST = 800    # increase for final (800-1500 recommended)
LR = 0.05

# load
X = np.load(os.path.join(PREP, "X_train_combined.npy"))
X_test = np.load(os.path.join(PREP, "X_test_combined.npy"))
y = np.load(os.path.join(PREP, "y_train.npy"))
print("Loaded shapes:", X.shape, X_test.shape, y.shape)

# define price bins (use same quantiles as during CV)
q1 = np.quantile(y, 0.33)
q2 = np.quantile(y, 0.67)
def price_bin(v):
    if v <= q1: return 0
    if v <= q2: return 1
    return 2
y_bin = np.array([price_bin(v) for v in y])
print("Price bin counts:", np.bincount(y_bin))

# classifier - load if exists else train
clf_path = os.path.join(PREP, "price_range_clf.pkl")
if os.path.exists(clf_path):
    clf = joblib.load(clf_path)
    print("Loaded existing classifier:", clf_path)
else:
    print("Training classifier to predict price bins...")
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED)
    clf.fit(X, y_bin)
    joblib.dump(clf, clf_path)
    print("Saved classifier to", clf_path)

# train one regressor per bin on full data
models = {}
for b in [0,1,2]:
    mask = (y <= q1) if b==0 else ((y > q1) & (y <= q2)) if b==1 else (y > q2)
    if mask.sum() < 50:
        print(f"Bin {b} too small ({mask.sum()} rows) - using all data")
        X_b = X
        y_b = y
    else:
        X_b = X[mask]
        y_b = y[mask]
    print(f"Training bin {b} model on {X_b.shape[0]} rows.")
    sample_weight = np.log1p(y_b)
    sample_weight = np.maximum(sample_weight, 1.0)
    model = LGBMRegressor(n_estimators=BASE_N_EST, learning_rate=LR, random_state=SEED,
                         reg_alpha=0.1, reg_lambda=0.1, num_leaves=31, n_jobs=-1)
    model.fit(X_b, y_b, sample_weight=sample_weight)
    models[b] = model
    joblib.dump(model, os.path.join(PREP, f"price_model_bin{b}_full.pkl"))
    print("Saved:", os.path.join(PREP, f"price_model_bin{b}_full.pkl"))

# Get classifier probabilities for test (smooth weighting)
proba = clf.predict_proba(X_test)  # shape (n_test, 3)

# Per-bin predictions on test
preds_per_bin = np.zeros((X_test.shape[0], 3))
for b in [0,1,2]:
    preds_per_bin[:, b] = models[b].predict(X_test)

# final test prediction: weighted by classifier probability
test_pred = (proba * preds_per_bin).sum(axis=1)

# Save raw final test preds
np.save(os.path.join(PREP, "test_price_str_full.npy"), test_pred)
print("Saved raw test preds to prepared/test_price_str_full.npy")

# Optionally apply calibrator if present
cal_path = os.path.join(PREP, "price_pred_calibrator.pkl")
if os.path.exists(cal_path):
    try:
        from sklearn.linear_model import LinearRegression
        lr = joblib.load(cal_path)
        # calibrator expects log1p input -> models were calibrated earlier on log1p, ensure shape
        test_cal = np.expm1(lr.predict(np.log1p(test_pred).reshape(-1,1)))
        np.save(os.path.join(PREP, "test_price_str_full_calibrated.npy"), test_cal)
        print("Applied calibrator and saved calibrated predictions.")
        final_pred = test_cal
    except Exception as e:
        print("Calibrator exists but failed to apply:", e)
        final_pred = test_pred
else:
    final_pred = test_pred

# Prepare submission (match test.csv)
test_csv = os.path.join(ROOT, "student_resource", "dataset", "test.csv")
test_df = pd.read_csv(test_csv)
if len(test_df) != len(final_pred):
    raise ValueError(f"Row mismatch test.csv {len(test_df)} vs preds {len(final_pred)}")

test_df["price"] = final_pred
sub_path = os.path.join(SUB, f"submission_fulltrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
test_df.to_csv(sub_path, index=False)
print("Saved submission to", sub_path)
print("Done.")
