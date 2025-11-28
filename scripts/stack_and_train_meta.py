#!/usr/bin/env python3
import os, numpy as np, joblib, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
SUB = os.path.join(OUT, "submissions")
os.makedirs(OUT, exist_ok=True)
os.makedirs(SUB, exist_ok=True)

def try_load(path):
    if path is None: return None
    if os.path.exists(path):
        print("Loading:", path)
        return np.load(path)
    return None

# load y, OOFs and test preds
y = try_load(os.path.join(PREP, "y_train.npy"))
if y is None:
    raise SystemExit("prepared/y_train.npy missing")

oof_global = try_load(os.path.join(PREP, "oof_preds_transformed.npy"))
oof_strat  = try_load(os.path.join(PREP, "oof_price_strat.npy"))

# test preds sources (try multiple known names)
test_global = try_load(os.path.join(PREP, "test_preds_transformed.npy"))
test_strat  = try_load(os.path.join(PREP, "test_price_str_full.npy"))
if test_strat is None:
    test_strat = try_load(os.path.join(PREP, "test_price_str.npy"))
if test_strat is None:
    test_strat = try_load(os.path.join(PREP, "test_price_strat.npy"))

print("Available OOF sources:",
      "global" if oof_global is not None else "-", 
      "strat"  if oof_strat is not None else "-")
print("Available TEST sources:",
      "global" if test_global is not None else "-", 
      "strat"  if test_strat is not None else "-")

# require at least one OOF source
if oof_global is None and oof_strat is None:
    raise SystemExit("No OOF preds available (expected oof_preds_transformed.npy or oof_price_strat.npy)")

# helper to sanitize predictions (clip negatives, fill NaN)
def sanitize(arr):
    if arr is None: return None
    a = np.array(arr, dtype=np.float64)
    # replace NaN/inf -> 0 or max finite
    if not np.any(np.isfinite(a)):
        a = np.zeros_like(a)
    else:
        maxf = np.nanmax(np.where(np.isfinite(a), a, -np.inf))
        a = np.nan_to_num(a, nan=0.0, posinf=maxf+1.0, neginf=0.0)
    # clip negative to 0 (prices cannot be negative)
    a = np.maximum(a, 0.0)
    return a

oof_global = sanitize(oof_global)
oof_strat  = sanitize(oof_strat)
test_global = sanitize(test_global)
test_strat  = sanitize(test_strat)

def build_meta(o_g, o_s):
    if o_g is None and o_s is None:
        raise SystemExit("No inputs for meta features")
    if o_g is None:
        o_g = np.zeros_like(o_s)
    if o_s is None:
        o_s = np.zeros_like(o_g)
    eps = 1e-6
    ratio = o_s / (o_g + eps)
    diff = o_s - o_g
    X = np.vstack([o_g, o_s, ratio, diff]).T
    return X

# build meta training features and target
X_meta = build_meta(oof_global, oof_strat)
y_target = np.log1p(np.maximum(y, 1e-8))

# cross-validated meta performance
alphas = [0.1, 1.0, 10.0, 50.0, 100.0]
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_meta = np.zeros(len(y))
for train_idx, val_idx in kf.split(X_meta):
    model = RidgeCV(alphas=alphas, cv=3)
    model.fit(X_meta[train_idx], y_target[train_idx])
    oof_meta[val_idx] = model.predict(X_meta[val_idx])

oof_pred = np.expm1(oof_meta)
den = (np.abs(oof_pred)+np.abs(y))/2
den[den==0]=1e-8
smape_meta = 100.0 * np.mean(np.abs(oof_pred-y)/den)
print("Stacked meta OOF SMAPE (CV on meta):", round(smape_meta,6))

# train final meta on all data and save
final_meta = RidgeCV(alphas=alphas, cv=3)
final_meta.fit(X_meta, y_target)
joblib.dump(final_meta, os.path.join(PREP, "meta_ridge_stack.pkl"))
print("Saved meta model to prepared/meta_ridge_stack.pkl")

# make test meta and predict
test_meta = build_meta(test_global, test_strat)
test_logpred = final_meta.predict(test_meta)
test_pred = np.expm1(test_logpred)
test_pred = np.nan_to_num(test_pred, nan=0.0)
test_pred = np.maximum(test_pred, 0.0)

# apply calibrator if exists
cal_path = os.path.join(PREP, "price_oof_calibrator.pkl")
if os.path.exists(cal_path):
    try:
        lr = joblib.load(cal_path)
        test_pred = np.expm1(lr.predict(np.log1p(np.maximum(test_pred,1e-8)).reshape(-1,1)))
        test_pred = np.nan_to_num(test_pred, nan=0.0)
        test_pred = np.maximum(test_pred, 0.0)
        print("Applied calibrator to stacked test preds.")
    except Exception as e:
        print("Calibrator exists but failed to apply:", e)

# save and write submission
np.save(os.path.join(PREP, "test_stack_meta_pred.npy"), test_pred)
test_csv = os.path.join(ROOT, "student_resource", "dataset", "test.csv")
test_df = pd.read_csv(test_csv)
if len(test_df) != len(test_pred):
    raise SystemExit(f"Row mismatch: test.csv {len(test_df)} vs preds {len(test_pred)}")
out = os.path.join(SUB, "submission_stack_meta_{}.csv".format(pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")))
test_df['price'] = test_pred
test_df.to_csv(out, index=False)
print("Wrote submission:", out)
