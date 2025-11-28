#!/usr/bin/env python3
"""
Predict final submission using available model outputs in prepared/.
Priority for test preds:
 1) prepared/test_ensemble_final.npy
 2) prepared/test_ensemble_final.npy (alternate names)
 3) prepared/test_price_str_full_calibrated.npy
 4) prepared/test_ensemble_final.npy
 5) prepared/test_preds_transformed.npy + prepared/test_price_str_full.npy via meta model prepared/meta_ridge_stack.pkl
 6) prepared/test_price_str_full.npy
 7) prepared/test_preds_transformed.npy
Fallback: average available preds.

Also compute OOF SMAPE/RMSE on training using available OOF sources (preferred order):
 - prepared/oof_price_str_calibrated.npy
 - prepared/oof_price_strat.npy
 - prepared/oof_preds_transformed.npy

Saves:
 - prepared/test_final_preds.npy
 - outputs/submissions/submission_final_YYYYMMDD_HHMMSS.csv
 - outputs/final_metrics_YYYYMMDD_HHMMSS.json
"""
import os, sys, json, joblib, math, time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
SUB = os.path.join(OUT, "submissions")
os.makedirs(SUB, exist_ok=True)
os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    # avoid divide by zero
    denom[denom == 0] = 1e-8
    return 100.0 * np.mean(np.abs(y_pred - y_true) / denom)

def load_if_exists(path):
    if os.path.exists(path):
        try:
            a = np.load(path)
            print(f"Loaded {path} shape: {a.shape}")
            return a
        except Exception as e:
            print(f"Failed to load {path}: {e}")
    return None

def safe_nonneg(a):
    # ensure non-negative and finite
    a = np.array(a, dtype=float)
    a[np.isnan(a)] = 0.0
    a[np.isinf(a)] = 0.0
    a[a < 0] = 0.0
    return a

# ------------- gather candidate test preds -------------
candidates = {}
# prioritized single-file ensemble
candidates['ensemble_final'] = load_if_exists(os.path.join(PREP, "test_ensemble_final.npy"))
candidates['ensemble_alt']   = load_if_exists(os.path.join(PREP, "test_ensemble.npy"))
candidates['test_price_str_full_cal'] = load_if_exists(os.path.join(PREP, "test_price_str_full_calibrated.npy"))
candidates['test_price_str_full'] = load_if_exists(os.path.join(PREP, "test_price_str_full.npy"))
candidates['test_preds_transformed'] = load_if_exists(os.path.join(PREP, "test_preds_transformed.npy"))
candidates['test_price_str_full_alt'] = load_if_exists(os.path.join(PREP, "test_price_str_full.npy"))  # same fallback

# remove None entries
candidates = {k:v for k,v in candidates.items() if v is not None}
print("Available candidate test preds:", list(candidates.keys()))

# If meta model exists, try meta prediction using two sources
meta_model_path = os.path.join(PREP, "meta_ridge_stack.pkl")
meta_pred = None
if os.path.exists(meta_model_path):
    print("Meta model found:", meta_model_path)
    try:
        meta = joblib.load(meta_model_path)
        # need g = test_preds_transformed and s = test_price_str_full
        g = load_if_exists(os.path.join(PREP, "test_preds_transformed.npy"))
        s = load_if_exists(os.path.join(PREP, "test_price_str_full.npy"))
        if (g is not None) and (s is not None) and g.shape[0] == s.shape[0]:
            eps = 1e-6
            ratio = np.log1p(g + eps) / np.log1p(s + eps)
            diff = s - g
            X_meta = np.vstack([g, s, ratio, diff]).T
            # replace inf/nan
            X_meta = np.nan_to_num(X_meta, nan=0.0, posinf=0.0, neginf=0.0)
            raw_meta = meta.predict(X_meta)
            # meta trained on log1p(y) in some flows — check if calibrator present to invert; 
            # attempt: if raw_meta median > 20 assume it's already price; else likely log1p -> invert via expm1
            if np.median(raw_meta) < 10:  # heuristic: small values -> log1p
                meta_pred = np.expm1(raw_meta)
            else:
                # likely already in price space
                meta_pred = raw_meta
            candidates['meta_model'] = meta_pred
            print("Meta model produced preds shape", meta_pred.shape)
        else:
            print("Meta model present but required g/s arrays missing or mismatched shapes.")
    except Exception as e:
        print("Failed to load/use meta model:", e)

# If we still have no candidates, error out
if len(candidates) == 0:
    print("No test predictions found in prepared/. Searching for any other reasonable files...")
    # attempt to load any npy starting with test_ in prepared
    for f in os.listdir(PREP) if os.path.exists(PREP) else []:
        if f.startswith("test") and f.endswith(".npy"):
            p = os.path.join(PREP, f)
            try:
                arr = np.load(p)
                candidates[f] = arr
                print("Loaded candidate from", p, arr.shape)
            except Exception:
                pass
    if len(candidates) == 0:
        raise SystemExit("No test preds found in prepared/. You need to run training/predict steps first.")

# prefer ensemble_final if present
if 'ensemble_final' in candidates:
    final_test_preds = candidates['ensemble_final']
    print("Using candidate: ensemble_final")
else:
    # if several available, take average of the top few (prefer strat and transformed)
    # pick up to three best candidates in priority order
    priority = [
        'meta_model',
        'test_price_str_full_cal',
        'test_price_str_full',
        'test_preds_transformed',
        'ensemble_alt'
    ]
    picked = []
    for k in priority:
        if k in candidates:
            picked.append(candidates[k])
        if len(picked) >= 2:
            break
    if len(picked) == 0:
        # fallback: take any candidate
        final_test_preds = list(candidates.values())[0]
        print("Fallback: using single available candidate")
    else:
        # average them
        stacked = np.vstack(picked)
        final_test_preds = np.nanmean(stacked, axis=0)
        print("Averaged predicted from priority keys:", [k for k in priority if k in candidates][:len(picked)])

# ensure shape and non-negativity
final_test_preds = safe_nonneg(final_test_preds)
print("Final test preds shape:", final_test_preds.shape)

# apply calibrator if available and not already calibrated
calib_path = os.path.join(PREP, "price_oof_calibrator.pkl")
if os.path.exists(calib_path):
    try:
        calibrator = joblib.load(calib_path)
        print("Loaded calibrator:", calib_path)
        # calibrator probably maps log1p(oof) -> log1p(y); original scripts used LinearRegression on log1p
        # We will try applying calibrator in log space:
        x = np.log1p(final_test_preds).reshape(-1,1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        pred_cal_log = calibrator.predict(x)
        pred_cal = np.expm1(pred_cal_log)
        pred_cal = safe_nonneg(pred_cal)
        # if calibrator makes values extremely small or nan, skip and keep original
        if np.all(np.isfinite(pred_cal)):
            print("Applied calibrator to test preds.")
            final_test_preds = pred_cal
    except Exception as e:
        print("Calibrator load/apply failed:", e)

# save final test preds
np.save(os.path.join(PREP, "test_final_preds.npy"), final_test_preds)
print("Saved prepared/test_final_preds.npy")

# Build submission CSV using sample_id (or sample_id column) from dataset/test.csv
test_csv = os.path.join(ROOT, "student_resource", "dataset", "test.csv")
if not os.path.exists(test_csv):
    # try sample_test as fallback
    test_csv = os.path.join(ROOT, "student_resource", "dataset", "sample_test.csv")
    print("test.csv not found; using sample_test.csv as fallback.")
df_test = pd.read_csv(test_csv)
# Try to find a sample id column; many of your files use 'sample_id'
if 'sample_id' in df_test.columns:
    id_col = 'sample_id'
elif 'id' in df_test.columns:
    id_col = 'id'
elif 'sampleId' in df_test.columns:
    id_col = 'sampleId'
else:
    # use first column as id
    id_col = df_test.columns[0]
    print("Using first CSV column as id:", id_col)

if len(final_test_preds) != len(df_test):
    print("Mismatch: test csv rows:", len(df_test), "preds rows:", len(final_test_preds))
    # If preds > test rows, truncate; if preds < test rows, pad with zeros
    n_test = len(df_test)
    if len(final_test_preds) > n_test:
        final_test_preds = final_test_preds[:n_test]
        print("Truncated preds to match test rows.")
    else:
        pad = np.zeros(n_test - len(final_test_preds), dtype=float)
        final_test_preds = np.concatenate([final_test_preds, pad])
        print("Padded preds with zeros to match test rows.")

# construct submission
submission_df = pd.DataFrame({id_col: df_test[id_col].values, 'price': final_test_preds})
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
submission_file = os.path.join(SUB, f"submission_final_{timestamp}.csv")
submission_df.to_csv(submission_file, index=False)
print("Wrote submission to:", submission_file)

# --------------- compute OOF metrics on train ---------------
# prefer calibrated OOF if present
oof_sources = [
    os.path.join(PREP, "oof_price_str_calibrated.npy"),
    os.path.join(PREP, "oof_price_str.npy"),
    os.path.join(PREP, "oof_preds_transformed.npy"),
    os.path.join(PREP, "oof_preds_transformed_alt.npy"),
    os.path.join(PREP, "oof_preds.npy")
]
oof = None
for p in oof_sources:
    if os.path.exists(p):
        try:
            oof = np.load(p)
            print("Using OOF from:", p, "shape:", oof.shape)
            break
        except Exception as e:
            print("Failed to load OOF from", p, e)
if oof is None:
    print("No OOF preds found in prepared/; cannot compute train SMAPE.")
    metrics = {"oof_exists": False}
else:
    y_train_path = os.path.join(PREP, "y_train.npy")
    if os.path.exists(y_train_path):
        y = np.load(y_train_path)
        oof = safe_nonneg(oof)
        if len(oof) != len(y):
            print("OOF length mismatch with y_train:", len(oof), len(y))
            # try to truncate/pad as needed (but warn)
            n = len(y)
            if len(oof) > n:
                oof = oof[:n]
            else:
                oof = np.concatenate([oof, np.zeros(n - len(oof))])
        oof_rmse = float(math.sqrt(mean_squared_error(y, oof)))
        oof_smape = float(smape(y, oof))
        print(f"OOF RMSE: {oof_rmse:.6f}   OOF SMAPE: {oof_smape:.6f}  mean_true: {float(y.mean()):.6f}, mean_pred: {float(oof.mean()):.6f}")
        metrics = {
            "oof_exists": True,
            "oof_rmse": oof_rmse,
            "oof_smape": oof_smape,
            "oof_mean_true": float(y.mean()),
            "oof_mean_pred": float(oof.mean())
        }
    else:
        print("y_train.npy not found in prepared/. Cannot compute OOF metrics.")
        metrics = {"oof_exists": False}

# Also compute a quick "self-check" predicted test stats
metrics.update({
    "test_pred_mean": float(np.mean(final_test_preds)),
    "test_pred_median": float(np.median(final_test_preds)),
    "test_pred_min": float(np.min(final_test_preds)),
    "test_pred_max": float(np.max(final_test_preds)),
    "submission_file": submission_file,
    "saved_test_final_preds": os.path.join(PREP, "test_final_preds.npy"),
    "timestamp": timestamp
})

# write metrics json
metrics_file = os.path.join(OUT, f"final_metrics_{timestamp}.json")
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=2)
print("Wrote metrics to:", metrics_file)

print("DONE.")

