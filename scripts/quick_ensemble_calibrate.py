#!/usr/bin/env python3
"""
Quick ensemble + robust calibrator.

- Loads:
    prepared/test_price_str_full.npy    (stratified full-train test preds)  [optional]
    prepared/test_preds_transformed.npy (transformed test preds)           [optional]
    prepared/oof_price_strat.npy        (stratified OOF preds)             [optional]
    prepared/oof_preds_transformed.npy  (transformed OOF preds)            [optional]
    prepared/y_train.npy                (train targets)                    [required for calibration]

- Produces:
    prepared/test_ensemble_raw.npy
    prepared/test_ensemble_calibrated.npy   (if calibration runs)
    prepared/quick_ensemble_calibrator.pkl  (joblib)
    outputs/submissions/submission_ensemble_cal_YYYYMMDD_HHMMSS.csv

This script is defensive and will:
 - handle NaN/inf
 - clip negatives
 - fall back to HuberRegressor if LinearRegression fails
"""
import os, numpy as np, pandas as pd, joblib, sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs", "submissions")
os.makedirs(OUT, exist_ok=True)

# weights for simple ensemble (tune if desired)
W_STRAT = 0.6
W_TRANS = 0.4

# helper loader
def load_arr(path):
    if os.path.exists(path):
        a = np.load(path).astype(float).flatten()
        return a
    return None

# load test preds
strat_test = load_arr(os.path.join(PREP, "test_price_str_full.npy"))
trans_test = load_arr(os.path.join(PREP, "test_preds_transformed.npy"))

if strat_test is None and trans_test is None:
    raise SystemExit("No test predictions found (prepared/test_price_str_full.npy or prepared/test_preds_transformed.npy).")

# choose length and align
length = None
if strat_test is not None:
    length = strat_test.shape[0]
elif trans_test is not None:
    length = trans_test.shape[0]

if strat_test is None:
    strat_test = np.zeros(length, dtype=float)
if trans_test is None:
    trans_test = np.zeros(length, dtype=float)

# build ensemble
ensemble_test = W_STRAT * strat_test + W_TRANS * trans_test
# safe clean -> replace inf/nan, clip to small positive
ensemble_test = np.nan_to_num(ensemble_test, nan=0.0, posinf=0.0, neginf=0.0)
ensemble_test = np.maximum(ensemble_test, 1e-6)  # avoid zeros for log1p

# save raw ensemble
np.save(os.path.join(PREP, "test_ensemble_raw.npy"), ensemble_test)
print("Saved raw ensemble to prepared/test_ensemble_raw.npy")

# try to calibrate using OOFs and y_train
oof_strat = load_arr(os.path.join(PREP, "oof_price_strat.npy"))
oof_trans = load_arr(os.path.join(PREP, "oof_preds_transformed.npy"))
y_train = load_arr(os.path.join(PREP, "y_train.npy"))

calibrator = None
calibrated_test = None

if y_train is not None and (oof_strat is not None or oof_trans is not None):
    # align OOFs
    length_oof = None
    if oof_strat is not None:
        length_oof = oof_strat.shape[0]
    elif oof_trans is not None:
        length_oof = oof_trans.shape[0]

    if length_oof != len(y_train):
        print("Warning: y_train length and OOF length mismatch; skipping calibration.")
    else:
        if oof_strat is None:
            oof_strat = np.zeros(length_oof)
        if oof_trans is None:
            oof_trans = np.zeros(length_oof)

        oof_ens = W_STRAT * oof_strat + W_TRANS * oof_trans
        # sanitize: replace nan/inf -> 0, clip to small positive
        oof_ens = np.nan_to_num(oof_ens, nan=0.0, posinf=0.0, neginf=0.0)
        oof_ens = np.maximum(oof_ens, 1e-6)

        # mask finite and positive
        mask = np.isfinite(oof_ens) & np.isfinite(y_train) & (oof_ens > 0)
        if mask.sum() < 100:
            print(f"Warning: only {mask.sum()} valid rows for calibration; skipping calibration.")
        else:
            # prepare calibration training data (log1p space)
            X_cal = np.log1p(oof_ens[mask]).reshape(-1,1)
            y_cal = np.log1p(y_train[mask])
            # try linear regression first; fallback to robust Huber
            try:
                from sklearn.linear_model import LinearRegression
                lr = LinearRegression()
                lr.fit(X_cal, y_cal)
                calibrator = lr
                print("Fitted LinearRegression calibrator.")
            except Exception as e_lin:
                print("LinearRegression failed:", e_lin, " -> fallback to HuberRegressor")
                try:
                    from sklearn.linear_model import HuberRegressor
                    hub = HuberRegressor()
                    hub.fit(X_cal, y_cal)
                    calibrator = hub
                    print("Fitted HuberRegressor calibrator.")
                except Exception as e_hub:
                    print("Fallback calibrator also failed:", e_hub)
                    calibrator = None

            # apply calibrator if available
            if calibrator is not None:
                # safe log transform for test
                ensemble_test_safe = np.nan_to_num(ensemble_test, nan=1e-6, posinf=1e6, neginf=1e-6)
                ensemble_test_safe = np.maximum(ensemble_test_safe, 1e-6)
                X_test_cal = np.log1p(ensemble_test_safe).reshape(-1,1)
                y_test_log_pred = calibrator.predict(X_test_cal)
                # inverse
                calibrated_test = np.expm1(y_test_log_pred)
                # sanitize final predictions
                calibrated_test = np.nan_to_num(calibrated_test, nan=1e-6, posinf=1e9, neginf=1e-6)
                calibrated_test = np.maximum(calibrated_test, 0.01)
                # save calibrator and calibrated preds
                joblib.dump(calibrator, os.path.join(PREP, "quick_ens_calibrator.pkl"))
                np.save(os.path.join(PREP, "test_ensemble_calibrated.npy"), calibrated_test)
                print("Saved calibrator and calibrated preds.")
else:
    print("Cannot calibrate: missing y_train or OOF preds. Skipping calibration step.")

# choose final preds: calibrated if available else raw ensemble
final_preds = calibrated_test if calibrated_test is not None else ensemble_test
# save final as prepared/test_ensemble_final.npy
np.save(os.path.join(PREP, "test_ensemble_final.npy"), final_preds)
print("Saved final preds to prepared/test_ensemble_final.npy")

# write submission (use full test CSV sample ids if available)
full_test_csv = os.path.join(ROOT, "student_resource", "dataset", "test.csv")
sample_test_csv = os.path.join(ROOT, "student_resource", "dataset", "sample_test.csv")
if os.path.exists(full_test_csv):
    ids = pd.read_csv(full_test_csv)["sample_id"].values
else:
    ids = pd.read_csv(sample_test_csv)["sample_id"].values

m = min(len(ids), len(final_preds))
if len(ids) != len(final_preds):
    print("Warning: length mismatch ids vs preds; truncating to", m)

out_df = pd.DataFrame({"sample_id": ids[:m], "price": final_preds[:m]})
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = os.path.join(OUT, f"submission_ensemble_cal_{ts}.csv")
out_df.to_csv(out_path, index=False)
print("Saved submission:", out_path)

# quick evaluation if sample_out is available
sample_out_csv = os.path.join(ROOT, "student_resource", "dataset", "sample_test_out.csv")
if os.path.exists(sample_out_csv):
    sample_out = pd.read_csv(sample_out_csv)
    y_true = sample_out["price"].values.astype(float)
    p_eval = final_preds[:len(y_true)]
    denom = (np.abs(y_true) + np.abs(p_eval)) / 2
    denom[denom == 0] = 1e-8
    smape = 100.0 * np.mean(np.abs(p_eval - y_true) / denom)
    print("SMAPE on sample_test:", smape)
else:
    print("sample_test_out.csv not found; cannot compute sample SMAPE.")

