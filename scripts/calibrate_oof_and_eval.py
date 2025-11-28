#!/usr/bin/env python3
import os, joblib, numpy as np
from sklearn.linear_model import LinearRegression
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")

# choose OOF source (prefer stratified)
if os.path.exists(os.path.join(PREP, "oof_price_strat.npy")):
    oof = np.load(os.path.join(PREP, "oof_price_strat.npy"))
elif os.path.exists(os.path.join(PREP, "oof_preds_transformed.npy")):
    oof = np.load(os.path.join(PREP, "oof_preds_transformed.npy"))
else:
    raise SystemExit("No OOF preds found to calibrate.")

y = np.load(os.path.join(PREP, "y_train.npy"))

# SANITIZE oof: replace NaN, inf and clip to small positive value
oof_clean = np.array(oof, dtype=np.float64)
# replace inf/nan
oof_clean = np.nan_to_num(oof_clean, nan=0.0, posinf=np.nanmax(np.where(np.isfinite(oof_clean), oof_clean, -np.inf))+1.0, neginf=0.0)
# if all values are identical or zero, add tiny jitter to avoid log1p issues
eps = 1e-8
oof_clean = np.where(np.isfinite(oof_clean), oof_clean, 0.0)
# Clip negative values to a tiny positive number (prices cannot be negative)
oof_clean = np.maximum(oof_clean, eps)

# Prepare inputs for regression
X = np.log1p(oof_clean).reshape(-1,1)
ylog = np.log1p(np.maximum(y, eps))  # also guard y

# Fit linear regressor
lr = LinearRegression()
lr.fit(X, ylog)
joblib.dump(lr, os.path.join(PREP, "price_oof_calibrator.pkl"))
coef = float(lr.coef_[0]); intercept=float(lr.intercept_)
print("Calibrator coef, intercept:", coef, intercept)

# Apply to oof and compute SMAPE
oof_cal = np.expm1(lr.predict(np.log1p(oof_clean).reshape(-1,1)))
# ensure no negative/NaN after transform
oof_cal = np.nan_to_num(oof_cal, nan=0.0, posinf=np.max(oof_cal[np.isfinite(oof_cal)]) if np.any(np.isfinite(oof_cal)) else 0.0, neginf=0.0)
oof_cal = np.maximum(oof_cal, 0.0)

def smape_vec(a,b):
    den = (np.abs(a)+np.abs(b))/2
    den[den==0] = 1e-8
    return 100.0 * np.mean(np.abs(a-b)/den)

smape_old = smape_vec(oof_clean, y)
smape_cal = smape_vec(oof_cal, y)
print("Old OOF SMAPE (on sanitized OOF):", round(smape_old,6))
print("Calibrated OOF SMAPE:", round(smape_cal,6))

# save calibrated OOF and cleaned OOF
np.save(os.path.join(PREP, "oof_price_str_sanitized.npy"), oof_clean)
np.save(os.path.join(PREP, "oof_price_str_calibrated.npy"), oof_cal)
print("Saved sanitized and calibrated OOF to prepared/")
