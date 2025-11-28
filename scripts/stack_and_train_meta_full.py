#!/usr/bin/env python3
import os, joblib, numpy as np
from sklearn.linear_model import RidgeCV

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# Load OOF preds
oof_trans = np.load(os.path.join(PREP, "oof_preds_transformed_full.npy"))
oof_strat = np.load(os.path.join(PREP, "oof_price_strat.npy")) if os.path.exists(os.path.join(PREP, "oof_price_strat.npy")) else oof_trans

# Test preds
test_trans = np.load(os.path.join(PREP, "test_preds_transformed_full.npy"))
test_strat  = np.load(os.path.join(PREP, "test_price_str_full.npy")) if os.path.exists(os.path.join(PREP, "test_price_str_full.npy")) else test_trans
test_bin2   = np.load(os.path.join(PREP, "test_bin2_repred.npy")) if os.path.exists(os.path.join(PREP, "test_bin2_repred.npy")) else np.zeros_like(test_trans)

# Safe log and ratio (avoid NaNs)
eps = 1e-6
oof_trans_safe = np.maximum(oof_trans, 0.0)
oof_strat_safe = np.maximum(oof_strat, 0.0)
test_trans_safe = np.maximum(test_trans, 0.0)
test_strat_safe = np.maximum(test_strat, 0.0)

# Build meta features
X_meta = np.vstack([
    oof_trans_safe,
    oof_strat_safe,
    np.log1p(oof_trans_safe + eps) / np.log1p(oof_strat_safe + eps),
    oof_strat_safe - oof_trans_safe
]).T

X_test_meta = np.vstack([
    test_trans_safe,
    test_strat_safe,
    np.log1p(test_trans_safe + eps) / np.log1p(test_strat_safe + eps),
    test_strat_safe - test_trans_safe
]).T

# Replace any remaining NaN/inf
X_meta = np.nan_to_num(X_meta, nan=0.0, posinf=0.0, neginf=0.0)
X_test_meta = np.nan_to_num(X_test_meta, nan=0.0, posinf=0.0, neginf=0.0)

# Fit Ridge meta
alphas = [0.1, 1.0, 10.0]
ridge = RidgeCV(alphas=alphas, cv=5)
ridge.fit(X_meta, np.load(os.path.join(PREP, "y_train.npy")))
joblib.dump(ridge, os.path.join(PREP, "meta_ridge_stack_full.pkl"))

# Apply to test
meta_pred = ridge.predict(X_test_meta)
# Blend bin2
meta_pred = 0.8*meta_pred + 0.2*test_bin2
np.save(os.path.join(OUT, "submission_stack_meta_full.npy"), meta_pred)

print("Meta model trained, blended with bin2, saved submission_stack_meta_full.npy")

