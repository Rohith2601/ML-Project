#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import joblib

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")
SAMPLE = os.path.join(ROOT, "student_resource/dataset")
OUT = os.path.join(ROOT, "outputs/submissions")
os.makedirs(OUT, exist_ok=True)

# -------------------------------
# 1. Load sample test CSV
# -------------------------------
sample_test = pd.read_csv(os.path.join(SAMPLE, "sample_test.csv"))

if "id" in sample_test.columns:
    ids = sample_test["id"].values
elif "row_id" in sample_test.columns:
    ids = sample_test["row_id"].values
else:
    # fallback: just use range
    ids = np.arange(len(sample_test))


# -------------------------------
# 2. Load image features
# -------------------------------
# Use the pre-extracted features for sample_test
# We'll assume they are in the same order / need mapping if not
sample_image_features = np.load(os.path.join(PREP, "test_image_features.npy"))  # shape: (75000,1280)
# If sample_test is smaller, just slice for demo
sample_size = len(sample_test)
sample_features = sample_image_features[:sample_size]

# -------------------------------
# 3. Load stacked meta model
# -------------------------------
meta_model = joblib.load(os.path.join(PREP, "meta_ridge_stack.pkl"))

# Load any additional OOF-style predictions if needed
oof_trans = np.load(os.path.join(PREP, "test_preds_transformed.npy"))
oof_strat = np.load(os.path.join(PREP, "test_price_str_full.npy"))

# Build meta features (same as stacking)
eps = 1e-6
X_meta = np.vstack([
    oof_trans[:sample_size],
    oof_strat[:sample_size],
    np.log1p(oof_trans[:sample_size]+eps)/np.log1p(oof_strat[:sample_size]+eps),
    oof_strat[:sample_size] - oof_trans[:sample_size],
]).T

# -------------------------------
# 4. Make predictions
# -------------------------------
preds = meta_model.predict(X_meta)

# -------------------------------
# 5. Apply calibrator
# -------------------------------
calibrator = joblib.load(os.path.join(PREP, "price_oof_calibrator.pkl"))
preds_calibrated = np.expm1(calibrator.predict(np.log1p(preds).reshape(-1,1)))

# -------------------------------
# 6. Save submission
# -------------------------------
submission = pd.DataFrame({
    "id": ids,
    "price": preds_calibrated
})
submission_file = os.path.join(OUT, "sample_test_submission.csv")
submission.to_csv(submission_file, index=False)
print(f"Sample test predictions saved to {submission_file}")

