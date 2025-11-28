#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import joblib

# --- Paths ---
PREP = "prepared"
SAMPLE_TEST_CSV = "student_resource/dataset/sample_test.csv"
OUTPUT_CSV = "outputs/submissions/sample_submission_final.csv"

# --- Step 1: Load sample test ---
sample_test = pd.read_csv(SAMPLE_TEST_CSV)
sample_ids = sample_test["sample_id"].values
print("Sample test shape:", sample_test.shape)

# --- Step 2: Load sample test image features ---
sample_image_features = np.load(os.path.join(PREP, "sample_test_image_features.npy"))
print("Sample test image features shape:", sample_image_features.shape)

# --- Step 3: Load meta model and calibrator ---
meta_model_path = os.path.join(PREP, "meta_ridge_stack.pkl")
calibrator_path = os.path.join(PREP, "price_oof_calibrator.pkl")

meta_model = joblib.load(meta_model_path)
calibrator = joblib.load(calibrator_path)

# --- Step 4: Construct meta features for sample ---
# Assuming your meta model was trained with:
# [global_OOF, strat_OOF, log_ratio, diff]
# Here, we simulate global and strat OOF using image features
# Optionally, you could normalize/transform image features as done in training
# For simplicity, we just sum/average features as placeholder
oof_trans_sample = sample_image_features.mean(axis=1)  # simulate "global OOF"
oof_strat_sample = sample_image_features.max(axis=1)   # simulate "strat OOF"

# build meta features
X_meta_sample = np.vstack([
    oof_trans_sample,
    oof_strat_sample,
    np.log1p(oof_trans_sample + 1e-6) / np.log1p(oof_strat_sample + 1e-6),
    oof_strat_sample - oof_trans_sample
]).T

# --- Step 5: Predict using meta model ---
y_pred_sample = meta_model.predict(X_meta_sample)

# --- Step 6: Apply calibrator ---
y_pred_calibrated = np.expm1(calibrator.predict(np.log1p(y_pred_sample).reshape(-1, 1))).flatten()

# --- Step 7: Save submission ---
submission = pd.DataFrame({
    "sample_id": sample_ids,
    "predicted_price": y_pred_calibrated
})
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
submission.to_csv(OUTPUT_CSV, index=False)
print("Saved final sample submission to:", OUTPUT_CSV)
print(submission.head())

