#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import joblib

# ------------------------
# Paths
# ------------------------
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
prepared_dir = os.path.join(ROOT, "prepared")
outputs_dir = os.path.join(ROOT, "outputs", "submissions")
os.makedirs(outputs_dir, exist_ok=True)

# ------------------------
# Model path (UPDATED)
# ------------------------
MODEL_PATH = os.path.join(prepared_dir, "lgb_model_last_fold_tfidf.pkl")

# Full test CSV (to match 75,000 rows)
TEST_CSV = os.path.join(ROOT, "student_resource", "dataset", "test.csv")

# ------------------------
# Load model
# ------------------------
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)

# ------------------------
# Load test features
# ------------------------
X_test_path = os.path.join(prepared_dir, "X_test_combined.npy")
X_test = np.load(X_test_path)
print("Loaded X_test_combined.npy shape:", X_test.shape)

# ------------------------
# Load trained model
# ------------------------
model = load_model(MODEL_PATH)
print(f"Loaded model from {MODEL_PATH}")

# ------------------------
# Predict
# ------------------------
y_test_pred = model.predict(
    X_test, num_iteration=getattr(model, "best_iteration", None)
)

# ------------------------
# Prepare submission
# ------------------------
test_df = pd.read_csv(TEST_CSV)
if len(test_df) != len(y_test_pred):
    raise ValueError(
        f"Row mismatch: test CSV has {len(test_df)} rows, predictions have {len(y_test_pred)} rows"
    )

test_df["price"] = y_test_pred
submission_file = os.path.join(
    outputs_dir, f"submission_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
)
test_df.to_csv(submission_file, index=False)
print(f"✅ Submission saved to {submission_file}")

