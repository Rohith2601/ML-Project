#!/usr/bin/env python3
import os, joblib, numpy as np
from lightgbm import LGBMRegressor

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")

X = np.load(os.path.join(PREP, "X_train_full.npy"))
X_test = np.load(os.path.join(PREP, "X_test_full.npy"))
y = np.load(os.path.join(PREP, "y_train.npy"))

q2 = np.quantile(y, 0.67)
mask2 = y > q2

X_b2 = X[mask2]
y_b2 = np.log1p(y[mask2])

model_b2 = LGBMRegressor(
    n_estimators=1500, learning_rate=0.03, num_leaves=127,
    min_child_samples=10, reg_lambda=1.0, reg_alpha=0.01, random_state=42, n_jobs=-1
)
model_b2.fit(X_b2, y_b2)
joblib.dump(model_b2, os.path.join(PREP, "price_model_bin2_full_retrained_log.pkl"))

pred_b2_test_log = model_b2.predict(X_test)
pred_b2_test = np.expm1(pred_b2_test_log)
np.save(os.path.join(PREP, "test_bin2_repred.npy"), pred_b2_test)

print("Bin2 retrain complete. Saved model and test predictions.")

