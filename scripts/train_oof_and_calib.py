#!/usr/bin/env python3
import os
import numpy as np
import lightgbm as lgb
import joblib
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
prepared_dir = os.path.join(ROOT, "prepared")
os.makedirs(prepared_dir, exist_ok=True)

# Load features
X_train = np.load(os.path.join(prepared_dir, "X_train_combined.npy"))
X_test  = np.load(os.path.join(prepared_dir, "X_test_combined.npy"))
y_train = np.load(os.path.join(prepared_dir, "y_train.npy"))

print("Shapes:")
print("X_train:", X_train.shape, "X_test:", X_test.shape, "y_train:", y_train.shape)

# K-Fold setup
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Arrays to store predictions
oof_preds = np.zeros(X_train.shape[0])
test_preds = np.zeros(X_test.shape[0])

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"Training fold {fold+1}/{n_splits}...")
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data   = lgb.Dataset(X_val, label=y_val, reference=train_data)

    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'verbosity': -1,
        'seed': 42
    }

    model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            callbacks=[
                    lgb.early_stopping(stopping_rounds=50),
                    lgb.log_evaluation(period=50)
                ]
    )
    # OOF predictions
    oof_preds[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)

    # Test predictions (average across folds)
    test_preds += model.predict(X_test, num_iteration=model.best_iteration) / n_splits

# Save predictions and model
np.save(os.path.join(prepared_dir, "oof_preds.npy"), oof_preds)
np.save(os.path.join(prepared_dir, "test_preds.npy"), test_preds)
joblib.dump(model, os.path.join(prepared_dir, "lgb_model_last_fold.pkl"))

# Compute RMSE on OOF
rmse = np.sqrt(np.mean((oof_preds - y_train)**2))
print("OOF RMSE:", rmse)
print("Training complete. Predictions and model saved in prepared/")
