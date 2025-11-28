# scripts/combine_features.py
#!/usr/bin/env python3
import os, numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")

X_tab_train = np.load(os.path.join(PREP, "X_train_combined.npy"))
X_tab_test  = np.load(os.path.join(PREP, "X_test_combined.npy"))

X_img_train = np.load(os.path.join(PREP, "X_img_train.npy"))
X_img_test  = np.load(os.path.join(PREP, "X_img_test.npy"))

# Combine horizontally
X_train_full = np.hstack([X_tab_train, X_img_train])
X_test_full  = np.hstack([X_tab_test, X_img_test])

np.save(os.path.join(PREP, "X_train_full.npy"), X_train_full)
np.save(os.path.join(PREP, "X_test_full.npy"), X_test_full)

print("Combined features saved:")
print("X_train_full:", X_train_full.shape)
print("X_test_full:", X_test_full.shape)

