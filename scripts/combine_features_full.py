#!/usr/bin/env python3
import os, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")

# Tabular features
tab_train_path = os.path.join(PREP, "X_train_combined.npy")
tab_test_path  = os.path.join(PREP, "X_test_combined.npy")

# Image features
img_train_path = os.path.join(PREP, "X_img_train.npy")
img_test_path  = os.path.join(PREP, "X_img_test.npy")

# Load all
X_tab_train = np.load(tab_train_path)
X_tab_test  = np.load(tab_test_path)
X_img_train = np.load(img_train_path)
X_img_test  = np.load(img_test_path)

# Normalize image features
mu = X_img_train.mean(axis=0, keepdims=True)
sigma = X_img_train.std(axis=0, keepdims=True)
sigma[sigma == 0] = 1.0
X_img_train_n = (X_img_train - mu) / sigma
X_img_test_n  = (X_img_test  - mu) / sigma

# Combine
X_train_full = np.hstack([X_tab_train, X_img_train_n])
X_test_full  = np.hstack([X_tab_test,  X_img_test_n])

# Save
np.save(os.path.join(PREP, "X_train_full.npy"), X_train_full)
np.save(os.path.join(PREP, "X_test_full.npy"), X_test_full)
np.save(os.path.join(PREP, "X_img_norm_mu.npy"), mu)
np.save(os.path.join(PREP, "X_img_norm_sigma.npy"), sigma)

print("Saved full features")
print("X_train_full shape:", X_train_full.shape)
print("X_test_full shape:", X_test_full.shape)

