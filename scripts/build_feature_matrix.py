#!/usr/bin/env python3
"""
scripts/build_feature_matrix.py
Combine prepared basic features + image embeddings + extra if present into X_train_combined.npy and X_test_combined.npy
"""
import os, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP_DIR = os.path.join(ROOT, "prepared")
os.makedirs(PREP_DIR, exist_ok=True)

def load_or_zeros(fn, nrows=None, dim=None):
    if os.path.exists(fn):
        return np.load(fn)
    else:
        if nrows is None or dim is None:
            raise ValueError("nrows and dim required for zeros fallback")
        return np.zeros((nrows, dim), dtype=np.float32)

def main():
    # minimal required prepared files
    x_train_basic_fn = os.path.join(PREP_DIR, "X_train_basic.npy")
    x_test_basic_fn  = os.path.join(PREP_DIR, "X_test_basic.npy")
    y_train_fn       = os.path.join(PREP_DIR, "y_train.npy")
    if not (os.path.exists(x_train_basic_fn) and os.path.exists(x_test_basic_fn) and os.path.exists(y_train_fn)):
        raise FileNotFoundError("Basic prepared files missing: run scripts/1_prepare_features.py first")
    X_train_basic = np.load(x_train_basic_fn)
    X_test_basic  = np.load(x_test_basic_fn)
    y_train = np.load(y_train_fn)
    n_train = X_train_basic.shape[0]
    n_test = X_test_basic.shape[0]
    # image embeddings
    x_train_img_fn = os.path.join(PREP_DIR, "X_train_img_pca128.npy")
    x_test_img_fn  = os.path.join(PREP_DIR, "X_test_img_pca128.npy")
    X_train_img = load_or_zeros(x_train_img_fn, nrows=n_train, dim=128)
    X_test_img  = load_or_zeros(x_test_img_fn, nrows=n_test, dim=128)
    # optional extra engineered features
    x_train_extra_fn = os.path.join(PREP_DIR, "X_train_extra_enh.npy")
    x_test_extra_fn  = os.path.join(PREP_DIR, "X_test_extra_enh.npy")
    if os.path.exists(x_train_extra_fn):
        X_train_extra = np.load(x_train_extra_fn)
        X_test_extra  = np.load(x_test_extra_fn)
    else:
        X_train_extra = np.zeros((n_train,0), dtype=np.float32)
        X_test_extra  = np.zeros((n_test,0), dtype=np.float32)
    # combine horizontally
    X_train_combined = np.hstack([X_train_basic, X_train_img, X_train_extra])
    X_test_combined  = np.hstack([X_test_basic,  X_test_img,  X_test_extra])
    out_train = os.path.join(PREP_DIR, "X_train_combined.npy")
    out_test  = os.path.join(PREP_DIR, "X_test_combined.npy")
    np.save(out_train, X_train_combined)
    np.save(out_test, X_test_combined)
    print("Wrote combined features:", out_train, out_test)
    print("Shapes:", X_train_combined.shape, X_test_combined.shape, "y_train shape:", y_train.shape)

if __name__ == "__main__":
    main()
