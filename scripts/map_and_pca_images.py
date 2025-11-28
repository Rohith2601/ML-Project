#!/usr/bin/env python3
"""
scripts/map_and_pca_images.py

Placeholder image mapping & PCA:
- If images/ and embeddings/ exist, the real pipeline would load and PCA them.
- This placeholder creates zero arrays for:
  - prepared/X_train_img_pca128.npy
  - prepared/X_test_img_pca128.npy

They will have shapes (n_train, 128) and (n_test, 128) respectively.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "student_resource", "dataset")
PREP = os.path.join(ROOT, "prepared")
os.makedirs(PREP, exist_ok=True)

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
SAMPLE_TEST_CSV = os.path.join(DATA_DIR, "sample_test.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")

def nrows_of_csv(path):
    if not os.path.exists(path):
        return 0
    try:
        import pandas as pd
        return len(pd.read_csv(path))
    except Exception:
        return 0

def main():
    print("map_and_pca_images.py - start")
    n_train = nrows_of_csv(TRAIN_CSV)
    n_test = nrows_of_csv(SAMPLE_TEST_CSV) or nrows_of_csv(TEST_CSV)
    if n_train == 0:
        print("[WARN] train.csv not found - creating small placeholder sizes")
        n_train = 100
    if n_test == 0:
        n_test = max(10, n_train//10)

    X_train_img = np.zeros((n_train, 128), dtype=np.float32)
    X_test_img = np.zeros((n_test, 128), dtype=np.float32)

    np.save(os.path.join(PREP, "X_train_img_pca128.npy"), X_train_img)
    np.save(os.path.join(PREP, "X_test_img_pca128.npy"), X_test_img)
    print("Saved prepared/X_train_img_pca128.npy shape:", X_train_img.shape)
    print("Saved prepared/X_test_img_pca128.npy shape:", X_test_img.shape)
    print("map_and_pca_images.py - done")

if __name__ == "__main__":
    main()

