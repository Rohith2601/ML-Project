#!/usr/bin/env python3
"""
Fast TF-IDF + TruncatedSVD text features and append to existing combined features.

Outputs:
 - prepared/X_train_tfidf.npy
 - prepared/X_test_tfidf.npy
 - prepared/X_train_combined_backup.npy (backup)
 - prepared/X_test_combined_backup.npy (backup)
 - prepared/X_train_combined.npy (OVERWRITTEN: old combined + tfidf_svd)
 - prepared/X_test_combined.npy
"""
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
DATA_DIR = os.path.join(ROOT, "student_resource", "dataset")
PREP = os.path.join(ROOT, "prepared")
os.makedirs(PREP, exist_ok=True)

# config - tune these for speed / quality
MAX_FEATURES = 20000   # smaller -> faster
N_COMPONENTS = 200     # SVD reduced dims
NGRAM = (1,2)          # 1-2 grams

def read_texts(path):
    df = pd.read_csv(path)
    if 'catalog_content' in df.columns:
        return df['catalog_content'].fillna('').astype(str).tolist()
    # fallback: pick first object column
    for c in df.columns:
        if df[c].dtype == object:
            return df[c].fillna('').astype(str).tolist()
    return [''] * len(df)

def main():
    print("TF-IDF -> SVD config:", MAX_FEATURES, N_COMPONENTS, NGRAM)
    train_texts = read_texts(os.path.join(DATA_DIR, "train.csv"))
    test_texts  = read_texts(os.path.join(DATA_DIR, "test.csv"))
    print("Train texts:", len(train_texts), "Test texts:", len(test_texts))

    tfidf = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM, min_df=2, max_df=0.95, dtype=np.float32)
    print("Fitting TF-IDF...")
    tfidf.fit(train_texts)

    X_train_tfidf = tfidf.transform(train_texts)
    X_test_tfidf  = tfidf.transform(test_texts)
    print("TF-IDF shapes:", X_train_tfidf.shape, X_test_tfidf.shape)

    print("Running TruncatedSVD...")
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_test_svd  = svd.transform(X_test_tfidf)

    # optional scaling (keeps values numerically stable)
    scaler = StandardScaler(with_mean=False)
    X_train_svd = scaler.fit_transform(X_train_svd)
    X_test_svd  = scaler.transform(X_test_svd)

    np.save(os.path.join(PREP, "X_train_tfidf.npy"), X_train_svd.astype(np.float32))
    np.save(os.path.join(PREP, "X_test_tfidf.npy"),  X_test_svd.astype(np.float32))
    print("Saved TF-IDF+SVD arrays:", os.path.join(PREP, "X_train_tfidf.npy"))

    # append these to existing combined files (backup first)
    train_comb_fn = os.path.join(PREP, "X_train_combined.npy")
    test_comb_fn  = os.path.join(PREP, "X_test_combined.npy")

    if not os.path.exists(train_comb_fn) or not os.path.exists(test_comb_fn):
        raise FileNotFoundError("Combined feature files missing. Run feature prep first or ensure prepared/X_train_combined.npy exists.")

    # load existing
    X_train_comb = np.load(train_comb_fn)
    X_test_comb  = np.load(test_comb_fn)

    # backup
    np.save(os.path.join(PREP, "X_train_combined_backup.npy"), X_train_comb)
    np.save(os.path.join(PREP, "X_test_combined_backup.npy"), X_test_comb)

    # hstack (append features)
    X_train_new = np.hstack([X_train_comb, X_train_svd.astype(np.float32)])
    X_test_new  = np.hstack([X_test_comb,  X_test_svd.astype(np.float32)])

    np.save(train_comb_fn, X_train_new)
    np.save(test_comb_fn,  X_test_new)
    print("Appended TF-IDF features. New shapes:", X_train_new.shape, X_test_new.shape)
    print("Backups stored in prepared/*_backup.npy")

if __name__ == "__main__":
    main()
