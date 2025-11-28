#!/usr/bin/env python3
import numpy as np
import pandas as pd
import os

# Root of the repo
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
prepared_dir = os.path.join(ROOT, "prepared")
os.makedirs(prepared_dir, exist_ok=True)

# Load train and test CSVs
train_csv = os.path.join(ROOT, "student_resource/dataset/train.csv")
test_csv  = os.path.join(ROOT, "student_resource/dataset/test.csv")

train = pd.read_csv(train_csv)
test  = pd.read_csv(test_csv)

# Minimal "basic" features: catalog_content length + optional simple flags
def simple_features(df):
    # Length of text as a basic feature
    X_len = df['catalog_content'].str.len().fillna(0).to_numpy().reshape(-1,1)
    return X_len

X_train_basic = simple_features(train)
X_test_basic  = simple_features(test)
y_train = train['price'].to_numpy()

# Save prepared files
np.save(os.path.join(prepared_dir, "X_train_basic.npy"), X_train_basic)
np.save(os.path.join(prepared_dir, "X_test_basic.npy"), X_test_basic)
np.save(os.path.join(prepared_dir, "y_train.npy"), y_train)

print("Created basic prepared files:")
print("X_train_basic.npy", X_train_basic.shape)
print("X_test_basic.npy", X_test_basic.shape)
print("y_train.npy", y_train.shape)
