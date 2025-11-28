#!/usr/bin/env python3
"""
Robust, resume-capable sentence-transformer embedding extraction.

- Overwrites invalid .npy files that cannot be loaded.
- If a memmap exists and contains some non-zero rows, resumes from the first all-zero row.
- Writes numpy memmap files: prepared/X_train_sent.npy and prepared/X_test_sent.npy
"""
import os
import argparse
import math
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
DATA_DIR = os.path.join(ROOT, "student_resource", "dataset")
PREP_DIR = os.path.join(ROOT, "prepared")
os.makedirs(PREP_DIR, exist_ok=True)

def read_texts(path, col="catalog_content"):
    df = pd.read_csv(path)
    if col not in df.columns:
        # fallback: first object column
        for c in df.columns:
            if df[c].dtype == object:
                print(f"Warning: column '{col}' not found in {path}. Using '{c}' as fallback.")
                return df[c].fillna("").astype(str).tolist()
        return [""] * len(df)
    return df[col].fillna("").astype(str).tolist()

def create_memmap(path, shape, dtype=np.float32):
    """Create new memmap file (overwrites existing)."""
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print("Warning: cannot remove existing file:", e)
            raise
    mm = np.memmap(path, dtype=dtype, mode='w+', shape=shape)
    mm[:] = 0.0
    mm.flush()
    return mm

def load_or_create_memmap(path, shape, dtype=np.float32):
    """
    If file exists:
      - try to np.load(..., mmap_mode='r') to check shape
      - if that raises ValueError about pickles, delete and recreate
      - if shape mismatch, delete and recreate
      - otherwise open memmap in r+ and return it
    If not exists: create new memmap.
    """
    if os.path.exists(path):
        try:
            arr = np.load(path, mmap_mode='r')
            if arr.shape == tuple(shape):
                # open read-write memmap and return
                mem = np.memmap(path, dtype=dtype, mode='r+', shape=tuple(shape))
                print(f"Reusing existing memmap {path} with shape {shape}")
                return mem
            else:
                print(f"Existing file {path} has shape {arr.shape}, expected {shape}. Overwriting.")
                os.remove(path)
                return create_memmap(path, shape, dtype=dtype)
        except ValueError as e:
            # commonly: "Cannot load file containing pickled data when allow_pickle=False"
            print("Warning: np.load raised ValueError when reading", path)
            print(" -> message:", e)
            print("Removing and recreating the file.")
            try:
                os.remove(path)
            except Exception as e2:
                print("Could not remove file:", e2)
                raise
            return create_memmap(path, shape, dtype=dtype)
        except Exception as e:
            print("Unexpected error loading existing memmap:", e)
            print("Removing and recreating.")
            os.remove(path)
            return create_memmap(path, shape, dtype=dtype)
    else:
        return create_memmap(path, shape, dtype=dtype)

def first_zero_row_index(mem, check_batch=1024):
    """
    Finds the first row index where all elements are (approximately) zero.
    Scans in chunks to avoid reading entire array in memory.
    Returns index in [0, nrows]. If no zero row found, returns nrows.
    """
    nrows = mem.shape[0]
    cols = mem.shape[1]
    bs = check_batch
    for start in range(0, nrows, bs):
        end = min(nrows, start + bs)
        chunk = np.array(mem[start:end])  # small chunk
        # consider row filled if any abs(val) > tiny_eps
        tiny_eps = 1e-8
        filled_mask = np.any(np.abs(chunk) > tiny_eps, axis=1)
        # find first False (all zeros)
        for i, filled in enumerate(filled_mask):
            if not filled:
                return start + i
    return nrows

def encode_and_store(model, texts, memmap_arr, start_idx, batch_size, device):
    n = len(texts)
    if n == 0:
        return
    # model.encode handles internal batching
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=False, device=device, convert_to_numpy=True)
    memmap_arr[start_idx:start_idx+len(embeddings), :] = embeddings
    memmap_arr.flush()

def process_file(model, infile, out_path, batch_size, device):
    texts = read_texts(infile)
    n = len(texts)
    if n == 0:
        print(f"No texts in {infile}, skipping.")
        return (0, 0)
    # detect embedding dim via a tiny sample
    sample_emb = model.encode(texts[:1], batch_size=1, device=device, convert_to_numpy=True)
    emb_dim = int(sample_emb.shape[1])
    expected_shape = (n, emb_dim)
    mem = load_or_create_memmap(out_path, expected_shape)
    # find first zero row to resume
    start_idx = first_zero_row_index(mem, check_batch=1024)
    if start_idx >= n:
        print(f"All rows already encoded in {out_path}. Nothing to do.")
        return expected_shape
    print(f"Resuming encoding at row {start_idx}/{n} for {out_path}")
    chunk_size = batch_size * 20
    for s in range(start_idx, n, chunk_size):
        e = min(n, s + chunk_size)
        print(f"Encoding rows {s}:{e} ...")
        sub_texts = texts[s:e]
        encode_and_store(model, sub_texts, mem, s, batch_size, device)
    print(f"Finished writing {out_path} with shape {mem.shape}")
    return mem.shape

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print("Model:", args.model, "batch_size:", args.batch_size, "device:", args.device)
    model = SentenceTransformer(args.model)

    train_csv = os.path.join(DATA_DIR, "train.csv")
    test_csv  = os.path.join(DATA_DIR, "test.csv")
    out_train = os.path.join(PREP_DIR, "X_train_sent.npy")
    out_test  = os.path.join(PREP_DIR, "X_test_sent.npy")

    print("Processing TRAIN:", train_csv)
    tshape = process_file(model, train_csv, out_train, args.batch_size, args.device)

    print("Processing TEST:", test_csv)
    tshape = process_file(model, test_csv, out_test, args.batch_size, args.device)

    print("Done. Train shape:", tshape, "Test shape:", tshape)

if __name__ == '__main__':
    main()
