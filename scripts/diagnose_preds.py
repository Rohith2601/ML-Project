#!/usr/bin/env python3
"""
Quick diagnosis: prints shapes, means, quantiles for
- y_train
- oof sources: oof_price_strat.npy, oof_preds_transformed.npy
- test sources: test_ensemble_final.npy, test_price_str_full.npy, test_preds_transformed.npy
Also prints basic sample_test evaluation if sample outputs exist.
"""
import os, numpy as np, pandas as pd, math
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREP = os.path.join(ROOT, "prepared")
SAMPLE_OUT = os.path.join(ROOT, "student_resource", "dataset", "sample_test_out.csv")
def try_load(name):
    p = os.path.join(PREP, name)
    if os.path.exists(p):
        a = np.load(p)
        return a
    return None

def report_arr(name, arr):
    if arr is None:
        print(f"{name}: MISSING")
        return
    arr = np.asarray(arr).astype(float).flatten()
    print(f"{name}: shape={arr.shape} mean={arr.mean():.6f} median={np.median(arr):.6f} min={arr.min():.6f} max={arr.max():.6f}")
    print("  q10,q25,q50,q75,q90:", np.quantile(arr, [0.1,0.25,0.5,0.75,0.9]))

y = try_load("y_train.npy")
oof_strat = try_load("oof_price_strat.npy")
oof_trans = try_load("oof_preds_transformed.npy")
oof_ens = try_load("oof_ensemble_raw.npy") or try_load("oof_price_str.npy") or try_load("oof_preds_transformed.npy")
test_strat = try_load("test_price_str_full.npy")
test_trans = try_load("test_preds_transformed.npy")
test_ens = try_load("test_ensemble_final.npy") or try_load("test_ensemble_raw.npy") or try_load("test_price_str_full.npy")

print("=== AVAILABLE ARRAYS ===")
report_arr("y_train", y)
report_arr("oof_price_strat", oof_strat)
report_arr("oof_preds_transformed", oof_trans)
report_arr("oof_ensemble (guess)", oof_ens)
report_arr("test_price_str_full", test_strat)
report_arr("test_preds_transformed", test_trans)
report_arr("test_ensemble_final", test_ens)

# if sample_out exists, calculate SMAPE between sample_out.price and top-of-stack preds (truncated to 100)
if os.path.exists(SAMPLE_OUT) and test_ens is not None:
    so = pd.read_csv(SAMPLE_OUT)
    if "price" in so.columns:
        true = so["price"].values.astype(float)
        preds = test_ens[:len(true)]
        denom = (np.abs(true) + np.abs(preds)) / 2
        denom[denom==0] = 1e-8
        smape = 100.0 * np.mean(np.abs(true - preds) / denom)
        print("SMAPE on sample_test using test_ensemble_final:", smape)
    else:
        print("sample_test_out.csv found but no column 'price'")

print("=== Done ===")

