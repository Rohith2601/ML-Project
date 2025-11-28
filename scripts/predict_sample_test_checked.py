#!/usr/bin/env python3
"""
Predict on sample_test.csv using the meta model (stack) and evaluate against sample_test_out.csv.

Behavior:
- Loads prepared/test_preds_transformed.npy and prepared/test_price_str_full.npy (preferred)
- If they are missing, falls back to simple proxies computed from sample image features
- Uses prepared/meta_ridge_stack.pkl to predict (expects 4 meta features per row)
- If a calibrator exists (prepared/price_oof_calibrator.pkl or prepared/price_pred_calibrator.pkl),
  it applies the calibrator (assumes calibrator was trained in log1p space)
- Computes SMAPE against sample_test_out.csv (uses 'price' column)
- Saves predictions to outputs/submissions/sample_submission_checked_{ts}.csv
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREP = os.path.join(ROOT, "prepared")
OUT_SUB = os.path.join(ROOT, "outputs", "submissions")
os.makedirs(OUT_SUB, exist_ok=True)

SAMPLE_TEST_CSV = os.path.join(ROOT, "student_resource", "dataset", "sample_test.csv")
SAMPLE_OUT_CSV  = os.path.join(ROOT, "student_resource", "dataset", "sample_test_out.csv")
META_MODEL_FILE = os.path.join(PREP, "meta_ridge_stack.pkl")  # trained meta model (Ridge)
# possible calibrator filenames used in this repo
CALIB_FILES = [
    os.path.join(PREP, "price_oof_calibrator.pkl"),
    os.path.join(PREP, "price_pred_calibrator.pkl"),
    os.path.join(PREP, "price_pred_calibrator.joblib"),
]

# preferred test-oof arrays (used to build meta-features)
TEST_TRANS_CANDIDATES = [
    os.path.join(PREP, "test_preds_transformed.npy"),
    os.path.join(PREP, "test_preds_transformed_full.npy"),
    os.path.join(PREP, "test_preds_transformed_full.npy"),
    os.path.join(PREP, "test_preds_transformed.npy")
]
TEST_STRAT_CANDIDATES = [
    os.path.join(PREP, "test_price_str_full.npy"),
    os.path.join(PREP, "test_price_str_full.npy"),
    os.path.join(PREP, "test_price_str.npy"),
    os.path.join(PREP, "test_price_str_full.npy")
]

def load_first_existing(path_list):
    for p in path_list:
        if os.path.exists(p):
            return p
    return None

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom[denom == 0] = 1e-8
    return 100.0 * np.mean(np.abs(y_pred - y_true) / denom)

def main():
    # 1) load sample test and sample ground truth
    if not os.path.exists(SAMPLE_TEST_CSV):
        print("sample_test.csv not found at", SAMPLE_TEST_CSV)
        sys.exit(1)
    sample_test = pd.read_csv(SAMPLE_TEST_CSV)
    n = len(sample_test)
    print("Loaded sample_test:", SAMPLE_TEST_CSV, "rows:", n)
    print(sample_test.head(3))

    # 2) load or compute meta features for the sample rows
    # Prefer using prepared test predictions arrays
    test_trans_path = load_first_existing(TEST_TRANS_CANDIDATES)
    test_strat_path = load_first_existing(TEST_STRAT_CANDIDATES)

    use_proxy_from_images = False
    if test_trans_path and test_strat_path:
        print("Using test preds from:", test_trans_path, "and", test_strat_path)
        test_trans_all = np.load(test_trans_path)
        test_strat_all = np.load(test_strat_path)
        # ensure sizes
        if len(test_trans_all) < n or len(test_strat_all) < n:
            print("Warning: test arrays smaller than sample size; falling back to image proxies.")
            use_proxy_from_images = True
        else:
            test_trans = test_trans_all[:n].astype(float).flatten()
            test_strat = test_strat_all[:n].astype(float).flatten()
    else:
        print("Test preds not found (or incomplete). Will try to use image-derived proxies.")
        use_proxy_from_images = True

    # 3) attempt to load sample image features (if proxies or optionally to extend meta)
    img_feat_path = os.path.join(PREP, "sample_test_image_features.npy")
    img_feats = None
    if os.path.exists(img_feat_path):
        img_feats = np.load(img_feat_path)
        print("Loaded sample image features:", img_feat_path, "shape:", img_feats.shape)
    else:
        print("No sample image features at", img_feat_path)

    # If we must use proxies from images:
    if use_proxy_from_images:
        if img_feats is None:
            # fallback: use zeros (poor but safe)
            print("No image features to derive proxies; using zeros for meta features (will be poor).")
            test_trans = np.zeros(n, dtype=float)
            test_strat = np.zeros(n, dtype=float)
        else:
            # create simple proxies that are numeric and reasonably varied
            # keep consistent with earlier experiments where mean/max of image features were used as placeholders
            test_trans = img_feats.mean(axis=1).astype(float)
            test_strat = img_feats.max(axis=1).astype(float)
            print("Derived proxies from image features: mean (trans), max (strat)")

    # Build the 4 meta features expected by the meta model: [test_trans, test_strat, log_ratio, diff]
    eps = 1e-6
    # prevent division by zero or log of zero
    safe_trans = test_trans + eps
    safe_strat = test_strat + eps
    log_ratio = np.log1p(safe_trans) / np.log1p(safe_strat)
    diff = test_strat - test_trans
    X_meta = np.vstack([test_trans, test_strat, log_ratio, diff]).T
    print("Built meta features shape:", X_meta.shape)

    # 4) load meta model
    if not os.path.exists(META_MODEL_FILE):
        print("Meta model not found at:", META_MODEL_FILE)
        sys.exit(1)
    meta_model = joblib.load(META_MODEL_FILE)
    print("Loaded meta model:", META_MODEL_FILE)
    # sanity check: model expects 4 features
    try:
        # sklearn style check
        if hasattr(meta_model, "n_features_in_"):
            expected = meta_model.n_features_in_
            print("Model expects n_features_in_ =", expected)
            if expected != X_meta.shape[1]:
                print("Warning: model expects", expected, "features but got", X_meta.shape[1])
    except Exception:
        pass

    # 5) predict using meta model
    preds_meta = meta_model.predict(X_meta)
    preds_meta = np.asarray(preds_meta, dtype=float).flatten()
    print("Raw meta predictions (first 8):", preds_meta[:8])

    # 6) attempt to apply calibrator if exists
    calibrator_file = None
    for c in CALIB_FILES:
        if os.path.exists(c):
            calibrator_file = c
            break

    if calibrator_file:
        try:
            calib = joblib.load(calibrator_file)
            # previous calibrator used LinearRegression on log1p(oof) -> ylog so we apply same transform
            print("Applying calibrator from:", calibrator_file)
            preds_cal = np.expm1(calib.predict(np.log1p(preds_meta).reshape(-1, 1))).flatten()
        except Exception as e:
            print("Calibrator load/apply failed:", e)
            preds_cal = preds_meta.copy()
    else:
        print("No calibrator found. Using raw meta preds.")
        preds_cal = preds_meta.copy()

    # 7) Save sample submission
    sample_ids = sample_test.get("sample_id").values if "sample_id" in sample_test.columns else np.arange(n)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(OUT_SUB, f"sample_submission_checked_{ts}.csv")
    df_out = pd.DataFrame({"sample_id": sample_ids, "predicted_price": preds_cal})
    df_out.to_csv(out_file, index=False)
    print("Saved sample submission to:", out_file)

    # 8) Evaluate using sample ground truth (if present)
    if os.path.exists(SAMPLE_OUT_CSV):
        sample_out = pd.read_csv(SAMPLE_OUT_CSV)
        print("Columns in sample output:", list(sample_out.columns))
        # prefer column named 'price' if exists
        if "price" in sample_out.columns:
            y_true = sample_out["price"].values.astype(float)
        else:
            # fallback: pick the first numeric column that is not sample_id
            numeric_cols = sample_out.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c != "sample_id"]
            if len(numeric_cols) == 0:
                print("No numeric target column found in sample_out CSV. Skipping evaluation.")
                return
            y_true = sample_out[numeric_cols[0]].values.astype(float)
            print("Using target column:", numeric_cols[0])

        # align lengths
        if len(y_true) != n:
            print("Warning: ground truth length", len(y_true), "!= sample rows", n)
            m = min(len(y_true), n)
            y_true = y_true[:m]
            preds_eval = preds_cal[:m]
        else:
            preds_eval = preds_cal

        score = smape(y_true, preds_eval)
        print(f"SMAPE on sample test: {score:.6f}%")
        # also show a small table
        try:
            cmp_df = pd.DataFrame({
                "sample_id": sample_out["sample_id"].values[:min(20, len(y_true))],
                "true_price": y_true[:min(20, len(y_true))],
                "pred": preds_eval[:min(20, len(y_true))]
            })
            print("First rows (true vs pred):")
            print(cmp_df.head(10).to_string(index=False))
        except Exception:
            pass
    else:
        print("No sample ground-truth file found at", SAMPLE_OUT_CSV, "— skipping evaluation.")

if __name__ == "__main__":
    main()

