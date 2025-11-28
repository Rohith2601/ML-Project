#!/usr/bin/env python3
import os, re, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
DATA = os.path.join(ROOT, "student_resource", "dataset")
PREP = os.path.join(ROOT, "prepared")
os.makedirs(PREP, exist_ok=True)

def read_col(path, col='catalog_content'):
    df = pd.read_csv(path)
    if col in df.columns:
        return df[col].fillna('').astype(str)
    for c in df.columns:
        if df[c].dtype == object:
            return df[c].fillna('').astype(str)
    return pd.Series(['']*len(df))

def extract_features(series):
    rows = []
    premium_words = ['premium','luxury','deluxe','pro','professional','elite','platinum','gold','superior','special','limited']
    budget_words = ['budget','value','cheap','affordable','economy']
    top_brands = ['apple','samsung','sony','nike','adidas','microsoft','hp','dell','canon','nikon','bosch','philips','lg','lenovo']
    for text in series:
        t = text.lower()
        feats = {}
        feats['char_len'] = len(text)
        feats['word_count'] = len(text.split())
        feats['caps_ratio'] = sum(1 for c in text if c.isupper())/max(1,len(text))
        feats['digit_ratio'] = sum(1 for c in text if c.isdigit())/max(1,len(text))

        # premium / budget counts
        feats['premium_count'] = sum(1 for w in premium_words if w in t)
        feats['budget_count'] = sum(1 for w in budget_words if w in t)
        feats['top_brand'] = int(any(b in t for b in top_brands))

        # pack qty
        pq = 1
        m = re.findall(r'pack\s*of\s*(\d+)', t)
        if not m:
            m = re.findall(r'(\d+)\s*(pack|count|pcs|pieces)', t)
        if m:
            try:
                pq = int(m[0][0]) if isinstance(m[0], tuple) else int(m[0])
            except:
                pq = 1
        feats['pack_qty'] = pq

        # weight in grams
        total_weight = 0.0
        for pat,mul in [(r'(\d+(?:\.\d+)?)\s*kg',1000),(r'(\d+(?:\.\d+)?)\s*g',1),(r'(\d+(?:\.\d+)?)\s*gram',1),
                        (r'(\d+(?:\.\d+)?)\s*lb',453.592),(r'(\d+(?:\.\d+)?)\s*oz',28.3495)]:
            found = re.findall(pat,t)
            for f in found:
                try:
                    total_weight += float(f)*mul
                except: pass
        feats['weight_g'] = total_weight

        # volume in ml
        total_vol = 0.0
        for pat,mul in [(r'(\d+(?:\.\d+)?)\s*l',1000),(r'(\d+(?:\.\d+)?)\s*ml',1),(r'(\d+(?:\.\d+)?)\s*fl\.?\s*oz',29.57)]:
            found = re.findall(pat,t)
            for f in found:
                try:
                    total_vol += float(f)*mul
                except: pass
        feats['vol_ml'] = total_vol

        # unit price proxies
        feats['has_size_info'] = int(total_weight+total_vol > 0)
        feats['price_per_item_proxy'] = 1.0 / max(1.0, pq)

        rows.append(feats)
    return pd.DataFrame(rows).fillna(0.0)

def main():
    train_text = read_col(os.path.join(DATA, "train.csv"))
    test_text  = read_col(os.path.join(DATA, "test.csv"))
    print("Extracting features (train)...")
    df_train = extract_features(train_text)
    print("Extracting features (test)...")
    df_test  = extract_features(test_text)
    # save numpy arrays
    X_train_extra = df_train.values.astype(np.float32)
    X_test_extra  = df_test.values.astype(np.float32)
    np.save(os.path.join(PREP, "X_train_pricefeat.npy"), X_train_extra)
    np.save(os.path.join(PREP, "X_test_pricefeat.npy"), X_test_extra)
    print("Saved price features:", X_train_extra.shape, X_test_extra.shape)
    # append to combined
    comb_train = np.load(os.path.join(PREP, "X_train_combined.npy"))
    comb_test  = np.load(os.path.join(PREP, "X_test_combined.npy"))
    new_train = np.hstack([comb_train, X_train_extra])
    new_test  = np.hstack([comb_test,  X_test_extra])
    np.save(os.path.join(PREP, "X_train_combined.npy"), new_train)
    np.save(os.path.join(PREP, "X_test_combined.npy"),  new_test)
    print("Appended price features. New shapes:", new_train.shape, new_test.shape)

if __name__ == "__main__":
    main()
