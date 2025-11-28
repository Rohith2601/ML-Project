#!/usr/bin/env python3
import numpy as np, pandas as pd, os
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT, "prepared")

y = np.load(os.path.join(PREP, "y_train.npy"))

# try different OOF sources
candidates = {}
if os.path.exists(os.path.join(PREP, "oof_preds_transformed.npy")):
    candidates['global_oof'] = np.load(os.path.join(PREP, "oof_preds_transformed.npy"))
if os.path.exists(os.path.join(PREP, "oof_price_strat.npy")):
    candidates['strat_oof'] = np.load(os.path.join(PREP, "oof_price_strat.npy"))
if not candidates:
    raise SystemExit("No OOF preds found in prepared/ (oof_preds_transformed.npy or oof_price_strat.npy)")

def smape(a,b):
    den = (np.abs(a)+np.abs(b))/2
    den[den==0]=1e-8
    return 100.0 * np.mean(np.abs(a-b)/den)

df = pd.DataFrame({'y': y})
df['quantile'] = pd.qcut(y, 10, labels=False, duplicates='drop')

out = []
for name, pred in candidates.items():
    df[name] = pred
    rows = []
    for q in sorted(df['quantile'].unique()):
        mask = df['quantile']==q
        rows.append((q, int(mask.sum()), float(smape(df.loc[mask,'y'], df.loc[mask,name]))))
    out.append((name, rows))

# print table
for name, rows in out:
    print("===", name, "overall SMAPE:", round(smape(df['y'], df[name]),4))
    print("quantile | count | SMAPE")
    for q,cnt,s in rows:
        print(f"{q:2d}       {cnt:6d}   {s:6.4f}")
    print()
