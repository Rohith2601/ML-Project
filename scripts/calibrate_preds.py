#!/usr/bin/env python3
import joblib, os, numpy as np
from sklearn.linear_model import LinearRegression
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
PREP = os.path.join(ROOT,"prepared")
# load oof from price-stratified or transformed training
oof = np.load(os.path.join(PREP,"oof_price_strat.npy"))
y = np.load(os.path.join(PREP,"y_train.npy"))
# fit linear regression in log space
X = np.log1p(oof).reshape(-1,1)
ylog = np.log1p(y)
lr = LinearRegression()
lr.fit(X, ylog)
coef = float(lr.coef_[0])
intercept = float(lr.intercept_)
print("Calibration coef, intercept:", coef, intercept)
# apply to test preds
test = np.load(os.path.join(PREP,"test_price_strat.npy"))
test_cal = np.expm1(lr.predict(np.log1p(test).reshape(-1,1)))
# save
np.save(os.path.join(PREP,"test_price_strat_calibrated.npy"), test_cal)
joblib.dump(lr, os.path.join(PREP,"price_pred_calibrator.pkl"))
print("Saved calibrated test preds and calibrator.")
