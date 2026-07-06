"""Diagnose the v4 AUC collapse: 2x2 test on pre-2020 momentum events,
{RandomForest vs HistGradientBoosting} x {v1's 9 features vs v4's 16}.
Barriers fixed at v1's (2, 2, 10). 3-fold purged CV, train window only."""

import os
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.ensemble import RandomForestClassifier, \
    HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from afml import PurgedKFold
import v4_pipeline as v4

OLD9 = ['mom_12_1', 'mom_1m', 'sigma', 'vol_ratio', 'rsi', 'obv_z',
        'vix', 'vix_chg', 'side']
NEW16 = v4.FEATURES
CACHE_PANELS = 'outputs/panels_v4.pkl'


def get_events():
    closes, volumes, spy, vix, irx = v4.load_prices()
    closes = closes[[t for t in v4.TICKERS if t in closes.columns]]
    if os.path.exists(CACHE_PANELS):
        with open(CACHE_PANELS, 'rb') as f:
            panels = pickle.load(f)
    else:
        panels = v4.prep_panels(closes, volumes, spy, vix)
        with open(CACHE_PANELS, 'wb') as f:
            pickle.dump(panels, f)
    ev = v4.build_book(panels, 'side_mom', 2.0, 2.0, 10)
    return ev[ev.index <= v4.TRAIN_END]


def cv_auc(ev, feats, model_name):
    X = ev[feats].values
    y = ev['ybin'].values
    w = ev['w'].values
    pkf = PurgedKFold(3, t0=ev.index, t1=ev['t1'], embargo_days=5)
    aucs = []
    for tr, te in pkf.split(X):
        if model_name == 'rf':
            m = RandomForestClassifier(
                n_estimators=200, max_features='sqrt',
                min_weight_fraction_leaf=0.02,
                class_weight='balanced_subsample',
                random_state=42, n_jobs=-1)
        else:
            m = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                l2_regularization=1.0, early_stopping=False,
                random_state=42)
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.array(aucs)


if __name__ == '__main__':
    ev = get_events()
    print('Pre-2020 momentum events (pt=2 sl=2 hold=10): %d, base %.3f'
          % (len(ev), ev['ybin'].mean()))
    for model in ['rf', 'gb']:
        for name, feats in [('old9', OLD9), ('new16', NEW16)]:
            a = cv_auc(ev, feats, model)
            print('  %-3s x %-6s AUC %.3f  (folds: %s)'
                  % (model, name, a.mean(),
                     ' '.join('%.3f' % x for x in a)))
