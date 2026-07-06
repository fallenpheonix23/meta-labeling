"""De Prado meta-labeling pipeline.

Universe: 10 liquid large-cap US stocks, 15 years of daily data (yfinance).
Primary model: 12-1 month momentum (sign -> side).
Events: symmetric CUSUM filter with dynamic (EWMA-vol) threshold.
Labels: triple barrier, vol-scaled at +/- 2 sigma, 10-day vertical barrier.
Meta-model: calibrated RandomForest predicting P(primary side is correct),
trained with uniqueness x time-decay sample weights under purged k-fold CV
with embargo.  Bets sized with de Prado's 2*Phi(z)-1 rule, 5 bps/side costs.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score,
                             precision_score, recall_score)
import shap

from afml import (ewma_vol, cusum_events, triple_barrier, avg_uniqueness,
                  time_decay, PurgedKFold, bet_size)

# --------------------------------------------------------------------- config
TICKERS = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'JPM', 'XOM',
           'JNJ', 'PG', 'NVDA', 'CAT']
START = '2010-06-01'          # extra ramp-up for 12m momentum / EWMA vol
PT_MULT, SL_MULT, MAX_HOLD = 2.0, 2.0, 10
VOL_SPAN = 100
N_SPLITS, EMBARGO_DAYS = 5, 5
COST_BPS = 5.0                # per side
MIN_PROB = 0.55               # skip bets below this meta-probability
SEED = 42
OUT = 'outputs'

FEATURES = ['mom_12_1', 'mom_1m', 'sigma', 'vol_ratio', 'rsi',
            'obv_z', 'vix', 'vix_chg', 'side']


# ------------------------------------------------------------------- features

def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    rs = up / dn
    return 100 - 100 / (1 + rs)


def obv_z(close, volume, n=60):
    obv = (np.sign(close.diff()).fillna(0) * volume).cumsum()
    return (obv - obv.rolling(n).mean()) / obv.rolling(n).std()


def build_ticker_frame(close, volume, vix):
    f = pd.DataFrame(index=close.index)
    f['mom_12_1'] = close.shift(21) / close.shift(252) - 1
    f['mom_1m'] = close / close.shift(21) - 1
    f['sigma'] = ewma_vol(close, VOL_SPAN)
    f['vol_ratio'] = (close.pct_change().rolling(10).std()
                      / close.pct_change().rolling(60).std())
    f['rsi'] = rsi(close)
    f['obv_z'] = obv_z(close, volume)
    f['vix'] = vix.reindex(close.index).ffill()
    f['vix_chg'] = f['vix'].pct_change(5)
    return f


# ----------------------------------------------------------------- build events

def build_events():
    print('Downloading %d tickers + VIX since %s ...' % (len(TICKERS), START))
    px = yf.download(TICKERS, start=START, auto_adjust=True,
                     progress=False)
    vix = yf.download('^VIX', start=START, auto_adjust=True,
                      progress=False)['Close'].squeeze()
    closes, volumes = px['Close'], px['Volume']

    all_events, panels = [], {}
    for tk in TICKERS:
        close = closes[tk].dropna()
        volume = volumes[tk].reindex(close.index)
        feats = build_ticker_frame(close, volume, vix)
        sigma = feats['sigma']
        side = np.sign(feats['mom_12_1'])

        t_events = cusum_events(close, sigma)
        t_events = t_events[t_events >= close.index[260]]  # past ramp-up

        ev = triple_barrier(close, t_events, side, sigma,
                            PT_MULT, SL_MULT, MAX_HOLD)
        ev = ev.join(feats.drop(columns=['sigma']), how='inner')
        ev['ticker'] = tk
        ev = ev.rename(columns={'trgt': 'sigma'})

        uniq = avg_uniqueness(close.index, ev.index, ev['t1'])
        ev['w'] = uniq * time_decay(uniq, ev['t1'])
        all_events.append(ev)
        panels[tk] = (close, feats)
        print('  %-6s %5d events' % (tk, len(ev)))

    events = pd.concat(all_events).sort_index(kind='stable')
    events = events.dropna(subset=FEATURES + ['ybin'])
    print('Total events: %d   meta-label base rate P(ybin=1) = %.3f'
          % (len(events), events['ybin'].mean()))
    return events, panels


# --------------------------------------------------------- CV + meta model

def make_model():
    rf = RandomForestClassifier(
        n_estimators=400, max_features='sqrt',
        min_weight_fraction_leaf=0.02, class_weight='balanced_subsample',
        random_state=SEED, n_jobs=-1)
    return CalibratedClassifierCV(rf, method='sigmoid', cv=3)


def run_cv(events):
    X = events[FEATURES].values
    y = events['ybin'].values
    w = events['w'].values

    pkf = PurgedKFold(N_SPLITS, t0=events.index, t1=events['t1'],
                      embargo_days=EMBARGO_DAYS)
    skf = KFold(N_SPLITS, shuffle=True, random_state=SEED)

    oof = np.full(len(y), np.nan)
    purged_auc, std_auc = [], []

    print('\nPurged %d-fold CV (embargo %dd):' % (N_SPLITS, EMBARGO_DAYS))
    for k, (tr, te) in enumerate(pkf.split(X)):
        m = make_model()
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof[te] = p
        auc = roc_auc_score(y[te], p)
        purged_auc.append(auc)
        print('  fold %d: train %5d  test %5d  AUC %.3f'
              % (k + 1, len(tr), len(te), auc))

    print('Standard (shuffled) %d-fold CV — the leaky baseline:' % N_SPLITS)
    for k, (tr, te) in enumerate(skf.split(X)):
        m = make_model()
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        auc = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])
        std_auc.append(auc)
        print('  fold %d: AUC %.3f' % (k + 1, auc))

    return oof, np.array(purged_auc), np.array(std_auc)


# ------------------------------------------------------------------- backtest

def daily_positions(close_index, ev, sizes):
    """Position series: each event holds side*size from t0 close to t1 close
    (earns close-to-close returns on days t0+1 .. t1). Net clipped to [-1,1]."""
    pos = np.zeros(len(close_index))
    i0 = close_index.searchsorted(ev.index)
    i1 = close_index.searchsorted(ev['t1'])
    for a, b, s, sz in zip(i0, i1, ev['side'].values, sizes):
        if sz > 0:
            pos[a:b] += s * sz          # position held over (t0, t1]
    return pd.Series(np.clip(pos, -1, 1), index=close_index)


def backtest(events, panels, sizes, label):
    rets = []
    for tk in TICKERS:
        close, _ = panels[tk]
        ev = events[events['ticker'] == tk]
        sz = sizes[events['ticker'] == tk]
        pos = daily_positions(close.index, ev, sz)
        r = close.pct_change().fillna(0)
        gross = pos.shift(1).fillna(0) * r     # pos set at close t, earns t+1
        turn = pos.diff().abs().fillna(0)
        net = gross - turn * COST_BPS / 1e4
        rets.append(net.rename(tk))
    port = pd.concat(rets, axis=1).mean(axis=1).dropna()
    port = port[port.index >= events.index.min()]

    ann = np.sqrt(252)
    sharpe = ann * port.mean() / port.std()
    curve = (1 + port).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    cagr = curve.iloc[-1] ** (252 / len(port)) - 1
    print('  %-22s Sharpe %5.2f  CAGR %6.2f%%  MaxDD %6.2f%%'
          % (label, sharpe, cagr * 100, dd * 100))
    return port, {'sharpe': sharpe, 'cagr': cagr, 'maxdd': dd}


# ---------------------------------------------------------------------- plots

def plot_labels(events):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = events['touch'].value_counts().reindex([1, 0, -1])
    ax[0].bar(['+1 profit-take', '0 time barrier', '-1 stop-loss'],
              counts.values, color=['#2a9d8f', '#8d99ae', '#e76f51'])
    ax[0].set_title('Triple-barrier first touch (side-adjusted)')
    ax[0].set_ylabel('events')
    by_year = (events.groupby([events.index.year, 'touch']).size()
               .unstack(fill_value=0).reindex(columns=[1, 0, -1]))
    (by_year.div(by_year.sum(axis=1), axis=0)
     .plot.bar(stacked=True, ax=ax[1],
               color=['#2a9d8f', '#8d99ae', '#e76f51'], width=0.85))
    ax[1].set_title('Label mix by year (vol-scaled barriers)')
    ax[1].legend(['profit-take', 'time', 'stop-loss'], fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/label_distribution.png', dpi=130)


def plot_cv(purged_auc, std_auc):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(purged_auc))
    ax.bar(x - 0.2, std_auc, 0.4, label='standard KFold (leaky)',
           color='#e76f51')
    ax.bar(x + 0.2, purged_auc, 0.4, label='purged + embargo',
           color='#2a9d8f')
    ax.axhline(0.5, color='k', lw=0.8, ls='--')
    ax.set_xticks(x, [f'fold {i+1}' for i in x])
    ax.set_ylabel('ROC-AUC')
    ax.set_title('Standard vs purged CV — the leakage gap\n'
                 'std %.3f vs purged %.3f (mean)'
                 % (std_auc.mean(), purged_auc.mean()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/cv_comparison.png', dpi=130)


def plot_roc_shap(events, oof):
    y = events['ybin'].values
    fpr, tpr, _ = roc_curve(y, oof)

    rf = RandomForestClassifier(n_estimators=400, max_features='sqrt',
                                min_weight_fraction_leaf=0.02,
                                random_state=SEED, n_jobs=-1)
    rf.fit(events[FEATURES].values, y, sample_weight=events['w'].values)
    sub = events[FEATURES].sample(min(2000, len(events)), random_state=SEED)
    sv = shap.TreeExplainer(rf).shap_values(sub.values)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(fpr, tpr, color='#2a9d8f',
               label='meta-model  AUC %.3f' % roc_auc_score(y, oof))
    ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR')
    ax[0].set_title('Meta-model ROC (purged out-of-fold)')
    ax[0].legend()
    imp.plot.barh(ax=ax[1], color='#264653')
    ax[1].set_title('SHAP feature importance (mean |SHAP|)')
    fig.tight_layout()
    fig.savefig(f'{OUT}/roc_and_importance.png', dpi=130)

    plt.figure()
    shap.summary_plot(sv, sub, show=False)
    plt.title('SHAP summary — what drives P(primary is correct)')
    plt.tight_layout()
    plt.savefig(f'{OUT}/shap_summary.png', dpi=130)


def plot_sizing(oof, sizes):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist(oof, bins=50, color='#264653')
    ax[0].axvline(MIN_PROB, color='#e76f51', ls='--',
                  label=f'min prob {MIN_PROB}')
    ax[0].set_title('Meta-model predicted probability')
    ax[0].legend()
    ax[1].hist(sizes[sizes > 0], bins=50, color='#2a9d8f')
    ax[1].set_title('Bet size | bet taken  (2$\\Phi$(z)-1 rule)\n'
                    'skipped: %.1f%% of signals' % (100 * (sizes == 0).mean()))
    fig.tight_layout()
    fig.savefig(f'{OUT}/bet_sizing.png', dpi=130)


def plot_backtest(curves):
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                           height_ratios=[2.2, 1])
    colors = {'primary alone': '#8d99ae', 'meta-labeled': '#2a9d8f',
              'meta, vol-matched': '#e9c46a'}
    for label, port in curves.items():
        curve = (1 + port).cumprod()
        ax[0].plot(curve, label=label, color=colors[label])
        ax[1].plot(curve / curve.cummax() - 1, color=colors[label], lw=0.8)
    ax[0].set_yscale('log')
    ax[0].set_title('Momentum primary vs meta-labeled (net of %g bps/side)'
                    % COST_BPS)
    ax[0].legend()
    ax[1].set_title('Drawdown')
    fig.tight_layout()
    fig.savefig(f'{OUT}/backtest.png', dpi=130)


# ----------------------------------------------------------------------- main

def main():
    import os
    os.makedirs(OUT, exist_ok=True)

    events, panels = build_events()
    plot_labels(events)

    oof, purged_auc, std_auc = run_cv(events)
    plot_cv(purged_auc, std_auc)
    plot_roc_shap(events, oof)

    y = events['ybin'].values
    pred = (oof >= MIN_PROB).astype(int)
    print('\nMeta-model (purged OOF):  AUC %.3f   F1 %.3f   '
          'precision %.3f   recall %.3f'
          % (roc_auc_score(y, oof), f1_score(y, pred),
             precision_score(y, pred), recall_score(y, pred)))

    sizes = bet_size(oof, MIN_PROB)
    plot_sizing(oof, sizes)

    print('\nBacktest (net of costs):')
    p1, m1 = backtest(events, panels, np.ones(len(events)), 'primary alone')
    p2, m2 = backtest(events, panels, sizes, 'meta-labeled')

    # Ex-post illustration: lever the meta strategy to the primary's realized
    # vol so the Sharpe edge is visible in return space, costs scaled too.
    lev = p1.std() / p2.std()
    p3 = p2 * lev
    ann = np.sqrt(252)
    curve3 = (1 + p3).cumprod()
    m3 = {'sharpe': ann * p3.mean() / p3.std(),
          'cagr': curve3.iloc[-1] ** (252 / len(p3)) - 1,
          'maxdd': (curve3 / curve3.cummax() - 1).min()}
    print('  %-22s Sharpe %5.2f  CAGR %6.2f%%  MaxDD %6.2f%%   (lev %.1fx)'
          % ('meta, vol-matched', m3['sharpe'], m3['cagr'] * 100,
             m3['maxdd'] * 100, lev))

    plot_backtest({'primary alone': p1, 'meta-labeled': p2,
                   'meta, vol-matched': p3})

    pd.DataFrame({'primary': m1, 'meta': m2,
                  'meta_vol_matched': m3}).to_csv(f'{OUT}/metrics.csv')
    print('\nCharts + metrics written to %s/' % OUT)


if __name__ == '__main__':
    main()
