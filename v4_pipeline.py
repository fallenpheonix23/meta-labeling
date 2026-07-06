"""v4: Tier 1+2+3 upgrades on the meta-labeling strategy.

Tier 1: 10% rolling vol targeting; T-bill (^IRX) yield on idle cash.
Tier 2: ~64-name universe; regime features (SPY trend, breadth, cross-
        sectional momentum rank, 52w-high distance, vol-of-vol); fractional
        differentiation feature (AFML ch. 5); second primary (Bollinger
        mean-reversion) with its own meta-model; HistGradientBoosting
        meta-models instead of RandomForest.
Tier 3: asymmetric-barrier sweep selected on pre-2020 data only; turnover
        buffer (only retrade when target position moves > 5%).

Discipline: every choice (barriers, rules, thresholds) is made on pre-2020
data; 2020+ is reported strictly out-of-sample. Universe is today's liquid
large caps -> survivorship bias inflates longs; noted in README.
"""

import os
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score

from afml import (ewma_vol, cusum_events, triple_barrier, avg_uniqueness,
                  time_decay, PurgedKFold, bet_size)

TICKERS = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'NVDA', 'META', 'INTC', 'AMD',
           'QCOM', 'TXN', 'CSCO', 'ORCL', 'IBM', 'CRM', 'ADBE', 'EBAY',
           'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'AXP', 'V', 'MA', 'BK',
           'USB', 'XOM', 'CVX', 'COP', 'SLB', 'OXY', 'JNJ', 'PFE', 'MRK',
           'UNH', 'ABT', 'LLY', 'BMY', 'AMGN', 'GILD', 'MDT', 'TMO', 'PG',
           'KO', 'PEP', 'WMT', 'COST', 'MCD', 'NKE', 'SBUX', 'HD', 'LOW',
           'TGT', 'DIS', 'CAT', 'DE', 'BA', 'HON', 'GE', 'UNP', 'UPS',
           'LMT', 'NOC', 'MMM', 'FDX', 'EMR', 'T', 'VZ']
START = '2010-06-01'
VOL_SPAN = 100
MIN_PROB = 0.55
COST_BPS = 5.0
BUFFER = 0.05                 # retrade only when |target - held| > 5%
TARGET_VOL, LEV_CAP = 0.10, 4.0
# LEV_CAP scales a very small book (unlevered gross ~6%), so levered gross
# stays ~0.25 of capital — no borrowing. Cap 8 was tried: more CAGR but
# worse Sharpe/MaxDD on the train window too, so 4 stands.
N_SPLITS, EMBARGO_DAYS = 5, 5
TRAIN_END = pd.Timestamp('2019-12-31')
SEED = 42
OUT = 'outputs'
CACHE_PX = f'{OUT}/raw_v4.pkl'
CACHE_EV = f'{OUT}/events_v4.pkl'

FEATURES = ['mom_12_1', 'mom_1m', 'sigma', 'vol_ratio', 'rsi', 'obv_z',
            'vix', 'vix_chg', 'side', 'fd_z', 'xs_rank', 'dist_52w',
            'breadth', 'spy_trend', 'vov', 'z20']
# v4_diag.py verdict (pre-2020, purged CV): the extra regime/frac-diff
# features do NOT help (RF old9 0.568 vs new16 0.565; GB worse), and the
# sweep-chosen asymmetric barriers produced unlearnable labels (AUC < 0.5).
# So the meta-models use the v1 feature set; barriers stay at (2, 2, 10).
FEAT_MOM = ['mom_12_1', 'mom_1m', 'sigma', 'vol_ratio', 'rsi', 'obv_z',
            'vix', 'vix_chg', 'side']
FEAT_MREV = FEAT_MOM + ['z20']
BARRIERS = (2.0, 2.0, 10)

BARRIER_GRID = [(2.0, 2.0, 10), (3.0, 2.0, 10), (3.0, 1.5, 15),
                (2.5, 2.0, 15), (1.5, 3.0, 10)]
MREV_HOLD = 5                 # mean-reversion trades are short-horizon
MREV_MIN_TRAIN_SHARPE = 0.3   # book must earn this pre-2020 to be included


# ----------------------------------------------------------------- data layer

def load_prices():
    if os.path.exists(CACHE_PX):
        with open(CACHE_PX, 'rb') as f:
            return pickle.load(f)
    print('Downloading %d tickers + SPY/VIX/IRX ...' % len(TICKERS))
    px = yf.download(TICKERS, start=START, auto_adjust=True, progress=False)
    aux = yf.download(['SPY', '^VIX', '^IRX'], start=START,
                      auto_adjust=True, progress=False)['Close']
    data = (px['Close'], px['Volume'], aux['SPY'].squeeze(),
            aux['^VIX'].squeeze(), aux['^IRX'].squeeze())
    with open(CACHE_PX, 'wb') as f:
        pickle.dump(data, f)
    return data


# ------------------------------------------------------------------- features

def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def obv_z(close, volume, n=60):
    obv = (np.sign(close.diff()).fillna(0) * volume).cumsum()
    return (obv - obv.rolling(n).mean()) / obv.rolling(n).std()


def fracdiff(close, d=0.4, window=60):
    """Fixed-width-window fractional differentiation of log price
    (AFML ch. 5), z-scored over a trailing year."""
    w = [1.0]
    for k in range(1, window):
        w.append(-w[-1] * (d - k + 1) / k)
    w = np.array(w[::-1])
    fd = np.log(close).rolling(window).apply(lambda a: np.dot(w, a), raw=True)
    return (fd - fd.rolling(252).mean()) / fd.rolling(252).std()


def market_frames(closes, spy):
    ma200 = closes.rolling(200).mean()
    breadth = (closes > ma200).sum(axis=1) / closes.notna().sum(axis=1)
    spy_trend = spy / spy.rolling(200).mean() - 1
    xs_rank = (closes.shift(21) / closes.shift(252) - 1).rank(
        axis=1, pct=True)
    return breadth, spy_trend, xs_rank


def prep_panels(closes, volumes, spy, vix):
    breadth, spy_trend, xs_rank = market_frames(closes, spy)
    panels = {}
    for tk in TICKERS:
        close = closes[tk].dropna()
        if len(close) < 400:
            continue
        volume = volumes[tk].reindex(close.index)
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
        f['fd_z'] = fracdiff(close)
        f['xs_rank'] = xs_rank[tk].reindex(close.index)
        f['dist_52w'] = close / close.rolling(252).max() - 1
        f['breadth'] = breadth.reindex(close.index).ffill()
        f['spy_trend'] = spy_trend.reindex(close.index).ffill()
        f['vov'] = f['sigma'].pct_change().rolling(20).std()
        ma20 = close.rolling(20).mean()
        f['z20'] = (close - ma20) / close.rolling(20).std()

        side_mom = np.sign(f['mom_12_1'])
        side_mrev = pd.Series(
            np.where(f['z20'].abs() > 1, -np.sign(f['z20']), 0),
            index=close.index)
        t_events = cusum_events(close, f['sigma'])
        t_events = t_events[t_events >= close.index[
            min(260, len(close) - 1)]]
        panels[tk] = dict(close=close, feats=f, side_mom=side_mom,
                          side_mrev=side_mrev, t_events=t_events)
    return panels


# ---------------------------------------------------------------- event books

def build_book(panels, side_key, pt, sl, hold, feats_list=FEATURES):
    out = []
    for tk, p in panels.items():
        ev = triple_barrier(p['close'], p['t_events'], p[side_key],
                            p['feats']['sigma'], pt, sl, hold)
        if not len(ev):
            continue
        ev = ev.drop(columns=['trgt']).join(p['feats'], how='inner')
        ev['ticker'] = tk
        uniq = avg_uniqueness(p['close'].index, ev.index, ev['t1'])
        ev['w'] = uniq * time_decay(uniq, ev['t1'])
        out.append(ev)
    events = pd.concat(out).sort_index(kind='stable')
    return events.dropna(subset=list(feats_list) + ['ybin'])


def make_model(fast=False):
    rf = RandomForestClassifier(
        n_estimators=150 if fast else 250, max_features='sqrt',
        min_weight_fraction_leaf=0.02, class_weight='balanced_subsample',
        random_state=SEED, n_jobs=-1)
    if fast:
        return rf
    return CalibratedClassifierCV(rf, method='sigmoid', cv=3)


def oof_probs(events, feats_list=FEATURES, n_splits=N_SPLITS, fast=False,
              verbose=True):
    X = events[feats_list].values
    y = events['ybin'].values
    w = events['w'].values
    pkf = PurgedKFold(n_splits, t0=events.index, t1=events['t1'],
                      embargo_days=EMBARGO_DAYS)
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(pkf.split(X)):
        m = make_model(fast)
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        if verbose:
            print('    fold %d AUC %.3f'
                  % (k + 1, roc_auc_score(y[te], oof[te])))
    return oof


# ------------------------------------------------------------------ positions

def positions_matrix(events, sizes, closes):
    """Per-ticker target positions: each event holds side*size over (t0,t1]."""
    P = pd.DataFrame(0.0, index=closes.index, columns=list(closes.columns))
    for tk, ev in events.groupby('ticker'):
        sz = sizes[events['ticker'] == tk]
        col = np.zeros(len(closes.index))
        i0 = closes.index.searchsorted(ev.index)
        i1 = closes.index.searchsorted(ev['t1'])
        for a, b, s, z in zip(i0, i1, ev['side'].values, sz):
            if z > 0:
                col[a:b] += s * z
        P[tk] = np.clip(col, -1, 1)
    return P


def apply_buffer(P, buffer=BUFFER):
    """Only retrade a name when the target moves > buffer from held."""
    V = P.values
    H = np.zeros_like(V)
    held = np.zeros(V.shape[1])
    for t in range(V.shape[0]):
        move = np.abs(V[t] - held) > buffer
        held = np.where(move, V[t], held)
        held = np.where(V[t] == 0.0, 0.0, held)   # always flatten to zero
        H[t] = held
    return pd.DataFrame(H, index=P.index, columns=P.columns)


def book_returns(P, rets, cost_bps=COST_BPS):
    n_live = rets.notna().sum(axis=1).clip(lower=1)
    gross = (P.shift(1) * rets).sum(axis=1) / n_live
    turn = P.diff().abs().sum(axis=1) / n_live
    return gross - turn * cost_bps / 1e4


def vol_target_port(P, rets, rf_daily):
    """Scale combined positions to TARGET_VOL using trailing realized vol;
    credit T-bill yield on idle cash (debit on leverage > 1 gross)."""
    n_live = rets.notna().sum(axis=1).clip(lower=1)
    raw = (P.shift(1) * rets).sum(axis=1) / n_live
    vol = (raw.ewm(span=60).std() * np.sqrt(252)).clip(lower=1e-4)
    lev = (TARGET_VOL / vol).clip(0, LEV_CAP).fillna(0)
    Pl = P.mul(lev, axis=0)
    gross_ret = (Pl.shift(1) * rets).sum(axis=1) / n_live
    turn = Pl.diff().abs().sum(axis=1) / n_live
    gross_exp = Pl.abs().sum(axis=1) / n_live
    cash_frac = (1 - gross_exp.shift(1)).clip(upper=1)
    net = gross_ret - turn * COST_BPS / 1e4 + cash_frac * rf_daily.shift(1)
    return net.fillna(0), lev


def metrics(port, rf_daily, label):
    port = port.dropna()
    ann = np.sqrt(252)
    sharpe = ann * port.mean() / port.std()
    ex = port - rf_daily.reindex(port.index).fillna(0)
    sharpe_ex = ann * ex.mean() / ex.std()
    curve = (1 + port).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    cagr = curve.iloc[-1] ** (252 / len(port)) - 1
    print('  %-30s Sharpe %5.2f (excess %.2f)  CAGR %6.2f%%  MaxDD %6.2f%%'
          % (label, sharpe, sharpe_ex, cagr * 100, dd * 100))
    return {'sharpe': sharpe, 'sharpe_ex': sharpe_ex, 'cagr': cagr,
            'maxdd': dd}


# ------------------------------------------------------------------- pipeline

def sweep_barriers(panels, closes, rets):
    """Pick (pt, sl, hold) by momentum-book Sharpe on pre-2020 data only."""
    print('\nBarrier sweep (pre-2020 momentum book, fast CV):')
    best, best_sh = None, -np.inf
    for pt, sl, hold in BARRIER_GRID:
        ev = build_book(panels, 'side_mom', pt, sl, hold)
        ev = ev[ev.index <= TRAIN_END]
        oof = oof_probs(ev, n_splits=3, fast=True, verbose=False)
        sizes = bet_size(oof, MIN_PROB)
        P = apply_buffer(positions_matrix(ev, sizes, closes))
        port = book_returns(P, rets)
        port = port[(port.index >= ev.index.min())
                    & (port.index <= TRAIN_END)]
        sh = np.sqrt(252) * port.mean() / port.std()
        print('  pt=%.1f sl=%.1f hold=%2d  ->  train Sharpe %5.2f  (%d events)'
              % (pt, sl, hold, sh, len(ev)))
        if sh > best_sh:
            best, best_sh = (pt, sl, hold), sh
    print('  chosen: pt=%.1f sl=%.1f hold=%d' % best)
    return best


def boosted_sizes(events, oof):
    """v3 forensic rules (validated OOS earlier): rsi<30 x2, prob>=0.60 x1.5."""
    sz = bet_size(oof, MIN_PROB)
    mult = np.ones(len(events))
    mult[events['rsi'].values < 30] *= 2.0
    mult[oof >= 0.60] *= 1.5
    return np.clip(sz * mult, 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    closes, volumes, spy, vix, irx = load_prices()
    closes = closes[[t for t in TICKERS if t in closes.columns]]
    rets = closes.pct_change()
    rf_daily = (irx.reindex(closes.index).ffill() / 100 / 252).fillna(0)

    pt, sl, hold = BARRIERS
    panels = None
    books = {}
    for key, side_key, feats, hd in [
            ('mom', 'side_mom', FEAT_MOM, hold),
            ('mrev', 'side_mrev', FEAT_MREV, MREV_HOLD)]:
        cache = f'{OUT}/book_{key}_v41.pkl'
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                books[key] = pickle.load(f)
            print('Loaded cached %s book' % key)
            continue
        if panels is None:
            pcache = f'{OUT}/panels_v4.pkl'
            if os.path.exists(pcache):
                with open(pcache, 'rb') as f:
                    panels = pickle.load(f)
            else:
                panels = prep_panels(closes, volumes, spy, vix)
                with open(pcache, 'wb') as f:
                    pickle.dump(panels, f)
            print('Panels ready: %d tickers' % len(panels))
        print('%s book (pt=%.1f sl=%.1f hold=%d), purged CV:'
              % (key, pt, sl, hd))
        ev = build_book(panels, side_key, pt, sl, hd, feats)
        print('  %d events, base rate %.3f' % (len(ev), ev['ybin'].mean()))
        oof = oof_probs(ev, feats)
        books[key] = (ev, oof)
        with open(cache, 'wb') as f:
            pickle.dump(books[key], f)
    ev_mom, oof_mom = books['mom']
    ev_mrev, oof_mrev = books['mrev']

    print('\nMeta AUC (purged OOF): momentum %.3f   mean-reversion %.3f'
          % (roc_auc_score(ev_mom['ybin'], oof_mom),
             roc_auc_score(ev_mrev['ybin'], oof_mrev)))

    P_mom = apply_buffer(positions_matrix(
        ev_mom, boosted_sizes(ev_mom, oof_mom), closes))
    P_mrev = apply_buffer(positions_matrix(
        ev_mrev, bet_size(oof_mrev, MIN_PROB), closes))

    start = ev_mom.index.min()
    r_mom = book_returns(P_mom, rets)[lambda s: s.index >= start]
    r_mrev = book_returns(P_mrev, rets)[lambda s: s.index >= start]

    # Include the mean-reversion book only if it earned its keep pre-2020.
    tr = r_mrev[r_mrev.index <= TRAIN_END]
    mrev_train_sh = np.sqrt(252) * tr.mean() / tr.std()
    use_mrev = mrev_train_sh > MREV_MIN_TRAIN_SHARPE
    print('\nMean-rev book pre-2020 Sharpe %.2f -> %s'
          % (mrev_train_sh, 'included 50/50' if use_mrev
             else 'EXCLUDED (below %.1f gate)' % MREV_MIN_TRAIN_SHARPE))
    P_comb = 0.5 * P_mom + 0.5 * P_mrev if use_mrev else P_mom

    port_v4, lev = vol_target_port(P_comb, rets, rf_daily)
    port_v4 = port_v4[port_v4.index >= start]

    print('\n=== v4.1 results (net of %g bps/side) ===' % COST_BPS)
    metrics(r_mom, rf_daily, 'momentum book (unlevered)')
    metrics(r_mrev, rf_daily, 'mean-rev book (unlevered)')
    m_full = metrics(port_v4, rf_daily, 'v4 combined + vol target')
    print('Out-of-sample only (2020+; all choices made pre-2020):')
    m_oos = metrics(port_v4[port_v4.index > TRAIN_END], rf_daily,
                    'v4 OOS 2020+')
    print('Reference v3 (10 tickers): full Sharpe 0.83 / CAGR 4.8%%, '
          'OOS Sharpe 0.98 / CAGR 7.3%%')
    print('Avg leverage %.2fx   avg gross exposure %.2f'
          % (lev[lev.index >= start].mean(),
             (P_comb.mul(lev, axis=0).abs().sum(axis=1)
              / rets.notna().sum(axis=1).clip(lower=1))
             [lambda s: s.index >= start].mean()))

    fig, ax = plt.subplots(figsize=(11, 5))
    for p, lab, c in [(r_mom, 'momentum book', '#8d99ae'),
                      (r_mrev, 'mean-rev book', '#e9c46a'),
                      (port_v4, 'v4 combined + vol target', '#2a9d8f')]:
        ax.plot((1 + p).cumprod(), label=lab, color=c)
    ax.axvline(TRAIN_END, color='k', ls='--', lw=0.8)
    ax.set_yscale('log')
    ax.legend()
    ax.set_title('v4 — %d names, two primaries, vol-targeted (net of costs)'
                 % closes.shape[1])
    fig.tight_layout()
    fig.savefig(f'{OUT}/v4_backtest.png', dpi=130)

    pd.DataFrame({'v4_full': m_full, 'v4_oos': m_oos}).to_csv(
        f'{OUT}/v4_metrics.csv')
    print('\nSaved outputs/v4_backtest.png, outputs/v4_metrics.csv')


if __name__ == '__main__':
    main()
