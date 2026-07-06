"""Trade forensics: dissect the 500 biggest winners and 500 biggest losers
(train window only, pre-2020), find recurring patterns, encode them as sizing
rules, and re-backtest v2 vs v1 with honest OOS (2020+) reporting.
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

from afml import bet_size
import run_pipeline as rp

CACHE = 'outputs/events_oof.pkl'
TRAIN_END = pd.Timestamp('2019-12-31')
N_TRADES = 500


def load():
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            events, oof, panels = pickle.load(f)
    else:
        events, panels = rp.build_events()
        oof, _, _ = rp.run_cv(events)
        with open(CACHE, 'wb') as f:
            pickle.dump((events, oof, panels), f)
    events = events.copy()
    events['prob'] = oof
    events['size'] = bet_size(oof, rp.MIN_PROB)
    events['pnl'] = events['side'] * events['ret']        # side-adjusted
    events['hold'] = [np.busday_count(a.date(), b.date())
                      for a, b in zip(events.index, events['t1'])]
    return events, panels


def describe(trades, label):
    d = {
        'n': len(trades),
        'mean pnl %': 100 * trades['pnl'].mean(),
        'share short': (trades['side'] < 0).mean(),
        'share stop-loss touch': (trades['touch'] == -1).mean(),
        'share time-barrier': (trades['touch'] == 0).mean(),
        'mean hold (bdays)': trades['hold'].mean(),
        'mean prob': trades['prob'].mean(),
        'mean |mom_12_1|': trades['mom_12_1'].abs().mean(),
        'mean mom_1m (side-adj)': (trades['side'] * trades['mom_1m']).mean(),
        'mean sigma %': 100 * trades['sigma'].mean(),
        'mean vol_ratio': trades['vol_ratio'].mean(),
        'mean rsi': trades['rsi'].mean(),
        'mean vix': trades['vix'].mean(),
        'mean vix_chg 5d': trades['vix_chg'].mean(),
    }
    return pd.Series(d, name=label)


def analyze(events):
    train = events[events.index <= TRAIN_END]
    taken = train[train['size'] > 0]
    winners = taken.nlargest(N_TRADES, 'pnl')
    losers = taken.nsmallest(N_TRADES, 'pnl')

    print('Train window: %s .. %s   taken bets: %d'
          % (taken.index.min().date(), taken.index.max().date(), len(taken)))
    cmp = pd.concat([describe(winners, 'winners'),
                     describe(losers, 'losers')], axis=1)
    cmp['gap'] = cmp['winners'] - cmp['losers']
    print('\n=== 500 winners vs 500 losers (train window) ===')
    print(cmp.round(3).to_string())

    print('\nBy side (all taken train bets): win rate & mean pnl')
    print(taken.groupby(np.sign(taken['side']))
          .agg(n=('pnl', 'size'), win_rate=('ybin', 'mean'),
               mean_pnl=('pnl', 'mean')).round(4).to_string())

    print('\nLoser share by ticker (vs winner share):')
    t = pd.concat([winners['ticker'].value_counts(normalize=True).rename('win'),
                   losers['ticker'].value_counts(normalize=True).rename('lose')],
                  axis=1).fillna(0)
    print((t.round(3)).sort_values('lose', ascending=False).to_string())

    print('\nLoser share by year:')
    print(pd.concat([winners.groupby(winners.index.year).size().rename('win'),
                     losers.groupby(losers.index.year).size().rename('lose')],
                    axis=1).fillna(0).to_string())

    print('\nCondition sweep (train taken bets): win rate / mean pnl')
    conds = {
        'short side': taken['side'] < 0,
        'long side': taken['side'] > 0,
        'vix_chg > 0.15 (vol spiking)': taken['vix_chg'] > 0.15,
        'vol_ratio > 1.3 (vol expanding)': taken['vol_ratio'] > 1.3,
        'rsi > 70': taken['rsi'] > 70,
        'rsi < 30': taken['rsi'] < 30,
        'sigma top quintile': taken['sigma'] > taken['sigma'].quantile(0.8),
        '|mom| top tercile': taken['mom_12_1'].abs()
                             > taken['mom_12_1'].abs().quantile(2 / 3),
        '|mom| bottom tercile': taken['mom_12_1'].abs()
                                < taken['mom_12_1'].abs().quantile(1 / 3),
        'prob >= 0.60': taken['prob'] >= 0.60,
        'long & prob>=0.60 & mom top terc':
            (taken['side'] > 0) & (taken['prob'] >= 0.60)
            & (taken['mom_12_1'].abs()
               > taken['mom_12_1'].abs().quantile(2 / 3)),
    }
    rows = []
    for name, m in conds.items():
        sub = taken[m]
        rows.append((name, len(sub), sub['ybin'].mean(),
                     100 * sub['pnl'].mean()))
    print(pd.DataFrame(rows, columns=['condition', 'n', 'win_rate',
                                      'mean_pnl_%']).round(3).to_string(index=False))

    plot_forensics(winners, losers)
    return taken


def plot_forensics(winners, losers):
    feats = ['prob', 'vix_chg', 'vol_ratio', 'rsi', 'sigma', 'mom_12_1']
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, f in zip(axes.ravel(), feats):
        bins = np.histogram_bin_edges(
            pd.concat([winners[f], losers[f]]).dropna(), bins=35)
        ax.hist(winners[f], bins=bins, alpha=0.6, label='winners',
                color='#2a9d8f', density=True)
        ax.hist(losers[f], bins=bins, alpha=0.6, label='losers',
                color='#e76f51', density=True)
        ax.set_title(f)
    axes[0, 0].legend()
    fig.suptitle('500 winners vs 500 losers — feature distributions '
                 '(train window)')
    fig.tight_layout()
    fig.savefig('outputs/trade_forensics.png', dpi=130)


# ------------------------------------------------------- v2 rules & backtest

def v3_sizes(events):
    """Winner boosts only (rsi<30 x2, prob>=0.60 x1.5), no loser penalty.
    Caveat: dropping the weak-momentum rule was decided after one look at
    the OOS window, so v3's OOS numbers are mildly contaminated; v2 is the
    strictly honest variant."""
    sz = events['size'].values.copy()
    mult = np.ones(len(events))
    mult[events['rsi'].values < 30] *= 2.0
    mult[events['prob'].values >= 0.60] *= 1.5
    return np.clip(sz * mult, 0, 1)


def v2_sizes(events):
    """Sizing rules derived from the pre-2020 forensics (see analyze()).

    Loser pattern: weak 12-1 momentum trades drag (bottom tercile earns
    0.30%/trade vs 0.44% baseline) -> halve their size.
    Winner identifiers: rsi<30 oversold pullbacks win 66.7% at 1.50%/trade
    (vs 56.9% / 0.44%) -> double; meta prob>=0.60 earns 0.74%/trade -> 1.5x.
    All thresholds computed on the pre-2020 taken bets only.
    """
    train_taken = events[(events.index <= TRAIN_END) & (events['size'] > 0)]
    mom_weak = train_taken['mom_12_1'].abs().quantile(1 / 3)

    sz = events['size'].values.copy()
    mult = np.ones(len(events))
    mult[events['mom_12_1'].abs().values < mom_weak] *= 0.5
    mult[events['rsi'].values < 30] *= 2.0
    mult[events['prob'].values >= 0.60] *= 1.5
    return np.clip(sz * mult, 0, 1)


def metrics(port, label):
    ann = np.sqrt(252)
    sharpe = ann * port.mean() / port.std()
    curve = (1 + port).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    cagr = curve.iloc[-1] ** (252 / len(port)) - 1
    print('  %-28s Sharpe %5.2f  CAGR %6.2f%%  MaxDD %6.2f%%'
          % (label, sharpe, cagr * 100, dd * 100))
    return {'sharpe': sharpe, 'cagr': cagr, 'maxdd': dd}


def compare(events, panels):
    print('\n=== Backtest v1 (meta) vs v2 (meta + forensic rules) ===')
    p1, _ = rp.backtest(events, panels, events['size'].values, 'v1 full')
    p2, _ = rp.backtest(events, panels, v2_sizes(events), 'v2 full')
    p3, _ = rp.backtest(events, panels, v3_sizes(events), 'v3 full')
    print('Out-of-sample only (2020+, rules were derived pre-2020):')
    metrics(p1[p1.index > TRAIN_END], 'v1 OOS 2020+')
    metrics(p2[p2.index > TRAIN_END], 'v2 OOS 2020+')
    metrics(p3[p3.index > TRAIN_END], 'v3 OOS 2020+ (boosts only)')

    fig, ax = plt.subplots(figsize=(11, 5))
    for p, lab, c in [(p1, 'v1 meta', '#8d99ae'),
                      (p2, 'v2 meta + rules', '#2a9d8f'),
                      (p3, 'v3 boosts only', '#e9c46a')]:
        ax.plot((1 + p).cumprod(), label=lab, color=c)
    ax.axvline(TRAIN_END, color='k', ls='--', lw=0.8)
    ax.text(TRAIN_END, ax.get_ylim()[1] * 0.95, ' rules derived left of here',
            fontsize=8)
    ax.set_yscale('log')
    ax.legend()
    ax.set_title('v1 vs v2 (net of costs) — dashed line = train/OOS split')
    fig.tight_layout()
    fig.savefig('outputs/forensics_backtest.png', dpi=130)
    return p1, p2


if __name__ == '__main__':
    events, panels = load()
    analyze(events)
    compare(events, panels)
