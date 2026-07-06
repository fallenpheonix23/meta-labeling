"""Core machinery from Advances in Financial Machine Learning (de Prado).

Implements: EWMA volatility targets, the symmetric CUSUM event filter,
triple-barrier labeling, meta-labels, average-uniqueness sample weights,
time-decay weights, purged k-fold CV with embargo, and probability bet sizing.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------- volatility

def ewma_vol(close, span=100):
    """Daily EWMA volatility of simple returns (AFML snippet 3.1)."""
    return close.pct_change().ewm(span=span).std()


# --------------------------------------------------------------- CUSUM filter

def cusum_events(close, h):
    """Symmetric CUSUM filter (AFML snippet 2.4) with a dynamic threshold.

    close : price series.  h : threshold series aligned to close (e.g. EWMA
    vol, in return units).  Returns the DatetimeIndex of sampled event times.
    """
    ret = np.log(close).diff().values
    hv = h.reindex(close.index).values
    events, s_pos, s_neg = [], 0.0, 0.0
    for i in range(1, len(ret)):
        r, thresh = ret[i], hv[i]
        if not np.isfinite(r) or not np.isfinite(thresh) or thresh <= 0:
            continue
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_pos > thresh:
            events.append(i)
            s_pos = 0.0
        elif s_neg < -thresh:
            events.append(i)
            s_neg = 0.0
    return close.index[events]


# ------------------------------------------------------------- triple barrier

def triple_barrier(close, t_events, side, sigma, pt_mult=2.0, sl_mult=2.0,
                   max_hold=10):
    """Triple-barrier labels for events with a known side (AFML ch. 3).

    For each event t0: profit-take at +pt_mult*sigma_t0, stop-loss at
    -sl_mult*sigma_t0 (both on the side-adjusted return), vertical barrier
    max_hold trading days out.

    Returns a DataFrame indexed by t0 with columns:
      t1     : barrier touch time
      ret    : raw price return t0 -> t1
      side   : primary-model side (+1/-1)
      touch  : +1 profit-take, -1 stop-loss, 0 time barrier (side-adjusted)
      ybin   : meta-label, 1 if side * ret > 0 else 0
      trgt   : sigma at t0 (barrier half-width in return units)
    """
    idx = close.index
    px = close.values
    out = []
    for t0 in t_events:
        i0 = idx.get_loc(t0)
        s = side.loc[t0]
        sg = sigma.loc[t0]
        if not np.isfinite(s) or s == 0 or not np.isfinite(sg) or sg <= 0:
            continue
        i_vert = min(i0 + max_hold, len(idx) - 1)
        if i_vert <= i0:
            continue
        path = px[i0 + 1:i_vert + 1] / px[i0] - 1.0
        adj = s * path
        hit_pt = np.nonzero(adj >= pt_mult * sg)[0]
        hit_sl = np.nonzero(adj <= -sl_mult * sg)[0]
        first_pt = hit_pt[0] if len(hit_pt) else np.inf
        first_sl = hit_sl[0] if len(hit_sl) else np.inf
        if first_pt < first_sl:
            i1, touch = i0 + 1 + int(first_pt), 1
        elif first_sl < first_pt:
            i1, touch = i0 + 1 + int(first_sl), -1
        elif np.isfinite(first_pt):          # same bar: conservative = stop
            i1, touch = i0 + 1 + int(first_sl), -1
        else:
            i1, touch = i_vert, 0
        ret = px[i1] / px[i0] - 1.0
        out.append((t0, idx[i1], ret, s, touch, int(s * ret > 0), sg))
    cols = ['t0', 't1', 'ret', 'side', 'touch', 'ybin', 'trgt']
    return pd.DataFrame(out, columns=cols).set_index('t0')


# ------------------------------------------------------------- sample weights

def avg_uniqueness(bar_index, t0, t1):
    """Average uniqueness of each event = mean over its lifespan of
    1 / (number of concurrent events)  (AFML snippets 4.1-4.2)."""
    conc = np.zeros(len(bar_index))
    i0 = bar_index.searchsorted(t0)
    i1 = bar_index.searchsorted(t1)
    for a, b in zip(i0, i1):
        conc[a:b + 1] += 1
    uniq = np.empty(len(t0))
    for k, (a, b) in enumerate(zip(i0, i1)):
        uniq[k] = np.mean(1.0 / conc[a:b + 1])
    return uniq


def time_decay(uniqueness, t1, last_w=0.5):
    """Linear time-decay on cumulative uniqueness (AFML snippet 4.11).
    Oldest observation gets weight last_w, newest gets 1."""
    order = np.argsort(t1.values)
    cum = np.empty(len(uniqueness))
    cum[order] = np.cumsum(uniqueness[order])
    tot = cum.max()
    slope = (1.0 - last_w) / tot
    w = last_w + slope * cum
    return np.clip(w, 0, None)


# ----------------------------------------------------------------- purged CV

class PurgedKFold:
    """K-fold CV for overlapping labels (AFML ch. 7).

    Events must be sorted by t0.  Each test fold is a contiguous time block;
    training events whose [t0, t1] window overlaps the test block are purged,
    and an embargo of `embargo_days` calendar-ish trading days is applied
    after the test block.
    """

    def __init__(self, n_splits=5, t0=None, t1=None, embargo_days=5):
        self.n_splits = n_splits
        self.t0 = pd.Series(t0).reset_index(drop=True)
        self.t1 = pd.Series(t1).reset_index(drop=True)
        self.embargo_days = embargo_days

    def split(self, X, y=None, groups=None):
        n = len(self.t0)
        indices = np.arange(n)
        for test_idx in np.array_split(indices, self.n_splits):
            test_start = self.t0.iloc[test_idx[0]]
            test_end = self.t1.iloc[test_idx].max()
            embargo_end = test_end + pd.tseries.offsets.BDay(self.embargo_days)
            keep = (self.t1 < test_start) | (self.t0 > embargo_end)
            train_idx = np.setdiff1d(indices[keep.values], test_idx)
            yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


# ----------------------------------------------------------------- bet sizing

def bet_size(prob, min_prob=0.5):
    """AFML ch. 10: z = (p - 1/2) / sqrt(p (1-p)),  size = 2 Phi(z) - 1.
    Probabilities below min_prob produce size 0 (no bet)."""
    p = np.asarray(prob, dtype=float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = (p - 0.5) / np.sqrt(p * (1 - p))
    size = 2 * norm.cdf(z) - 1
    size[np.asarray(prob) < min_prob] = 0.0
    return size
