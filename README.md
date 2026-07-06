# Meta-Labeling — de Prado's *Advances in Financial Machine Learning*, built and stress-tested

Triple-barrier labeling, purged cross-validation, a two-stage ML model
(signal + bet sizing), trade forensics, and a scaled-up multi-strategy
version — all on real daily stock data, net of trading costs.

## What we did, in plain English

**The idea.** A simple momentum rule ("buy stocks that went up over the last
year") is right only slightly more than half the time. Instead of trying to
invent a better signal, we trained a *second* machine-learning model whose
only job is to answer: **"given today's conditions, is the momentum signal
likely to be right this time?"** When that model is confident, we bet
bigger; when it isn't, we skip the trade entirely. The first model picks the
*direction*, the second picks the *size*. That's meta-labeling.

**How a trade gets its label.** Every trade is boxed in by three barriers:
a profit-take above, a stop-loss below (both scaled to how volatile the
stock currently is), and a time limit of 10 days. Whichever gets hit first
decides whether the trade counted as a win or a loss. That's the
triple-barrier method.

**Why the cross-validation is special.** Trades overlap in time, so naive
ML testing leaks information from the future into training — your test
scores look better than reality. We use *purged* cross-validation: any
training trade whose window overlaps the test period is thrown out, plus an
embargo period after it. We measured the difference: naive testing inflates
the model's score from 0.556 to 0.583 AUC. That gap is pure self-deception,
and most published backtests have it.

**Trade forensics.** We took the 500 biggest winning trades and 500 biggest
losers (from pre-2020 data only), looked for patterns, and found a real
one: trades entered when a stock was short-term oversold (RSI < 30) but
still in a long-term uptrend won 67% of the time at ~3× the average profit.
We doubled the bet size on those. The pattern held up on unseen 2020+ data
(1.88%/trade vs 0.71% baseline).

**Scaling it up (v4.1).** We then widened the universe from 10 to 69 large
caps, added a second independent strategy (buy short-term overreactions,
with its own meta-model), only traded when positions changed meaningfully
(to cut costs), scaled the whole portfolio to a steady 10% volatility, and
credited T-bill interest on idle cash — since the strategy sits mostly in
cash waiting for good setups.

**What honestly *didn't* work.** Every idea was tested on pre-2020 data
with 2020+ held out. Several fashionable ones failed: fractional
differentiation and market-regime features added nothing; gradient boosting
was no better than a random forest; an "optimized" asymmetric barrier
config from a parameter sweep produced labels the model literally couldn't
learn (worse than a coin flip) and was rejected. Roughly half of what we
tried went in the bin — that's the realistic shape of quant research, and
the failures are documented in `v4_diag.py`.

## Results

All figures are net of 5 bps/side trading costs. "OOS 2020+" means strictly
out-of-sample: every rule, threshold, and parameter was chosen using
pre-2020 data only.

| Version | What it is | Sharpe (full) | CAGR (full) | MaxDD (full) | Sharpe OOS | CAGR OOS |
|---|---|---|---|---|---|---|
| Primary alone | 12-1 momentum, no meta-model, 10 names | 0.77 | 10.6% | −33.2% | — | — |
| v1 meta | + meta-model bet sizing | 0.81 | 3.3% | −8.8% | 1.00 | 5.3% |
| v2 | + all forensic rules | 0.82 | 4.3% | −8.6% | 0.94 | 6.4% |
| v3 | + winner-boost rules only | 0.83 | 4.8% | −8.8% | 0.98 | 7.3% |
| **v4.1** | 69 names, 2 strategies, vol-targeted, cash yield | **0.84** | **5.8%** | −12.0% | **1.04** | **8.3%** |

The one-line story: the raw momentum signal earns 10.6%/yr but with a
gut-wrenching −33% drawdown. Meta-labeling keeps most of the risk-adjusted
performance while cutting the worst drawdown to single digits, and the
scaled-up v4.1 gets the return back up to 8.3%/yr out-of-sample at a −9.5%
OOS max drawdown, with an OOS Sharpe above 1.

Key model diagnostics: meta-model purged out-of-fold AUC 0.554 (momentum)
and 0.554 (mean-reversion) — a small edge, which is normal here; the profit
comes from compounding a slim filter, not from a crystal ball.

## Pipeline detail

1. **Data** — daily prices via yfinance since 2010 (+ VIX, SPY, ^IRX).
2. **Events** — symmetric CUSUM filter (AFML ch. 2), threshold = EWMA vol.
3. **Primary models** — 12-1 momentum (sign → side); v4.1 adds Bollinger
   20d mean-reversion (hold 5d), gated on its pre-2020 Sharpe (0.75 → in).
4. **Triple barrier** (ch. 3) — ±2σ profit-take/stop, 10-day vertical.
5. **Sample weights** (ch. 4) — average uniqueness × linear time decay.
6. **Purged k-fold CV + 5-day embargo** (ch. 7) — also compared against
   shuffled KFold to quantify the leakage gap.
7. **Meta-models** — calibrated RandomForest; features: 12-1 and 1-month
   momentum, EWMA vol, vol ratio, RSI(14), OBV z-score, VIX level/change,
   side (+ Bollinger z for the mean-rev book).
8. **Bet sizing** (ch. 10) — size = 2·Φ((p−½)/√(p(1−p)))−1, no bet below
   p = 0.55; forensic boosts: RSI<30 ×2, p≥0.60 ×1.5.
9. **Portfolio** — equal-weight across names, 5% turnover buffer, 10% vol
   target (leverage cap 4×; levered gross ≈ 0.25 of capital, so no actual
   borrowing), T-bill yield on idle cash.

## Run it

```
python3 -m venv .venv
./.venv/bin/pip install yfinance scikit-learn shap pandas numpy matplotlib scipy
./.venv/bin/python run_pipeline.py      # v1: labels, purged CV, SHAP, backtest
./.venv/bin/python trade_forensics.py   # winners/losers analysis, v2/v3
./.venv/bin/python v4_pipeline.py       # v4.1: full multi-strategy version
```

Charts and metrics land in `outputs/`.

## Files

- `afml.py` — library: EWMA vol, CUSUM filter, triple barrier, uniqueness +
  time-decay weights, `PurgedKFold`, bet sizing.
- `run_pipeline.py` — v1 end-to-end pipeline and charts.
- `trade_forensics.py` — 500-winner/500-loser analysis, v2/v3 backtests.
- `v4_pipeline.py` — 69-name, two-primary, vol-targeted version.
- `v4_diag.py` — the controlled diagnostic behind the v4.1 design choices.

## Honest caveats

- The 69-name universe is *today's* liquid large caps → survivorship bias
  flatters long-side results. Fixing it needs point-in-time constituents.
- Purged CV out-of-fold probabilities are standard AFML practice but not a
  true walk-forward; the 2020+ OOS split is the cleaner claim.
- The vol-matched v1 illustration and the v3-over-v2 choice each used one
  ex-post look; flagged where they occur.
- No deflated Sharpe / PBO yet (AFML ch. 11–14) — the natural next step.
