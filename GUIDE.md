# Guide

A step-by-step walkthrough of this project: setup, your first run, what
every part of the output means, training and honestly evaluating the ML
model, comparing strategies, tuning risk controls, and running it day to day
as a paper-trading habit. For a quick command reference, see `README.md`
instead - this document is the "explain it like I'm new here" version.

## 1. Setup

```
py -3.11 -m venv .venv
./.venv/Scripts/pip install -r requirements.txt
```

Use Python 3.11, not whatever is newest on your machine. `statsmodels` and
`scikit-learn` ship prebuilt wheels for 3.11 that are much smoother on
Windows than on a brand-new Python release, which may not have wheels yet
and would force a slow/fragile source build.

If you'd rather not type those two commands, run `./setup.ps1` - it does
the same thing, then walks you through your first `run`.

## 2. Your first run

```
./.venv/Scripts/python -m algotrading run --capital 10000
```

This is the entire pipeline in one command, using the built-in 20-ticker
default universe. Here's what each section of the output means:

### Candidates & Signals

```
Ticker       Price  Signal   Rule    ML  Score   RSI14   Mom63d
KO           89.46     buy    buy     -    3.0    58.0    12.0%
```

- **Ticker/Price** - the current price of a candidate that survived
  screening (liquid enough, affordable given your capital).
- **Rule** - the rule-based signal: a score built from RSI, MACD, trend
  (price vs. its 50-day average), and 63-day momentum. Score ≥2 is "buy",
  ≤-2 is "sell", otherwise "hold".
- **ML** - the trained classifier's predicted direction (`up`/`down`), or
  `-` if no model has been trained yet (see step 3).
- **Signal** - the *final* signal actually used for allocation: a buy only
  fires when Rule and ML agree. If you haven't trained a model, this just
  equals Rule.

### Allocation (mean-variance optimized)

Whole-share positions sized by a Sharpe-maximizing optimizer over the buy
candidates' historical returns/covariance - not a flat equal split. Each
line shows the resulting weight (`(39.4%)`) so you can see it isn't
arbitrary. Capped per position (`max_position_pct` in `risk:`) so nothing
dominates.

### Backtest (historical simulation)

Replays this exact strategy (screening + rule+ML signals + risk controls +
allocation) over roughly the last year of history, using your same starting
capital, and reports:

- **Total return / CAGR** - how much the strategy would have grown your capital
- **Sharpe** - return per unit of volatility (higher is better; above ~1 is
  decent, below ~0.5 is weak)
- **Max drawdown** - the worst peak-to-trough dip along the way. This is the
  number to take most seriously if you're risk-averse - a strategy with a
  great total return and a -40% max drawdown asks a lot of you emotionally
  to hold through.
- **Win rate** - fraction of days with a positive return

### Forecasts

A short-horizon (default 5 trading days) price direction estimate per
candidate from an ARIMA model. Treat this as a rough directional lean, not
a precise prediction - it's the weakest-evidence part of the report.

### Paper Trading (only with `--advance-day`)

See section 6 below.

## 3. Training the ML model

```
./.venv/Scripts/python -m algotrading train
```

This fits a `RandomForestClassifier` to predict each stock's 5-day-ahead
direction, trained by default on a broader 40-ticker `ml_training_universe`
(`config/settings.yaml`) than the smaller default screening universe, with
deliberately conservative hyperparameters. Crucially, it's validated via
**expanding-window walk-forward cross-validation**
(`ml_walk_forward_windows`, default 4 folds) instead of one train/test split:
fold 1 trains on the earliest slice of history and tests on the next slice;
fold 2 trains on everything up through fold 1's test period and tests on the
slice after that; and so on. Every fold's test period is a chronological
slice the model has never trained on. It prints a diagnostics report:

```
Fold    Train Acc  Test Acc  Baseline  Balanced      Gap
1          73.01%    52.24%    53.42%    52.14%  +20.77%
2          61.26%    44.97%    53.86%    47.61%  +16.29%
3          59.15%    48.92%    51.26%    48.94%  +10.23%
4          58.64%    49.64%    52.37%    50.18%   +9.00%

Mean test accuracy:     48.94% (std 2.60% across 4 folds)
Mean majority baseline: 52.73%
Mean balanced accuracy: 49.72%
Mean train-test gap:    +14.07%
```

**Read this honestly.** A model is only worth trusting if:

1. **Mean test accuracy beats the mean majority baseline** (the accuracy
   you'd get by always guessing the more common class). If it doesn't, the
   CLI prints an explicit warning - and it means the model isn't adding
   predictive value yet, no matter how good the numbers *feel*.
2. **The mean train-test gap is small.** A model with 90% train accuracy and
   55% test accuracy hasn't learned something useful - it's memorized noise
   in the training set. The CLI warns above a 15-point gap.
3. **Performance is consistent across folds**, not just good on average. A
   model that scores 70% on fold 1 and 35% on fold 3 got lucky/unlucky on a
   particular period, not something you can rely on going forward - the CLI
   notes this when the standard deviation across folds exceeds 5 points.

It is completely normal, on the default settings, for this to print the
"below baseline" warning. That's the point of showing you this report
instead of hiding it: the classifier's real job here is to *veto* rule-based
signals it disagrees with (see the "ML" column above), and it can still be
useful as a disagreement filter even when its standalone accuracy is
mediocre - but you should know that's the situation, not assume it's a
crystal ball.

After walk-forward validation, one **final model is trained on all available
data** (not held back for a test set) and saved to `.cache/ml_model.joblib`,
picked up automatically by every future `run` - the walk-forward folds above
already told you whether this model/hyperparameter choice generalizes across
time, so the deployed model doesn't need its own separate holdout. Delete the
saved file (or just don't train one) to fall back to pure rule-based signals.

## 4. Comparing strategies

```
./.venv/Scripts/python -m algotrading compare-strategies --capital 10000
```

Backtests five strategies over the same universe/capital/history:

| Name | What it does |
|---|---|
| `rule_ml` | The main strategy - screening + rule+ML signals + optimized allocation |
| `sma` | Classic golden-cross/death-cross, equal-weighted |
| `buy_hold` | Buy everything equally on day one, hold, never trade again |
| `momentum` | Periodically rotate into the top-N tickers by trailing momentum |
| `mean_reversion` | Buy deeply oversold (RSI), sell on a bounce - contrarian |

**How to read the table**: don't just look at total return. A strategy that
wins on return but has a much deeper max drawdown than `buy_hold` is taking
on more risk to get there - decide if that trade-off is one you'd actually
want to hold through in real life. If `buy_hold` wins on risk-adjusted
return (Sharpe), that's a meaningful signal that the extra machinery isn't
currently earning its complexity.

Use `--strategies sma,buy_hold` to run a subset instead of all five.

## 5. Risk controls

Configured under `risk:` in `config/settings.yaml`, applied identically by
every engine (backtest, paper trading, and every strategy except
`buy_hold`, which deliberately skips them to stay a pure passive baseline):

```yaml
risk:
  stop_loss_pct: 0.10        # force-sell a position down 10%+ from its cost basis
  max_position_pct: 0.30     # no position over 30% of current total equity
  max_drawdown_pct: 0.25     # pause new buys while equity is 25%+ below its peak
```

- **Tighter stop-loss** (e.g. 0.05) cuts losses faster but can also force
  you out of normal volatility and miss recoveries - there's a real
  trade-off, not a free lunch.
- **Lower max_position_pct** forces more diversification, at the cost of
  concentration in your best ideas.
- **Lower max_drawdown_pct** de-risks faster during a bad stretch but can
  also mean sitting out the start of a recovery.

There's no universally "correct" setting - `compare-strategies` combined
with re-running `run`/backtests after changing a value is the way to see
the effect for your specific universe.

## 6. Day-by-day paper trading

```
./.venv/Scripts/python -m algotrading run --capital 10000 --advance-day
```

This advances a persisted paper portfolio (`.cache/paper_state.json`) by
one trading day using real market data, applying the same signals/risk
controls/allocation as the live strategy - but with fake money, so you can
watch how it would have actually performed without risking anything. Run it
once per real trading day (e.g. via Windows Task Scheduler or a daily cron
job) to build up a track record over time. Delete the state file to start
fresh.

## 7. Is this ready for real money?

Not yet. Specifically:

- No transaction costs, slippage, or realistic execution modeling - a
  backtest assumes you get exactly the day's closing price for every trade.
- No live broker integration - paper trading uses real market data but never
  places a real order.
- The ML training universe (40 tickers by default) is still fixed and
  US-large-cap-heavy, not a periodically refreshed, broader universe like a
  full index.
- Backtests, however careful - and however honestly validated via
  walk-forward cross-validation - are not proof of future performance.

Use this as a serious learning/research tool and a paper-trading sandbox,
not as an unattended real-money system.
