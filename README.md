# algorithmictrading

A capital-driven algorithmic trading interface: give it an amount of money and
it screens a stock universe, analyzes candidates with technical indicators,
generates buy/sell/hold signals, allocates the capital, backtests the
strategy historically, forecasts near-term prices, and can advance a forward
paper-trading portfolio day by day - all without needing a broker account.
It's available both as a CLI and as a Flask web interface (dashboard + JSON API).

New here? See **[GUIDE.md](GUIDE.md)** for a full walkthrough, or run
`./setup.ps1` (PowerShell) for a guided first-time setup.

## How it works

1. **Screen** - pulls historical price data (via `yfinance`) for a universe
   of tickers, filters for liquidity and affordability given your capital,
   and ranks by trend/momentum.
2. **Analyze** - computes technical indicators (SMA, EMA, MACD, RSI,
   Bollinger Bands, ATR) per candidate.
3. **Signal** - scores each candidate into buy/sell/hold using a transparent,
   rule-based combination of those indicators. If a trained ML classifier is
   available (see below), a buy/sell only fires when the rule-based score
   and the ML direction prediction agree - otherwise it falls back to hold.
4. **Allocate** - sizes whole-share positions across the buy signals using
   mean-variance (max Sharpe) portfolio optimization on their historical
   returns/covariance, capped per position (`max_weight_per_position`) so no
   single stock can dominate; falls back to equal-weight when there isn't
   enough history or the optimizer can't find a solution.
5. **Simulate (backtest)** - replays the strategy over trailing historical
   data with your starting capital to produce CAGR, Sharpe ratio, max
   drawdown, and win rate. A stop-loss, a per-position budget cap, and a
   max-drawdown circuit breaker (`algotrading/risk.py`) are applied
   identically here and in the live/paper-trading engines - see "Risk
   controls" below.
6. **Predict (forecast)** - fits a short-horizon ARIMA forecast per candidate
   to estimate near-term price direction.
7. **Simulate (paper trade)** - optionally advances a persisted forward
   paper-trading portfolio by one real trading day, so it accumulates
   performance over time without placing real orders.

## Setup

```
py -3.11 -m venv .venv
./.venv/Scripts/pip install -r requirements.txt
```

(Python 3.11 is recommended over newer versions for smoother wheel
compatibility with `statsmodels`/`scikit-learn` on Windows.)

## Usage — CLI

Run the full pipeline for a given amount of capital:

```
./.venv/Scripts/python -m algotrading run --capital 10000
```

Use a specific set of tickers instead of the default universe:

```
./.venv/Scripts/python -m algotrading run --capital 10000 --tickers AAPL,MSFT,NVDA
```

Also advance the persisted forward paper-trading portfolio by one day:

```
./.venv/Scripts/python -m algotrading run --capital 10000 --advance-day
```

Each run prints a console summary (candidates, signals, allocation, backtest
metrics, forecasts) and saves a chart to `reports/run_summary.png`.

### ML signal confirmation

Train a classifier that predicts each stock's `forecast_horizon_days`-ahead
direction (up/down), used to confirm the rule-based signal (see "Signal"
above):

```
./.venv/Scripts/python -m algotrading train
```

By default this trains on a broader `ml_training_universe` (40 tickers,
`config/settings.yaml`) than the smaller default screening universe, and
validates via **expanding-window walk-forward cross-validation**
(`ml_walk_forward_windows` folds, each testing on a chronological slice never
seen in that fold's training) rather than a single train/test split - so you
see whether performance holds up consistently across multiple time periods,
not just one lucky/unlucky split. It prints each fold's accuracy plus mean/std
across folds, and warns if the mean doesn't beat the baseline, looks overfit,
or varies a lot fold to fold - useful signal quality is not guaranteed, and
this report is how you check. The final model saved to `.cache/ml_model.joblib`
(picked up automatically by `run`) is then trained on *all* available data,
since walk-forward already validated that the model/hyperparameters
generalize across time. Without a trained model, `run` falls back to
rule-based-only signals.

### Risk controls

Every engine (backtest, paper trading, and every strategy in
`algotrading/strategies/`) applies the same three checks from
`algotrading/risk.py`:

- **Stop-loss** - force-sells a position that's dropped `stop_loss_pct`
  below its cost basis, even if the strategy's own signal says otherwise.
- **Max-drawdown circuit breaker** - pauses opening *new* positions while
  equity is `max_drawdown_pct` below its peak (existing positions are still
  managed normally); re-arms automatically once equity recovers.
- **Per-position cap** - no single position may exceed `max_position_pct` of
  current total equity, regardless of what the allocator/optimizer wants.

Tune these under the `risk:` section in `config/settings.yaml`. The
buy-and-hold baseline deliberately skips all three - the point of that one
is to show the fully passive, unmanaged case.

### Comparing strategies

Backtests any combination of five strategies side by side over the same
universe/capital/history, so you can see whether the extra machinery (rule
scoring, ML confirmation, portfolio optimization) is actually earning its
keep versus something simpler:

```
./.venv/Scripts/python -m algotrading compare-strategies --capital 10000
```

- `rule_ml` - the main strategy (screening, rule+ML signals, mean-variance allocation)
- `sma` - classic SMA crossover ("golden cross" / "death cross")
- `buy_hold` - equal-weight buy on day one, hold, no trading at all
- `momentum` - periodic rotation into the top-N tickers by trailing momentum
- `mean_reversion` - pure RSI contrarian (buy oversold, sell on a bounce)

Add `--strategies sma,buy_hold` to compare only a subset. Prints each
strategy's total return, CAGR, Sharpe, max drawdown, and win rate, and saves
an equity-curve comparison chart to `reports/strategy_comparison.png`.

## Usage — Web interface (Flask)

```
./.venv/Scripts/python -m algotrading.web
```

Then open http://127.0.0.1:5000/ for the HTML dashboard (form in, results
with charts out), or call the JSON API directly:

```
curl -X POST http://127.0.0.1:5000/api/run \
  -H "Content-Type: application/json" \
  -d '{"capital": 10000, "tickers": ["AAPL","MSFT"], "advance_day": false}'
```

## Configuration

Default universe, screener thresholds, signal thresholds, forecast horizon,
backtest lookback window, portfolio-optimization settings
(`optimization_lookback_days`, `max_weight_per_position`), risk controls
(`risk:`), alternative-strategy parameters (`strategies:`), and the ML
training universe/walk-forward window count (`ml_training_universe`,
`ml_walk_forward_windows`) are all set in `config/settings.yaml`.

## Tests

```
./.venv/Scripts/python -m pytest
```

## Project layout

- `algotrading/data/` - market data fetching (yfinance) and local caching
- `algotrading/analysis/` - technical indicators, fundamentals, screener
- `algotrading/models/` - signals, ML signal confirmation, mean-variance
  portfolio optimization, capital allocation, price forecasting
- `algotrading/backtest/` - portfolio bookkeeping, metrics, backtest engine
- `algotrading/strategies/` - alternative strategies (SMA crossover, buy &
  hold, momentum rotation, mean-reversion) for comparison against the main
  rule+ML strategy
- `algotrading/risk.py` - shared stop-loss / max-drawdown / position-cap
  checks used by every engine and strategy
- `algotrading/papertrade/` - persisted forward paper-trading engine
- `algotrading/web/` - Flask app (HTML dashboard + JSON API)
- `algotrading/pipeline.py` - orchestrates the full run
- `algotrading/cli.py` - command-line entry point

## Notes

This started as a rule-based MVP; the signal, forecast, and allocation
modules are all deliberately isolated so they can be swapped for or combined
with more sophisticated approaches (an ML classifier is already wired in as
a confirmation filter - see `algotrading/models/ml_signals.py`) without
changing the rest of the pipeline. Basic risk controls (stop-loss,
max-drawdown circuit breaker, per-position cap) are in place, the ML model
trains on a broader 40-ticker universe, and it's validated via
expanding-window walk-forward cross-validation rather than a single
train/test split. Still missing before this would be appropriate for real
money: no transaction costs/slippage modeling, and no live broker
integration - see **GUIDE.md** for the full "is this ready for real money"
discussion.
