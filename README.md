# algorithmictrading

A capital-driven algorithmic trading interface: give it an amount of money and
it screens a stock universe, analyzes candidates with technical indicators,
generates buy/sell/hold signals, allocates the capital, backtests the
strategy historically, forecasts near-term prices, and can advance a forward
paper-trading portfolio day by day - all without needing a broker account.
It's available both as a CLI and as a Flask web interface (dashboard + JSON API).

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
   drawdown, and win rate.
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

This prints train/test accuracy, a majority-class baseline, balanced
accuracy, and the train-test gap, and warns if the model doesn't beat the
baseline or looks overfit - useful signal quality is not guaranteed, and this
report is how you check. The trained model is saved to `.cache/ml_model.joblib`
and picked up automatically by `run`; without a trained model, `run` falls
back to rule-based-only signals.

### Comparing against a simpler strategy

Backtests a classic SMA crossover ("golden cross" buy / "death cross" sell,
equal-weighted, no screener/ML) side by side with the main rule+ML strategy
over the same universe/capital/history, so you can see whether the extra
machinery is actually earning its keep:

```
./.venv/Scripts/python -m algotrading simulate-sma --capital 10000
```

Prints both strategies' total return, CAGR, Sharpe, max drawdown, and win
rate, and saves an equity-curve comparison chart to `reports/sma_comparison.png`.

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
backtest lookback window, and portfolio-optimization settings
(`optimization_lookback_days`, `max_weight_per_position`) are all set in
`config/settings.yaml`.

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
- `algotrading/strategies/` - alternative strategies (SMA crossover) for
  comparison against the main rule+ML strategy
- `algotrading/papertrade/` - persisted forward paper-trading engine
- `algotrading/web/` - Flask app (HTML dashboard + JSON API)
- `algotrading/pipeline.py` - orchestrates the full run
- `algotrading/cli.py` - command-line entry point

## Notes

This started as a rule-based MVP; the signal, forecast, and allocation
modules are all deliberately isolated so they can be swapped for or combined
with more sophisticated approaches (an ML classifier is already wired in as
a confirmation filter - see `algotrading/models/ml_signals.py`) without
changing the rest of the pipeline. Still missing before this would be
appropriate for real money: position-level risk controls (stop-losses,
volatility-based sizing, max-drawdown limits), a broader/rotating training
universe, and validation across multiple out-of-sample time windows rather
than a single train/test split.
