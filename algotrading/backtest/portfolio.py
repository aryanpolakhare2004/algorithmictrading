"""Cash/position/equity-curve bookkeeping shared by every backtest/paper-trade/
strategy engine. Also tracks per-position cost basis and running peak equity,
used by algotrading/risk.py for stop-loss and max-drawdown checks.
"""

from dataclasses import dataclass, field


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, int] = field(default_factory=dict)  # ticker -> shares
    equity_curve: list[float] = field(default_factory=list)
    cost_basis: dict[str, float] = field(default_factory=dict)  # ticker -> weighted-avg entry price
    peak_equity: float | None = None  # resolved to `cash` in __post_init__ if not given

    def __post_init__(self) -> None:
        if self.peak_equity is None:
            self.peak_equity = self.cash

    def buy(self, ticker: str, shares: int, price: float) -> None:
        cost = shares * price
        if cost > self.cash:
            shares = int(self.cash // price)
            cost = shares * price
        if shares <= 0:
            return

        self.cash -= cost
        existing_shares = self.positions.get(ticker, 0)
        if existing_shares:
            existing_cost = self.cost_basis.get(ticker, price)
            self.cost_basis[ticker] = (existing_shares * existing_cost + shares * price) / (existing_shares + shares)
        else:
            self.cost_basis[ticker] = price
        self.positions[ticker] = existing_shares + shares

    def sell(self, ticker: str, shares: int, price: float) -> None:
        held = self.positions.get(ticker, 0)
        shares = min(shares, held)
        if shares <= 0:
            return
        self.cash += shares * price
        remaining = held - shares
        if remaining == 0:
            self.positions.pop(ticker, None)
            self.cost_basis.pop(ticker, None)
        else:
            self.positions[ticker] = remaining

    def liquidate(self, ticker: str, price: float) -> None:
        self.sell(ticker, self.positions.get(ticker, 0), price)

    def market_value(self, prices: dict[str, float]) -> float:
        holdings_value = sum(
            shares * prices.get(ticker, 0.0) for ticker, shares in self.positions.items()
        )
        return self.cash + holdings_value

    def record_equity(self, prices: dict[str, float]) -> None:
        equity = self.market_value(prices)
        self.peak_equity = max(self.peak_equity, equity)
        self.equity_curve.append(equity)
