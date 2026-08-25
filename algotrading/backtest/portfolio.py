"""Cash/position/equity-curve bookkeeping shared by the backtest and paper-trade engines."""

from dataclasses import dataclass, field


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, int] = field(default_factory=dict)  # ticker -> shares
    equity_curve: list[float] = field(default_factory=list)

    def buy(self, ticker: str, shares: int, price: float) -> None:
        cost = shares * price
        if cost > self.cash:
            shares = int(self.cash // price)
            cost = shares * price
        if shares <= 0:
            return
        self.cash -= cost
        self.positions[ticker] = self.positions.get(ticker, 0) + shares

    def sell(self, ticker: str, shares: int, price: float) -> None:
        held = self.positions.get(ticker, 0)
        shares = min(shares, held)
        if shares <= 0:
            return
        self.cash += shares * price
        remaining = held - shares
        if remaining == 0:
            self.positions.pop(ticker, None)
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
        self.equity_curve.append(self.market_value(prices))
