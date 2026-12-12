"""Run from the project root: python -m src.portfolio_sim"""
from pathlib import Path
import numpy as np
import pandas as pd

CAPITAL = 10_000.0
FEE = 0.001


def rebalance(old, wealth, tickers):
    """Allocate at target weights after fees. Charge both purchases and sales."""
    if isinstance(tickers, pd.Series):
        weights = tickers
        if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
            raise ValueError("Invalid target weights")
    else:
        weights = pd.Series(1/len(tickers), index=tickers)
    investable = wealth
    for _ in range(30):
        target = weights * investable
        traded = target.sub(old, fill_value=0).abs().drop("CASH", errors="ignore").sum()
        cost = FEE * traded
        if abs(investable + cost - wealth) < 1e-8:
            return target, cost
        investable = wealth - cost
    raise ArithmeticError("Fee calculation did not converge")


def simulate(returns, history, ledger=None):
    returns = pd.concat([returns, pd.Series(0.0, index=returns.index, name="CASH")], axis=1)
    groups = history.groupby("Execution_Date")
    orders = {day: (g.set_index("Ticker").Weight if "Weight" in g else g.Ticker.tolist())
              for day, g in groups}
    if not orders or not set(orders).issubset(returns.index):
        raise ValueError("Check execution dates against the returns file")
    wealth = CAPITAL
    positions = pd.Series(dtype=float)
    rows = []
    for day, log_returns in returns.loc[min(orders):].iterrows():
        previous = wealth
        # First earn today's returns on yesterday's holdings.
        gains = pd.Series(dtype=float)
        fees = pd.Series(dtype=float)
        if not positions.empty:
            growth = np.exp(log_returns.loc[positions.index])
            if not np.isfinite(growth).all():
                raise ValueError(f"Invalid return on {day}")
            gains = positions * (growth - 1)
            positions *= growth
            wealth = positions.sum()

        # Trade at today's close. New holdings start earning tomorrow.
        cost = 0.0
        if day in orders:
            names = orders[day]
            labels = names.index if isinstance(names, pd.Series) else names
            if len(set(labels)) != len(names) or not set(labels).issubset(set(returns.columns) | {"CASH"}):
                raise ValueError(f"Invalid portfolio on {day}")
            target, cost = rebalance(positions, wealth, names)
            fees = target.sub(positions, fill_value=0).abs().drop("CASH", errors="ignore") * FEE
            positions = target
            wealth = positions.sum()
        if ledger is not None:
            for ticker in gains.index.union(fees.index):
                ledger.append((day, ticker, gains.get(ticker, 0), fees.get(ticker, 0)))
        rows.append((day, wealth, wealth / previous - 1, cost))
    return pd.DataFrame(rows, columns=["Date", "Value", "Net_Return", "Fee"]).set_index("Date")


def main(root=Path.cwd(), output=None):
    data = root / "data"
    results = data / "results"
    returns = pd.read_csv(data / "processed/sp500_returns_new.csv", index_col=0, parse_dates=True).sort_index()
    history = pd.read_csv(results / "portfolio_history.csv", parse_dates=["Execution_Date"])
    daily = simulate(returns, history)
    print(f"Ending value: ${daily.Value.iloc[-1]:,.2f}")
    print(f"Net return: {daily.Value.iloc[-1]/CAPITAL-1:.2%}")
    print(f"Fees paid: ${daily.Fee.sum():.2f}")
    try:
        import yfinance as yf
        prices = yf.download("SPY", start=daily.index[0].date(),
            end=(daily.index[-1]+pd.Timedelta(days=1)).date(),
            auto_adjust=True, progress=False, timeout=10)
        if prices.empty:
            raise ValueError("No SPY prices returned")
        close = prices["Close"].squeeze().reindex(daily.index)
        if close.isna().any():
            raise ValueError("Incomplete SPY coverage")
        # Same initial purchase fee and no end-of-period liquidation.
        daily["SPY"] = CAPITAL / (1 + FEE) * close / close.iloc[0]
        print(f"SPY return: {daily.SPY.iloc[-1]/CAPITAL-1:.2%}")
    except Exception as error:
        print(f"SPY comparison unavailable: {error}")
    daily.to_csv((output or results) / "daily_portfolio.csv", float_format="%.10f")


if __name__ == "__main__":
    main()


def minimum_variance(history):
    """Long-only allocation with a position limit and shrinkage covariance."""
    from sklearn.covariance import LedoitWolf
    from scipy.optimize import minimize
    from src.config import MAX_WEIGHT
    cov = LedoitWolf().fit(history).covariance_ * 252
    n = len(cov)
    fit = minimize(lambda w: w @ cov @ w, np.ones(n)/n, method="SLSQP",
                   bounds=[(0, MAX_WEIGHT)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                   options={"ftol": 1e-11})
    if not fit.success:
        raise ValueError(fit.message)
    return pd.Series(fit.x, index=history.columns)


def inverse_volatility(history):
    from src.config import LOOKBACK
    if len(history) < LOOKBACK:
        raise ValueError("Insufficient volatility history")
    vol = history.tail(LOOKBACK).std()
    if (vol <= 0).any() or not np.isfinite(vol).all():
        raise ValueError("Invalid volatility")
    return (1 / vol) / (1 / vol).sum()

