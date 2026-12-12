"""Run from the project root: python -m src.portfolio_sim"""
from pathlib import Path
import numpy as np
import pandas as pd

CAPITAL = 10_000.0
FEE = 0.001


def rebalance(old, wealth, tickers):
    """Equal dollars after fees. Charge both purchases and sales."""
    investable = wealth
    for _ in range(30):
        target = pd.Series(investable / len(tickers), index=tickers)
        traded = target.sub(old, fill_value=0).abs().sum()
        cost = FEE * traded
        if abs(investable + cost - wealth) < 1e-8:
            return target, cost
        investable = wealth - cost
    raise ArithmeticError("Fee calculation did not converge")


def simulate(returns, history):
    groups = history.groupby("Execution_Date")
    orders = {day: g.Ticker.tolist() for day, g in groups}
    if not orders or not set(orders).issubset(returns.index):
        raise ValueError("Check execution dates against the returns file")
    wealth = CAPITAL
    positions = pd.Series(dtype=float)
    rows = []
    for day, log_returns in returns.loc[min(orders):].iterrows():
        previous = wealth
        # First earn today's returns on yesterday's holdings.
        if not positions.empty:
            growth = np.exp(log_returns.loc[positions.index])
            if not np.isfinite(growth).all():
                raise ValueError(f"Invalid return on {day}")
            positions *= growth
            wealth = positions.sum()

        # Trade at today's close. New holdings start earning tomorrow.
        cost = 0.0
        if day in orders:
            names = orders[day]
            if len(set(names)) != len(names) or not set(names).issubset(returns.columns):
                raise ValueError(f"Invalid portfolio on {day}")
            positions, cost = rebalance(positions, wealth, names)
            wealth = positions.sum()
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
