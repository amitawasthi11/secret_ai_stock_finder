"""Lesson 19. Run from the project root with python -m src.attribution."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.portfolio_sim import CAPITAL, FEE, rebalance


def main(output=None):
    data = Path("data")
    results = data / "results"
    output = output or results
    daily = pd.read_csv(results / "daily_portfolio.csv", index_col="Date", parse_dates=True)
    history = pd.read_csv(results / "portfolio_history.csv", parse_dates=["Execution_Date"])
    returns = pd.read_csv(data / "processed/sp500_returns_new.csv", index_col=0, parse_dates=True)
    orders = history.groupby("Execution_Date").Ticker.agg(list).to_dict()
    if not set(orders).issubset(daily.index) or min(orders) != daily.index[0]:
        raise ValueError("Portfolio history and daily dates disagree.")

    positions = pd.Series(dtype=float)
    wealth = CAPITAL
    ledger = []
    for date, saved in daily.iterrows():
        # Yesterday's holdings earn today's return before any trades.
        gains = positions * np.expm1(returns.loc[date, positions.index])
        if not np.isfinite(gains).all():
            raise ValueError(f"Missing return on {date}")
        positions = positions + gains
        wealth += gains.sum()

        # A trade costs 0.1% of the absolute dollar change, including sales.
        fees = pd.Series(dtype=float)
        if date in orders:
            target, cost = rebalance(positions, wealth, orders[date])
            fees = target.sub(positions, fill_value=0).abs() * FEE
            wealth -= cost
            positions = target

        # Stop if this reconstruction differs from the saved simulation.
        np.testing.assert_allclose([wealth, fees.sum()], [saved.Value, saved.Fee],
                                   atol=0.00001, rtol=0, err_msg=str(date))
        for ticker in gains.index.union(fees.index):
            ledger.append((date, ticker, gains.get(ticker, 0), fees.get(ticker, 0)))

    detail = pd.DataFrame(ledger, columns=["Date", "Ticker", "Gross_PnL", "Fees"])
    detail["Net_PnL"] = detail.Gross_PnL - detail.Fees
    summary = detail.groupby("Ticker")[["Gross_PnL", "Fees", "Net_PnL"]].sum()
    summary["Contribution_pp"] = 100 * summary.Net_PnL / CAPITAL
    summary = summary.sort_values("Net_PnL")
    np.testing.assert_allclose(summary.Net_PnL.sum(), daily.Value.iloc[-1] - CAPITAL,
                               atol=0.00001, rtol=0)
    summary.to_csv(output / "attribution.csv", float_format="%.8f")
    detail.to_csv(output / "daily_attribution.csv", index=False, float_format="%.8f")
    print(summary.round(2).to_string())
    print("Totals:", summary.sum().round(2).to_dict())


if __name__ == "__main__":
    main()
