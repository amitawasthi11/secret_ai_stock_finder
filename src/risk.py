import pandas as pd
import numpy as np

from src.config import RESULTS_DIR


# ==========================================
# 1. CONFIGURATION
# ==========================================

INITIAL_CAPITAL = 10000
TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


# ==========================================
# 2. LOAD PORTFOLIO DATA
# ==========================================

def calculate_risk_metrics(values):

    # Calculate daily percentage returns
    daily_returns = values.pct_change().dropna()

    # Total return
    total_return = (
        values.iloc[-1] / INITIAL_CAPITAL
    ) - 1

    # Annualized volatility
    volatility = (
        daily_returns.std()
        * np.sqrt(TRADING_DAYS)
    )

    # Daily risk-free rate
    daily_rf = (
        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS)
    ) - 1

    # Excess returns
    excess_returns = daily_returns - daily_rf

    # Sharpe ratio
    if excess_returns.std() > 0:

        sharpe_ratio = (
            excess_returns.mean()
            / excess_returns.std()
        ) * np.sqrt(TRADING_DAYS)

    else:
        sharpe_ratio = np.nan

    # Running maximum portfolio value
    running_peak = values.cummax().clip(
        lower=INITIAL_CAPITAL
    )

    # Calculate drawdown
    drawdown = (
        values / running_peak
    ) - 1

    # Maximum drawdown
    max_drawdown = drawdown.min()

    # Worst drawdown date
    worst_date = drawdown.idxmin()

    # Winning days
    win_rate = (
        daily_returns > 0
    ).mean()

    return {
        "Final Value": round(values.iloc[-1], 2),
        "Total Return (%)": round(total_return * 100, 2),
        "Annual Volatility (%)": round(volatility * 100, 2),
        "Sharpe Ratio": round(sharpe_ratio, 2),
        "Max Drawdown (%)": round(max_drawdown * 100, 2),
        "Worst Drawdown Date": worst_date.date(),
        "Win Rate (%)": round(win_rate * 100, 2)
    }


# ==========================================
# 4. CALCULATE STRATEGY METRICS
# ==========================================

def report(values):
    daily = values.pct_change().dropna()
    downside = np.sqrt(np.mean(np.minimum(daily, 0)**2))
    return dict(Ending=values.iloc[-1], Return=values.iloc[-1]/INITIAL_CAPITAL-1,
                Volatility=daily.std()*np.sqrt(252),
                Drawdown=(values/values.cummax().clip(lower=INITIAL_CAPITAL)-1).min(),
                Sharpe=daily.mean()/daily.std()*np.sqrt(252) if daily.std() else np.nan,
                Sortino=daily.mean()/downside*np.sqrt(252) if downside else np.nan,
                WinRate=(daily>0).mean())


if __name__ == "__main__":
    portfolio = pd.read_csv(
        RESULTS_DIR / "daily_portfolio.csv",
        index_col=0,
        parse_dates=True
    ).sort_index()

    print("\nPortfolio Data:")
    print(portfolio.head())


    # ==========================================
    # 3. RISK ANALYSIS FUNCTION
    # ==========================================

    strategy_metrics = calculate_risk_metrics(
        portfolio["Value"]
    )

    benchmark_metrics = calculate_risk_metrics(
        portfolio["SPY"]
    )


    # ==========================================
    # 5. COMPARE PERFORMANCE
    # ==========================================

    comparison = pd.DataFrame({
        "AI Strategy": strategy_metrics,
        "SPY Benchmark": benchmark_metrics
    })

    print("\n" + "=" * 55)
    print("PORTFOLIO RISK ANALYSIS")
    print("=" * 55)

    print(comparison.to_string())


    # ==========================================
    # 6. CALCULATE EXCESS PERFORMANCE
    # ==========================================

    outperformance = (
        strategy_metrics["Total Return (%)"]
        - benchmark_metrics["Total Return (%)"]
    )

    print(
        "\nStrategy vs SPY:",
        round(outperformance, 2),
        "percentage points"
    )


    # ==========================================
    # 7. SAVE RESULTS
    # ==========================================

    comparison.to_csv(
        RESULTS_DIR / "risk_metrics.csv"
    )

    print("\nRisk analysis saved successfully!")