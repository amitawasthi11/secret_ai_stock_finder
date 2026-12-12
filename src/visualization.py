import pandas as pd
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR


# ==========================================
# 1. LOAD MARKET DATA
# ==========================================

def load_rolling_data(market):

    files = {
        "india": "indian_rolling_correlations.csv",
        "us": "rolling_correlations.csv"
    }

    if market not in files:
        raise ValueError("Choose india or us")

    data = pd.read_csv(
        RESULTS_DIR / files[market],
        index_col=0,
        parse_dates=True
    )

    return data.dropna(how="all")


# ==========================================
# 2. ROLLING CORRELATION CHART
# ==========================================

def plot_rolling_correlation(market):

    data = load_rolling_data(market)

    plt.figure(figsize=(15, 7))

    for ticker in data.columns:

        plt.plot(
            data.index,
            data[ticker],
            label=ticker,
            linewidth=1.8
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.title(
        f"{market.upper()} - Rolling Adjusted Correlation",
        fontsize=16
    )

    plt.xlabel("Date")
    plt.ylabel("Correlation")

    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{market}_rolling_chart.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 3. AVERAGE CORRELATION BAR CHART
# ==========================================

def plot_average_correlation(market):

    data = load_rolling_data(market)

    average = data.mean().sort_values()

    colors = [
        "seagreen" if value >= 0 else "crimson"
        for value in average
    ]

    plt.figure(figsize=(12, 7))

    plt.barh(
        average.index,
        average.values,
        color=colors
    )

    plt.axvline(0, color="black")

    plt.title(
        f"{market.upper()} - Average Rolling Correlation"
    )

    plt.xlabel("Average Correlation")

    plt.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{market}_average_chart.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 4. CORRELATION STABILITY CHART
# ==========================================

def plot_stability(market):

    data = load_rolling_data(market)

    average = data.mean()
    stability = data.std()

    plt.figure(figsize=(12, 7))

    plt.scatter(
        stability,
        average,
        color="royalblue",
        s=100
    )

    for ticker in data.columns:

        plt.annotate(
            ticker,
            (stability[ticker], average[ticker]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )

    plt.title(
        f"{market.upper()} - Correlation Stability"
    )

    plt.xlabel("Correlation Standard Deviation")
    plt.ylabel("Average Correlation")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{market}_stability_chart.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    market = input(
        "Enter market (india/us): "
    ).strip().lower()

    plot_rolling_correlation(market)

    plot_average_correlation(market)

    plot_stability(market)

def indian_performance_dashboard():

    import zipfile
    from src.config import DATA_DIR

    # Load portfolio values
    equity = pd.read_csv(
        RESULTS_DIR / "indian_equity_curves.csv",
        index_col=0,
        parse_dates=True
    )

    # Load NIFTY 50 benchmark
    with zipfile.ZipFile(DATA_DIR / "india.zip") as archive:

        prices = pd.read_csv(
            archive.open("prices.csv"),
            index_col=0,
            parse_dates=True
        )

    nifty = prices["^NSEI"].reindex(equity.index)

    if nifty.isna().any():
        raise ValueError("Missing benchmark prices")

    # Calculate benchmark portfolio
    capital = 100000

    equity["NIFTY 50"] = (
        capital / 1.001
        * nifty / nifty.iloc[0]
    )

    # Calculate percentage returns
    returns = (
        equity.iloc[-1] / capital - 1
    ) * 100

    # Calculate drawdown
    drawdown = (
        equity / equity.cummax().clip(lower=capital) - 1
    ) * 100

    # Create four charts
    fig, axes = plt.subplots(
        2, 2,
        figsize=(18, 12)
    )

    fig.suptitle(
        "Indian AI Stock Finder - Performance Dashboard",
        fontsize=18,
        fontweight="bold"
    )

    # Chart 1: Portfolio growth
    equity.plot(ax=axes[0, 0])

    axes[0, 0].set_title("Portfolio Growth")
    axes[0, 0].set_ylabel("Capital (INR)")
    axes[0, 0].grid(alpha=0.3)

    # Chart 2: Strategy comparison
    returns = returns.sort_values()

    colors = [
        "seagreen" if value >= 0 else "crimson"
        for value in returns
    ]

    returns.plot.barh(
        ax=axes[0, 1],
        color=colors
    )

    axes[0, 1].set_title("Total Returns (%)")
    axes[0, 1].axvline(0, color="black")

    # Chart 3: Drawdown
    drawdown.plot(
        ax=axes[1, 0],
        legend=False
    )

    axes[1, 0].set_title("Portfolio Drawdown")
    axes[1, 0].set_ylabel("Drawdown (%)")
    axes[1, 0].grid(alpha=0.3)

    # Chart 4: Risk vs return
    volatility = (
        equity.pct_change().std()
        * (252 ** 0.5)
        * 100
    )

    for strategy in equity.columns:

        axes[1, 1].scatter(
            volatility[strategy],
            returns[strategy],
            s=100
        )

        axes[1, 1].annotate(
            strategy,
            (volatility[strategy], returns[strategy]),
            fontsize=8
        )

    axes[1, 1].set_title("Risk vs Return")
    axes[1, 1].set_xlabel("Annualized Volatility (%)")
    axes[1, 1].set_ylabel("Return (%)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "indian_performance_dashboard.png",
        dpi=300
    )

    equity.to_csv(
        RESULTS_DIR / "indian_benchmark_comparison.csv"
    )

    plt.show()