import argparse
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.model import rmt_summary
from src.ranking import score_stocks, rank_with_momentum
from src.portfolio_sim import simulate, CAPITAL, inverse_volatility
from src.config import RESULTS_DIR
from src.data import load_returns, split_returns


# ==========================================
# 1. BACKTEST CONFIGURATION
# ==========================================

# Reserved for the portfolio simulation lesson.
INITIAL_CAPITAL = 10000
TOP_N = 10
REBALANCE_DAYS = 21
TRANSACTION_COST = 0.001


def rank_candidates(
    historical_data,
    metadata,
    leaders=None
):

    """Fit a fresh PCA model using only returns through the signal date."""
    # Step 1: Standardization
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        historical_data
    )

    # Step 2: Random Matrix Theory
    rmt_results, _ = rmt_summary(
        historical_data
    )

    n_components = int(
        rmt_results["Above_MP"].sum()
    )

    if n_components == 0:
        raise ValueError("No components above MP boundary.")

    # Step 3: Train PCA
    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    pca.fit(scaled_data)

    # Step 4: Extract PCA weights
    weights = pd.DataFrame(
        pca.components_.T,
        index=historical_data.columns,
        columns=[
            f"PC{i+1}"
            for i in range(n_components)
        ]
    )

    # Step 5: Calculate AI scores
    scores = score_stocks(weights, leaders)

    # Step 6: Merge company metadata
    candidates = scores.to_frame().join(
        metadata,
        how="inner"
    )

    # Step 7: Exclude IT companies
    candidates = candidates[
        candidates["GICS Sector"].notna()
        &
        (
            candidates["GICS Sector"]
            != "Information Technology"
        )
    ]

    # Step 8: Rank candidates
    candidates = candidates.sort_values(
        "AI_Score",
        ascending=False
    )

    return candidates, n_components


def select_stocks(historical_data, metadata, top_n=TOP_N):
    candidates, n_components = rank_candidates(historical_data, metadata)
    selected = candidates.head(top_n)

    if len(selected) < top_n:
        raise ValueError("Insufficient eligible stocks.")

    return selected, n_components


def compare_strategies(returns, baseline, selections):
    """Use identical execution dates, fees and allocation rules for both runs."""
    momentum = pd.concat(selections, ignore_index=True)
    baseline["Execution_Date"] = pd.to_datetime(baseline["Execution_Date"])
    runs = {}
    weighted = baseline.copy()
    for date, group in baseline.groupby("Execution_Date"):
        # Strictly exclude the execution day and all future returns.
        history = returns.loc[returns.index < date, group.Ticker.tolist()]
        weights = inverse_volatility(history)
        weighted.loc[group.index, "Weight"] = group.Ticker.map(weights)
    weighted.to_csv(RESULTS_DIR / "volatility_history.csv", index=False)
    for name, history in [("PCA", baseline), ("Momentum", momentum), ("Inverse volatility", weighted)]:
        daily = simulate(returns, history)
        runs[name] = daily
        end = daily.Value.iloc[-1]
        drawdown = daily.Value / daily.Value.cummax().clip(lower=CAPITAL) - 1
        print(f"{name}: ${end:,.2f} | return {end/CAPITAL-1:.2%} | "
              f"fees ${daily.Fee.sum():.2f} | max drawdown {drawdown.min():.2%}")

    comparison = pd.concat(runs, axis=1)
    comparison.columns = [f"{name}_{metric}" for name, metric in comparison.columns]
    comparison.to_csv(RESULTS_DIR / "momentum_comparison.csv")
    momentum.to_csv(RESULTS_DIR / "momentum_history.csv", index=False)


def main(compare=False):
    returns = load_returns("sp500_returns_new.csv")

    train, test = split_returns(returns)

    print("Total observations:", len(returns))
    print("Training observations:", len(train))
    print("Testing observations:", len(test))


    metadata = pd.read_csv(
        RESULTS_DIR / "hidden_ai_stocks_new.csv",
        usecols=["Ticker", "Security", "GICS Sector"],
        index_col="Ticker"
    )

    # Cached classifications are fixed across all dates, so survivorship bias remains.
    if not metadata.index.is_unique:
        raise ValueError("Duplicate ticker in sector metadata.")
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("Trading dates must be unique and in chronological order.")
    if len(test) < 2:
        raise ValueError("Need an execution date and at least one holding day.")

    print("\nAvailable companies:", len(metadata))

    # ==========================================
    # WALK-FORWARD STOCK SELECTION
    # ==========================================

    start_index = len(train)

    schedule = []

    portfolio_history = []
    selections = []

    for i in range(
        start_index,
        len(returns) - 1,
        REBALANCE_DAYS
    ):

        # Historical data available for training
        historical_data = returns.iloc[:i]

        signal_date = historical_data.index[-1]

        execution_date = returns.index[i]

        holding_period = returns.iloc[
            i + 1 : i + 1 + REBALANCE_DAYS
        ]

        # Retrain model and select stocks
        if compare:
            # Use one PCA fit for both strategies. Rank all candidates before taking ten.
            candidates, n_components = rank_candidates(historical_data, metadata)
            if len(candidates) < TOP_N:
                raise ValueError("Insufficient eligible stocks.")
            selected = candidates.head(TOP_N)
            combined = rank_with_momentum(candidates, historical_data).head(TOP_N)
            combined = combined.rename_axis("Ticker").reset_index()
            combined.insert(0, "Execution_Date", execution_date)
            combined.insert(0, "Signal_Date", signal_date)
            selections.append(combined)
        else:
            selected, n_components = select_stocks(historical_data, metadata, TOP_N)

        selected_tickers = selected.index.tolist()

        # Store schedule information
        schedule.append({
            "Signal_Date": signal_date.date(),
            "Execution_Date": execution_date.date(),
            "Holding_Start": holding_period.index[0].date(),
            "Holding_End": holding_period.index[-1].date(),
            "Training_Days": len(historical_data),
            "Holding_Days": len(holding_period),
            "Components": n_components,
            "Stocks": ", ".join(selected_tickers)
        })

        # Store individual stock selections
        for ticker in selected_tickers:

            portfolio_history.append({
                "Execution_Date": execution_date.date(),
                "Ticker": ticker,
                "AI_Score": selected.loc[
                    ticker, "AI_Score"
                ],
                "Sector": selected.loc[
                    ticker, "GICS Sector"
                ]
            })

        if compare:
            continue

        # Display current portfolio
        print("\n" + "=" * 60)

        print("Execution Date:", execution_date.date())

        print("Training Days:", len(historical_data))

        print("PCA Components:", n_components)

        print("Selected Stocks:")

        print(selected_tickers)


    # ==========================================
    # SAVE BACKTEST RESULTS
    # ==========================================

    schedule_df = pd.DataFrame(schedule)

    portfolio_df = pd.DataFrame(portfolio_history)

    if schedule_df["Holding_Days"].sum() != len(test) - 1:
        raise RuntimeError("Unexpected number of holding days.")

    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    if compare:
        compare_strategies(returns, portfolio_df, selections)
        return

    schedule_df.to_csv(
        RESULTS_DIR / "backtest_schedule.csv",
        index=False
    )

    portfolio_df.to_csv(
        RESULTS_DIR / "portfolio_history.csv",
        index=False
    )

    print("\nBacktest stock selection completed!")

    print(schedule_df.to_string(index=False))
    print("Total holding days:", schedule_df["Holding_Days"].sum())
    print("Total rebalances:", len(schedule_df))

    print("Total stock selections:", len(portfolio_df))


    # ==========================================
    # STOCK SELECTION FREQUENCY
    # ==========================================

    frequency = portfolio_df["Ticker"].value_counts()

    print("\nMost Frequently Selected Stocks:")

    print(frequency.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true",
                        help="Compare PCA, momentum and inverse volatility without replacing baseline files")
    main(compare=parser.parse_args().compare)


def experiments(returns, metadata, leaders=None):
    """Refit once per signal, then compare policies on identical dates."""
    from src.config import LOOKBACK, REGIME_DAYS, SECTOR_LIMIT
    from src.model import ridge_scores
    from src.portfolio_sim import minimum_variance
    import numpy as np

    train, _ = split_returns(returns)
    orders = []
    for i in range(len(train), len(returns)-1, REBALANCE_DAYS):
        past = returns.iloc[:i]
        ranked, pcs = rank_candidates(past, metadata, leaders)
        if len(ranked) < TOP_N or len(past) < REGIME_DAYS:
            raise ValueError("Insufficient historical data or sector coverage")
        combo = rank_with_momentum(ranked, past)
        predictions = ridge_scores(past, ranked.index)
        ml = (predictions.rank(pct=True) + ranked.AI_Score.rank(pct=True))/2
        names = ranked.head(TOP_N).index
        recent = past[names].tail(LOOKBACK)
        vol = recent.std()
        if (vol <= 0).any():
            raise ValueError("Zero volatility in the latest allocation window")
        # Equal-weight market proxy built entirely from historical observations.
        proxy = (1 + np.expm1(past.tail(REGIME_DAYS)).mean(axis=1)).cumprod()
        risk_on = proxy.iloc[-1] >= proxy.mean()
        limited = ranked[ranked.groupby("GICS Sector").cumcount() < int(TOP_N*SECTOR_LIMIT)]
        if len(limited) < TOP_N:
            raise ValueError("Insufficient sectors for the allocation limit")

        def equal(index):
            return pd.Series(1 / len(index), index=index)

        policies = {
            "PCA": equal(names),
            "Momentum": equal(combo.head(TOP_N).index),
            "Inverse volatility": inverse_volatility(recent),
            "Minimum variance": minimum_variance(recent),
            "Sector cap": equal(limited.head(TOP_N).index),
            "Trend filter": equal(names if risk_on else ["CASH"]),
            "Ridge blend": equal(ml.nlargest(TOP_N).index)
        }
        for strategy, weights in policies.items():
            for ticker, weight in weights.items():
                orders.append((strategy, past.index[-1], returns.index[i], ticker,
                               weight, pcs, risk_on, ranked.AI_Score.get(ticker),
                               predictions.get(ticker)))
        print(f"{returns.index[i].date()}  {pcs} PCs  |  {len(ranked)} eligible", flush=True)
    return pd.DataFrame(orders, columns=["Strategy","Signal_Date","Execution_Date","Ticker",
                                        "Weight","PCs","Risk_On","AI_Score","Ridge_Estimate"])

def indian_backtest():

    from src.config import BASE_DIR, INDIA_LEADERS
    from src.portfolio_sim import simulate, CAPITAL
    from src.risk import report

    # Load Indian stock returns
    returns = load_returns("nifty500_returns.csv")

    # Load company information
    metadata = pd.read_csv(
        BASE_DIR / "india" / "coverage.csv",
        index_col="Ticker"
    )

    metadata = metadata.rename(
        columns={"Industry": "GICS Sector"}
    )

    metadata = metadata[
        ["Security", "GICS Sector"]
    ].dropna()

    # Generate portfolios for all seven strategies
    orders = experiments(
        returns,
        metadata,
        INDIA_LEADERS
    )

    initial_capital = 100000

    results = {}
    equity = {}

    for name, trades in orders.groupby("Strategy"):

        daily = simulate(returns, trades)

        # Calculate risk metrics before rescaling
        metrics = report(daily["Value"])

        # Convert simulation to ₹1 lakh capital
        scale = initial_capital / CAPITAL

        values = daily["Value"] * scale

        equity[name] = values

        results[name] = {
            "Final Capital": values.iloc[-1],
            "Return (%)": metrics["Return"] * 100,
            "Volatility (%)": metrics["Volatility"] * 100,
            "Sharpe": metrics["Sharpe"],
            "Sortino": metrics["Sortino"],
            "Drawdown (%)": metrics["Drawdown"] * 100,
            "Fees": daily["Fee"].sum() * scale
        }

    # Create comparison table
    comparison = pd.DataFrame(results).T

    comparison = comparison.sort_values(
        "Return (%)",
        ascending=False
    )

    print("\nINDIAN STRATEGY COMPARISON")

    print(comparison.round(2).to_string())

    # Save results
    comparison.to_csv(
        RESULTS_DIR / "indian_backtest_results.csv"
    )

    pd.DataFrame(equity).to_csv(
        RESULTS_DIR / "indian_equity_curves.csv"
    )

    orders.to_csv(
        RESULTS_DIR / "indian_portfolios.csv",
        index=False
    )

    print("\nIndian backtesting completed!")

    return comparison