import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.model import rmt_summary
from src.ranking import score_stocks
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


def select_stocks(
    historical_data,
    metadata,
    top_n=10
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
    scores = score_stocks(weights)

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

    # Step 9: Select top stocks
    selected = candidates.head(top_n)

    if len(selected) < top_n:
        raise ValueError("Insufficient eligible stocks.")

    return selected, n_components


def main():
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
        selected, n_components = select_stocks(
            historical_data,
            metadata,
            TOP_N
        )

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
    main()
