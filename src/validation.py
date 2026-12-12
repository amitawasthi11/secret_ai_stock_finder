import numpy as np
import pandas as pd
from .ranking import LEADERS

def validate(test, candidates, top_n=10):
    leaders = [s for s in LEADERS if s in test.columns]
    if not leaders:
        raise ValueError("No AI reference stocks in test data")
    reference = test[leaders].mean(axis=1)
    stocks = [s for s in candidates.index if s in test.columns][:top_n]
    return pd.DataFrame([{
        "Stock": s, "AI_Score": candidates.loc[s, "AI_Score"],
        "Test_Correlation": test[s].corr(reference)
    } for s in stocks])

def market_model(series, market):
    aligned = pd.concat([series, market], axis=1).dropna()
    if len(aligned) < 3 or aligned.iloc[:, 1].std() == 0:
        raise ValueError("Insufficient aligned market observations")
    beta, alpha = np.polyfit(aligned.iloc[:, 1], aligned.iloc[:, 0], 1)
    return alpha, beta

def adjusted_validation(
    train,
    test,
    candidates,
    market,
    top_n=10,
    reference_stocks=None
):
    # Market returns must have dates matching the stock returns.
    market = market.reindex(train.index.union(test.index))
    if reference_stocks is None:
     reference_stocks = LEADERS

    leaders = [
    s for s in reference_stocks
    if s in train.columns
    ]
    if not leaders:
        raise ValueError("No AI reference stocks in train data")
    ai_train, ai_test = train[leaders].mean(axis=1), test[leaders].mean(axis=1)
    ai_a, ai_b = market_model(ai_train, market.reindex(train.index))
    ai_resid = ai_test - (ai_a + ai_b * market.reindex(test.index))
    rows = []
    for stock in [s for s in candidates.index if s in train.columns][:top_n]:
        a, b = market_model(train[stock], market.reindex(train.index))
        resid = test[stock] - (a + b * market.reindex(test.index))
        rows.append({"Stock": stock, "Raw_Correlation": test[stock].corr(ai_test),
                     "Market_Adjusted_Correlation": resid.corr(ai_resid)})
    return pd.DataFrame(rows)

def validate_indian_stocks():
    """Validate Indian AI candidates on unseen data."""

    from .data import load_returns, split_returns
    from .config import INDIA_LEADERS, RESULTS_DIR

    # Step 1: Load Indian returns
    returns = load_returns("nifty500_returns.csv")

    train, test = split_returns(returns)

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)

    # Step 2: Load discovered candidates
    candidates = pd.read_csv(
        RESULTS_DIR / "indian_hidden_ai_stocks.csv",
        index_col="Ticker"
    )

    candidates = candidates.sort_values(
        "AI_Score",
        ascending=False
    )

    # Step 3: Create Indian AI reference basket
    ai_returns = test[INDIA_LEADERS].mean(axis=1)

    # Step 4: Calculate correlations
    correlations = test[
        candidates.index
    ].corrwith(ai_returns)

    # Step 5: Add validation results
    results = candidates.copy()

    results["Test_Correlation"] = correlations

    print("\nTop 30 Indian Validation Results:")

    print(results.head(30).to_string())

    # Step 6: Compare top 30 with remaining stocks
    top_30 = results.head(30)

    remaining = results.iloc[30:]

    top_average = top_30["Test_Correlation"].mean()

    remaining_average = (
        remaining["Test_Correlation"].mean()
    )

    # Step 7: Calculate rank correlation
    rank_corr = results["AI_Score"].rank().corr(
        results["Test_Correlation"].rank()
    )

    print("\n--- INDIAN MODEL PERFORMANCE ---")

    print(
        "Top 30 Average:",
        round(top_average, 4)
    )

    print(
        "Remaining Average:",
        round(remaining_average, 4)
    )

    print(
        "Spearman Correlation:",
        round(rank_corr, 4)
    )

    # Step 8: Save results
    results.to_csv(
        RESULTS_DIR / "indian_validation_results.csv",
        index_label="Ticker"
    )

    print("\nIndian validation completed!")

    return results

def validate_indian_market():
    """Calculate NIFTY-adjusted stock correlations."""

    import zipfile

    from .data import load_returns, split_returns
    from .config import (
        INDIA_LEADERS,
        DATA_DIR,
        RESULTS_DIR
    )

    # Load Indian returns
    returns = load_returns("nifty500_returns.csv")

    train, test = split_returns(returns)

    # Load discovered candidates
    candidates = pd.read_csv(
        RESULTS_DIR / "indian_validation_results.csv",
        index_col="Ticker"
    )

    candidates = candidates.sort_values(
        "AI_Score",
        ascending=False
    )

    # Load existing NIFTY 50 benchmark
    with zipfile.ZipFile(DATA_DIR / "india.zip") as archive:

        prices = pd.read_csv(
            archive.open("prices.csv"),
            index_col=0,
            parse_dates=True
        )

    nifty_prices = prices["^NSEI"].sort_index()

    # Calculate logarithmic market returns
    market_returns = np.log(
        nifty_prices / nifty_prices.shift(1)
    )

    # Match stock trading dates
    market_returns = market_returns.reindex(
        returns.index
    )

    print(
        "Missing benchmark dates:",
        market_returns.isna().sum()
    )

    if market_returns.reindex(test.index).isna().any():
        raise ValueError("Missing test-period benchmark data.")

    # Calculate market-adjusted correlations
    adjusted = adjusted_validation(
        train=train,
        test=test,
        candidates=candidates,
        market=market_returns,
        top_n=len(candidates),
        reference_stocks=INDIA_LEADERS
    )

    adjusted = adjusted.set_index("Stock")

    # Combine results
    results = candidates.join(
        adjusted,
        how="left"
    )

    print("\nTOP 30 ADJUSTED RESULTS:")

    print(results.head(30).to_string())

    # Compare performance
    top_30 = results.head(30)

    remaining = results.iloc[30:]

    print("\n--- MARKET ADJUSTED PERFORMANCE ---")

    print(
        "Top 30 Adjusted:",
        round(
            top_30["Market_Adjusted_Correlation"].mean(),
            4
        )
    )

    print(
        "Remaining Adjusted:",
        round(
            remaining["Market_Adjusted_Correlation"].mean(),
            4
        )
    )

    # Save results
    results.to_csv(
        RESULTS_DIR / "indian_market_adjusted.csv",
        index_label="Ticker"
    )

    print("\nMarket-adjusted results saved!")

    return results

def rolling_indian_correlation(window=30):
    """Calculate rolling market-adjusted correlations."""

    import zipfile

    from .data import load_returns, split_returns
    from .config import INDIA_LEADERS, DATA_DIR, RESULTS_DIR

    # Load stock returns
    returns = load_returns("nifty500_returns.csv")

    train, test = split_returns(returns)

    # Load NIFTY 50 prices
    with zipfile.ZipFile(DATA_DIR / "india.zip") as archive:

        prices = pd.read_csv(
            archive.open("prices.csv"),
            index_col=0,
            parse_dates=True
        )

    nifty = prices["^NSEI"].sort_index()

    market = np.log(nifty / nifty.shift(1))

    market_train = market.reindex(train.index)
    market_test = market.reindex(test.index)

    if market_test.isna().any():
        raise ValueError("Missing NIFTY test-period data.")

    # Calculate AI basket returns
    ai_train = train[INDIA_LEADERS].mean(axis=1)
    ai_test = test[INDIA_LEADERS].mean(axis=1)

    # Calculate AI residual returns
    alpha, beta = market_model(
        ai_train,
        market_train
    )

    ai_residuals = ai_test - (
        alpha + beta * market_test
    )

    # Load previously discovered candidates
    candidates = pd.read_csv(
        RESULTS_DIR / "indian_market_adjusted.csv",
        index_col="Ticker"
    )

    # Select top 10 by original AI score
    selected = candidates.nlargest(
        10, "AI_Score"
    ).index

    rolling_results = pd.DataFrame(
        index=test.index
    )

    # Calculate rolling correlations
    for ticker in selected:

        alpha, beta = market_model(
            train[ticker],
            market_train
        )

        residuals = test[ticker] - (
            alpha + beta * market_test
        )

        rolling_results[ticker] = (
            residuals
            .rolling(window=window)
            .corr(ai_residuals)
        )

    # Calculate stability statistics
    stability = pd.DataFrame({
        "Average": rolling_results.mean(),
        "Minimum": rolling_results.min(),
        "Maximum": rolling_results.max(),
        "Std": rolling_results.std(),
        "Latest": rolling_results.iloc[-1]
    })

    stability["Positive_Percentage"] = (
        rolling_results.gt(0).sum()
        / rolling_results.count()
        * 100
    )

    stability = stability.sort_values(
        "Average",
        ascending=False
    )

    print("\nINDIAN CORRELATION STABILITY:")

    print(stability.round(4).to_string())

    # Save results
    rolling_results.to_csv(
        RESULTS_DIR / "indian_rolling_correlations.csv"
    )

    stability.to_csv(
        RESULTS_DIR / "indian_correlation_stability.csv"
    )

    print("\nRolling analysis completed!")

    return rolling_results, stability