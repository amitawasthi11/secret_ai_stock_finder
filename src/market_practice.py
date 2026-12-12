import numpy as np
import pandas as pd
import yfinance as yf

from src.data import load_returns, split_returns
from src.config import RESULTS_DIR, AI_LEADERS
from src.validation import market_model


# ==========================================
# 1. LOAD STOCK RETURNS
# ==========================================

returns = load_returns("sp500_returns_new.csv")

train, test = split_returns(returns)

print("Training shape:", train.shape)
print("Testing shape:", test.shape)


# ==========================================
# 2. DOWNLOAD MARKET DATA
# ==========================================

start_date = returns.index.min() - pd.Timedelta(days=7)
end_date = returns.index.max() + pd.Timedelta(days=1)

spy = yf.download(
    "SPY",
    start=start_date.strftime("%Y-%m-%d"),
    end=end_date.strftime("%Y-%m-%d"),
    auto_adjust=True,
    progress=True
)

if spy.empty:
    raise ValueError("SPY download failed.")

market_prices = spy["Close"]

if isinstance(market_prices, pd.DataFrame):
    market_prices = market_prices.iloc[:, 0]


# ==========================================
# 3. CALCULATE MARKET RETURNS
# ==========================================

market_returns = np.log(
    market_prices / market_prices.shift(1)
).dropna()

market_returns = market_returns.reindex(returns.index)

if market_returns.isna().any():
    raise ValueError("Missing SPY returns on stock trading dates.")

market_train = market_returns.reindex(train.index)
market_test = market_returns.reindex(test.index)

print("\nMarket Returns:")
print(market_returns.head())


# ==========================================
# 4. CALCULATE NVIDIA ALPHA AND BETA
# ==========================================

alpha, beta = market_model(
    train["NVDA"],
    market_train
)

print("\nNVIDIA Market Model")
print("Alpha:", round(alpha, 6))
print("Beta:", round(beta, 4))


# ==========================================
# 5. CALCULATE RESIDUAL RETURNS
# ==========================================

expected_returns = alpha + beta * market_test

residual_returns = test["NVDA"] - expected_returns

comparison = pd.DataFrame({
    "Actual_Return": test["NVDA"],
    "Market_Return": market_test,
    "Expected_Return": expected_returns,
    "Residual_Return": residual_returns
})

print("\nNVIDIA Residual Analysis:")
print(comparison.head(10))

# ==========================================
# 6. LOAD HIDDEN AI CANDIDATES
# ==========================================

from src.validation import adjusted_validation

candidates = pd.read_csv(
    RESULTS_DIR / "hidden_ai_stocks_new.csv",
    index_col="Ticker"
)

print("\nTotal Candidates:", len(candidates))


# ==========================================
# 7. MARKET-ADJUSTED VALIDATION
# ==========================================

adjusted_results = adjusted_validation(
    train=train,
    test=test,
    candidates=candidates,
    market=market_returns,
    top_n=len(candidates)
)

print("\nMarket-Adjusted Results:")

print(
    adjusted_results.head(20).to_string(index=False)
)


# ==========================================
# 8. MERGE COMPANY INFORMATION
# ==========================================

adjusted_results = adjusted_results.rename(
    columns={"Stock": "Ticker"}
)

final_results = candidates.reset_index().merge(
    adjusted_results,
    on="Ticker",
    how="left",
    validate="one_to_one"
)


# ==========================================
# 9. CALCULATE CORRELATION CHANGE
# ==========================================

final_results["Correlation_Change"] = (
    final_results["Market_Adjusted_Correlation"]
    - final_results["Raw_Correlation"]
)

print("\nOriginal Top 20 Candidates:")

print(
    final_results.head(20).to_string(index=False)
)


# ==========================================
# 10. RANK BY ADJUSTED CORRELATION
# ==========================================

adjusted_ranking = final_results.sort_values(
    "Market_Adjusted_Correlation",
    ascending=False
).reset_index(drop=True)

adjusted_ranking.index += 1

print("\nTOP 20 MARKET-ADJUSTED CANDIDATES:")

print(
    adjusted_ranking[
        [
            "Ticker",
            "Security",
            "GICS Sector",
            "AI_Score",
            "Raw_Correlation",
            "Market_Adjusted_Correlation"
        ]
    ].head(20).to_string()
)


# ==========================================
# 11. MODEL PERFORMANCE COMPARISON
# ==========================================

top_30 = final_results.head(30)

remaining = final_results.iloc[30:]

print("\n--- MODEL PERFORMANCE ---")

print(
    "Top 30 Raw Correlation:",
    round(top_30["Raw_Correlation"].mean(), 4)
)

print(
    "Top 30 Adjusted Correlation:",
    round(
        top_30["Market_Adjusted_Correlation"].mean(),
        4
    )
)

print(
    "Remaining Adjusted Correlation:",
    round(
        remaining["Market_Adjusted_Correlation"].mean(),
        4
    )
)


# ==========================================
# 12. SAVE RESULTS
# ==========================================

output_file = (
    RESULTS_DIR / "market_adjusted_results_new.csv"
)

final_results.to_csv(
    output_file,
    index=False
)

print("\nResults saved successfully!")
print(output_file)

# ==========================================
# 13. ROLLING CORRELATION ANALYSIS
# ==========================================

print("\n--- Rolling Correlation Analysis ---")

selected_stocks = [
    "ETN",
    "VRT",
    "PWR",
    "CEG",
    "NFLX",
    "AMZN"
]

window = 30


# ==========================================
# 14. CALCULATE AI BASKET RESIDUALS
# ==========================================

ai_train = train[AI_LEADERS].mean(axis=1)
ai_test = test[AI_LEADERS].mean(axis=1)

ai_alpha, ai_beta = market_model(
    ai_train,
    market_train
)

ai_residuals = ai_test - (
    ai_alpha + ai_beta * market_test
)


# ==========================================
# 15. CALCULATE ROLLING CORRELATIONS
# ==========================================

rolling_results = pd.DataFrame(index=test.index)

for ticker in selected_stocks:

    alpha, beta = market_model(
        train[ticker],
        market_train
    )

    stock_residuals = test[ticker] - (
        alpha + beta * market_test
    )

    rolling_corr = (
        stock_residuals
        .rolling(window=window)
        .corr(ai_residuals)
    )

    rolling_results[ticker] = rolling_corr


# ==========================================
# 16. DISPLAY RESULTS
# ==========================================

print("\nLast 10 Rolling Correlations:")

print(
    rolling_results.tail(10).round(4)
)


# ==========================================
# 17. CALCULATE STABILITY STATISTICS
# ==========================================

stability = pd.DataFrame({
    "Average_Correlation": rolling_results.mean(),
    "Minimum_Correlation": rolling_results.min(),
    "Maximum_Correlation": rolling_results.max(),
    "Correlation_Std": rolling_results.std(),
    "Latest_Correlation": rolling_results.iloc[-1]
})

stability["Positive_Percentage"] = (
    rolling_results.gt(0).sum()
    / rolling_results.count()
    * 100
)

stability = stability.sort_values(
    "Average_Correlation",
    ascending=False
)

print("\nCorrelation Stability:")

print(stability.round(4).to_string())


# ==========================================
# 18. SAVE RESULTS
# ==========================================

rolling_results.to_csv(
    RESULTS_DIR / "rolling_correlations.csv"
)

stability.to_csv(
    RESULTS_DIR / "correlation_stability.csv"
)

print("\nRolling analysis completed successfully!")