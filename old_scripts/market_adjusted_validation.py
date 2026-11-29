
import pandas as pd
import numpy as np
import yfinance as yf

# Load existing returns
returns = pd.read_csv(
    "sp500_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# Load selected candidates
candidates = pd.read_csv(
    "hidden_ai_stocks.csv",
    index_col=0
)

# Download SPY covering our return dates
start = returns.index.min() - pd.Timedelta(days=7)
end = returns.index.max() + pd.Timedelta(days=7)

spy = yf.download(
    "SPY",
    start=start,
    end=end,
    auto_adjust=True,
    progress=False
)

close = spy["Close"]

# Handle yfinance's possible MultiIndex output
if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]

market = np.log(close / close.shift(1))
market.name = "Market"

# Align market returns with stock returns
market = market.reindex(returns.index)

# Chronological train/test split
split = int(len(returns) * 0.8)

train = returns.iloc[:split]
test = returns.iloc[split:]

market_train = market.iloc[:split]
market_test = market.iloc[split:]

leaders = ["NVDA", "AMD", "AVGO", "MSFT", "GOOGL"]
leaders = [s for s in leaders if s in returns.columns]

# Equal-weight AI reference
ai_train = train[leaders].mean(axis=1)
ai_test = test[leaders].mean(axis=1)

def fit_market_model(stock_returns, market_returns):
    aligned = pd.concat(
        [stock_returns, market_returns],
        axis=1
    ).dropna()

    x = aligned.iloc[:, 1].values
    y = aligned.iloc[:, 0].values

    beta, alpha = np.polyfit(x, y, 1)

    return alpha, beta

def get_residuals(stock_returns, market_returns, alpha, beta):
    return stock_returns - (alpha + beta * market_returns)

# Fit AI reference market model on training data
ai_alpha, ai_beta = fit_market_model(
    ai_train, market_train
)

ai_residual = get_residuals(
    ai_test, market_test, ai_alpha, ai_beta
)

results = []

top_stocks = [
    s for s in candidates.index
    if s in returns.columns
][:10]

for stock in top_stocks:
    # Fit stock's market relationship on training data
    alpha, beta = fit_market_model(
        train[stock], market_train
    )

    # Apply training coefficients to unseen test data
    stock_residual = get_residuals(
        test[stock], market_test, alpha, beta
    )

    raw_corr = test[stock].corr(ai_test)
    adjusted_corr = stock_residual.corr(ai_residual)

    results.append({
        "Stock": stock,
        "Raw_Correlation": raw_corr,
        "Market_Adjusted_Correlation": adjusted_corr
    })

results = pd.DataFrame(results)

print(results.to_string(index=False))

results.to_csv(
    "market_adjusted_results.csv",
    index=False
)
