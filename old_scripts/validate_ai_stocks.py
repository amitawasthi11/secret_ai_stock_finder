
import pandas as pd
import numpy as np

# Load historical daily log returns
returns = pd.read_csv(
    "sp500_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# Same chronological split as PCA
split = int(len(returns) * 0.8)
test = returns.iloc[split:]

# Load rankings created from training PCA
candidates = pd.read_csv(
    "hidden_ai_stocks.csv",
    index_col=0
)

# Use known AI leaders available in the data
leaders = [
    "NVDA", "AMD", "AVGO", "MSFT", "GOOGL"
]
leaders = [s for s in leaders if s in test.columns]

if not leaders:
    raise ValueError("No AI leaders available.")

# Equal-weight average daily log return of leaders
ai_reference = test[leaders].mean(axis=1)

# Select top 10 available candidates
top_stocks = [
    s for s in candidates.index
    if s in test.columns
][:10]

# Compare their returns with the AI reference
results = []

for stock in top_stocks:
    correlation = test[stock].corr(ai_reference)

    results.append({
        "Stock": stock,
        "AI_Score": candidates.loc[stock, "AI_Score"],
        "Test_Correlation": correlation
    })

results = pd.DataFrame(results)

print("\nOut-of-sample validation:")
print(results.to_string(index=False))

results.to_csv("validation_results.csv", index=False)

