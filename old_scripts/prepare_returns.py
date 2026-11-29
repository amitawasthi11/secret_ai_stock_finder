
import pandas as pd
import numpy as np

# 1. Load downloaded prices
prices = pd.read_csv(
    "sp500_prices.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# 2. Remove stocks with any remaining missing prices
prices = prices.dropna(axis=1)

# 3. Calculate daily log returns
returns = np.log(prices / prices.shift(1))

# 4. Remove the first missing row
returns = returns.dropna()

# 5. Remove stocks with zero return volatility
returns = returns.loc[:, returns.std() > 0]

# 6. Standardize returns
X = (returns - returns.mean()) / returns.std()

# 7. Save datasets
returns.to_csv("sp500_returns.csv")
X.to_csv("sp500_standardized.csv")

print("Prices shape:", prices.shape)
print("Returns shape:", returns.shape)
print("Standardized shape:", X.shape)

print("Remaining missing values:", X.isna().sum().sum())
