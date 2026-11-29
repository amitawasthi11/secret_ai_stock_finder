
import pandas as pd
import numpy as np

# Step 1: Load our saved stock prices
prices = pd.read_csv(
    "stock_prices.csv",
    index_col=0,
    parse_dates=True
)

# Step 2: Calculate log returns
log_returns = np.log(
    prices / prices.shift(1)
)

# Step 3: Remove the first missing row
log_returns = log_returns.dropna()

# Step 4: Display results
print("Log Returns:")
print(log_returns.head())

# Step 5: Check dimensions
print("Shape:", log_returns.shape)

# Step 6: Save returns
log_returns.to_csv("stock_returns.csv")


# Step 7: Calculate mean for each stock
mean_returns = log_returns.mean()

# Step 8: Calculate standard deviation
std_returns = log_returns.std()

# Step 9: Standardize returns
standardized_returns = (
    log_returns - mean_returns
) / std_returns

# Step 10: Verify standardization
print("\nMean after standardization:")
print(standardized_returns.mean().round(4))

print("\nStandard deviation after standardization:")
print(standardized_returns.std().round(4))

# Step 11: Save standardized data
standardized_returns.to_csv(
    "standardized_returns.csv"
)
