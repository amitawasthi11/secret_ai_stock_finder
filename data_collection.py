
import yfinance as yf
import pandas as pd
import numpy as np

# Step 1: Select companies
stocks = ["NVDA", "MSFT", "GOOGL", "AMD", "AVGO"]

# Step 2: Download 3 years of data
data = yf.download(
    tickers=stocks,
    period="3y",
    auto_adjust=True,
    progress=False
)

# Step 3: Extract closing prices
prices = data["Close"]

# Step 4: Display first five rows
print(prices.head())

# Step 5: Inspect the dimensions
print("Shape:", prices.shape)

# Step 6: Check for missing values
print("Missing values:")
print(prices.isnull().sum())
prices.to_csv("stock_prices.csv")