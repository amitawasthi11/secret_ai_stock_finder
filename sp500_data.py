import pandas as pd
import yfinance as yf
import requests
from io import StringIO

# Step 1: Get S&P 500 companies
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

headers = {
    "User-Agent": "MyStockResearchProject/1.0 (educational research)"
}

response = requests.get(
    url,
    headers=headers,
    timeout=30
)

response.raise_for_status()

# Step 2: Read the HTML table
table = pd.read_html(StringIO(response.text))[0]

# Step 3: Extract stock symbols
tickers = (
    table["Symbol"]
    .str.replace(".", "-", regex=False)
    .tolist()
)

print("Total stocks:", len(tickers))

# Step 4: Download stock prices
data = yf.download(
    tickers,
    period="3y",
    auto_adjust=True,
    progress=False,
    threads=False
)

# Step 5: Extract closing prices
prices = data["Close"]

# Step 6: Remove stocks with too much missing data
prices = prices.loc[
    :,
    prices.notna().mean() >= 0.95
]

# Step 7: Save the dataset
prices.to_csv("sp500_prices.csv")

print("Dataset shape:", prices.shape)