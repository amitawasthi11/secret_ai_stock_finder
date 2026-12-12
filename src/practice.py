import yfinance as yf

# Select five stocks
tickers = ["NVDA", "MSFT", "GOOGL", "AMD", "AVGO"]

# Download historical stock prices
data = yf.download(
    tickers,
    period="1y",
    interval="1d",
    auto_adjust=True,
    progress=True
)

# Display downloaded data
print(data.head())

# Check dataset size
print("\nShape:", data.shape)

# Check available columns
print("\nColumns:", data.columns)