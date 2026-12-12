import requests
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from io import StringIO
from .config import SP500_URL, RAW_DIR, PROCESSED_DIR, TRAIN_RATIO


# ==========================================
# 1. FETCH S&P 500 COMPANY INFORMATION
# ==========================================

def fetch_sp500_metadata() -> pd.DataFrame:
    """Fetch S&P 500 company names, symbols and sectors."""

    headers = {
        "User-Agent": "SecretAIStockFinder/1.0 (Educational Project)"
    }

    response = requests.get(
        SP500_URL,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))

    companies = tables[0]

    return companies


# ==========================================
# 2. EXTRACT AND CLEAN TICKER SYMBOLS
# ==========================================

def get_sp500_tickers() -> list[str]:
    """Extract ticker symbols compatible with Yahoo Finance."""

    companies = fetch_sp500_metadata()

    tickers = companies["Symbol"].tolist()

    # Convert BRK.B to BRK-B
    tickers = [
        ticker.replace(".", "-")
        for ticker in tickers
    ]

    return tickers


# ==========================================
# 3. DOWNLOAD HISTORICAL STOCK PRICES
# ==========================================

def download_stock_prices(
    tickers: list[str],
    period: str = "3y"
) -> pd.DataFrame:
    """Download adjusted daily closing prices."""

    data = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=True,
        threads=True
    )

    # Check whether download was successful
    if data.empty:
        raise ValueError("No stock prices downloaded.")

    # Extract closing prices
    prices = data["Close"]

    # Ensure output is always a DataFrame
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Sort dates from oldest to newest
    prices = prices.sort_index()

    return prices


# ==========================================
# 4. SAVE DOWNLOADED STOCK PRICES
# ==========================================

def save_prices(prices: pd.DataFrame) -> None:
    """Save downloaded prices to a CSV file."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RAW_DIR / "sp500_prices_new.csv"

    prices.to_csv(file_path)

    print(f"\nPrices saved to: {file_path}")


# ==========================================
# 5. LOAD HISTORICAL STOCK PRICES
# ==========================================

def load_prices(
    filename: str = "sp500_prices.csv"
) -> pd.DataFrame:
    """Load historical stock prices from CSV."""

    file_path = RAW_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Price file not found: {file_path}"
        )

    prices = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return prices.sort_index()


# ==========================================
# 6. CALCULATE LOGARITHMIC RETURNS
# ==========================================

def prepare_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily logarithmic stock returns."""

    # Remove stocks containing missing prices
    clean = prices.dropna(axis=1)

    # Calculate daily logarithmic returns
    returns = np.log(clean / clean.shift(1)).dropna()

    # Remove stocks with zero volatility
    returns = returns.loc[:, returns.std() > 0]

    return returns


# ==========================================
# 7. SAVE CALCULATED RETURNS
# ==========================================

def save_returns(
    returns: pd.DataFrame,
    filename: str = "sp500_returns_new.csv"
) -> None:
    """Save calculated returns to a CSV file."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    file_path = PROCESSED_DIR / filename

    returns.to_csv(file_path)

    print(f"\nReturns saved to: {file_path}")


# ==========================================
# 8. LOAD CALCULATED RETURNS
# ==========================================

def load_returns(
    filename: str = "sp500_returns.csv"
) -> pd.DataFrame:
    """Load previously calculated stock returns."""

    file_path = PROCESSED_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Returns file not found: {file_path}"
        )

    returns = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return returns.sort_index()


# ==========================================
# 9. SPLIT TRAINING AND TESTING DATA
# ==========================================

def split_returns(
    returns: pd.DataFrame,
    fraction: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split returns chronologically into training and testing data."""

    if not 0 < fraction < 1:
        raise ValueError(
            "Training fraction must be between 0 and 1."
        )

    index = int(len(returns) * fraction)

    train = returns.iloc[:index]
    test = returns.iloc[index:]

    return train, test

def standardize_returns(
    train: pd.DataFrame,
    test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:

    scaler = StandardScaler()

    # Learn mean and standard deviation from training data
    train_scaled = scaler.fit_transform(train)

    # Apply the same transformation to testing data
    test_scaled = scaler.transform(test)

    # Convert NumPy arrays back to DataFrames
    train_scaled = pd.DataFrame(
        train_scaled,
        index=train.index,
        columns=train.columns
    )

    test_scaled = pd.DataFrame(
        test_scaled,
        index=test.index,
        columns=test.columns
    )

    return train_scaled, test_scaled