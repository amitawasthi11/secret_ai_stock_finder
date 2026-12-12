import requests
import pandas as pd
import numpy as np
import yfinance as yf

from io import StringIO
from .config import SP500_URL, RAW_DIR, PROCESSED_DIR, TRAIN_RATIO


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

def get_sp500_tickers() -> list[str]:
    """Fetch and clean S&P 500 ticker symbols."""

    companies = fetch_sp500_metadata()

    tickers = companies["Symbol"].tolist()

    tickers = [
        ticker.replace(".", "-")
        for ticker in tickers
    ]

    return tickers


def load_prices() -> pd.DataFrame:
    """Load historical stock prices."""

    prices = pd.read_csv(
        RAW_DIR / "sp500_prices.csv",
        index_col=0,
        parse_dates=True
    )

    return prices.sort_index()


def prepare_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily logarithmic returns."""

    # Remove stocks with missing prices
    clean = prices.dropna(axis=1)

    # Calculate logarithmic returns
    returns = np.log(clean / clean.shift(1)).dropna()

    # Remove stocks with zero volatility
    returns = returns.loc[:, returns.std() > 0]

    return returns


def load_returns() -> pd.DataFrame:
    """Load previously calculated stock returns."""

    returns = pd.read_csv(
        PROCESSED_DIR / "sp500_returns.csv",
        index_col=0,
        parse_dates=True
    )

    return returns.sort_index()


def split_returns(
    returns: pd.DataFrame,
    fraction: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split historical returns into training and testing datasets."""

    index = int(len(returns) * fraction)

    train = returns.iloc[:index]
    test = returns.iloc[index:]

    return train, test