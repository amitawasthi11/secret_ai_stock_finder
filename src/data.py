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

def refresh_snapshot():
    """Download a new snapshot separately. Only publish a validated file."""
    from .config import DATA_DIR, AI_LEADERS
    companies = fetch_sp500_metadata().set_index("Symbol")
    companies.index = companies.index.str.strip().str.replace(".", "-", regex=False)
    if len(companies) < 490 or not companies.index.is_unique:
        raise ValueError("Incomplete or duplicate membership list")
    prices = download_stock_prices(companies.index.tolist() + ["SPY"])
    prices = prices.loc[prices.index < pd.Timestamp.now().normalize()]
    if len(prices) < 500 or "SPY" not in prices or prices.SPY.isna().any():
        raise ValueError("Incomplete benchmark or price data")
    returns = prepare_returns(prices.drop(columns="SPY"))
    if len(returns.columns) < 400 or not set(AI_LEADERS) <= set(returns) or not np.isfinite(returns).all().all():
        raise ValueError("Insufficient coverage. Original snapshot retained.")
    tmp = DATA_DIR / "refresh.tmp"
    import zipfile
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("prices.csv", prices.to_csv())
        archive.writestr("metadata.csv", companies[["Security","GICS Sector"]].to_csv())
    tmp.replace(DATA_DIR / "refresh.zip")


def india_close(symbol):
    """Daily Yahoo adjusted closes, dated in India Standard Time."""
    from urllib.parse import quote
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(symbol, safe="")
    response = requests.get(url, params={"range":"3y", "interval":"1d"},
                            headers={"User-Agent":"Mozilla/5.0"}, timeout=18)
    response.raise_for_status()
    chart = response.json()["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata")
    prices = chart["indicators"]["adjclose"][0]["adjclose"]
    close = pd.Series(prices, index=dates.tz_localize(None).normalize(), name=symbol, dtype=float)
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    return close[~close.index.duplicated(keep="last") & (close.index < today)].sort_index()


def refresh_india():
    from .config import INDIA_LEADERS, NIFTY_URLS, DATA_DIR
    from concurrent.futures import ThreadPoolExecutor
    import zipfile
    import time
    for url in NIFTY_URLS:
        try:
            response = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=18)
            response.raise_for_status()
            meta = pd.read_csv(StringIO(response.content.decode("utf-8-sig")))
            meta = meta[["Symbol","Company Name","Industry"]].dropna()
            if 490 <= len(meta) <= 520 and meta.Symbol.is_unique:
                break
        except (requests.RequestException, ValueError, KeyError):
            continue
    else:
        raise RuntimeError("Could not retrieve NIFTY 500 metadata. Existing snapshot retained.")
    meta["Ticker"] = meta.Symbol.str.strip() + ".NS"
    meta = meta.set_index("Ticker").rename(columns={"Company Name":"Security","Industry":"GICS Sector"})
    bench = india_close("^NSEI").dropna()
    if len(bench) < 600 or (bench <= 0).any():
        raise ValueError("NIFTY 50 history incomplete")

    def fetch(symbol):
        for delay in (0, 2):
            time.sleep(delay)
            try:
                return india_close(symbol).reindex(bench.index)
            except (requests.RequestException, ValueError, TypeError, IndexError, KeyError):
                pass
        return pd.Series(index=bench.index, name=symbol, dtype=float)

    series = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, prices in enumerate(pool.map(fetch, meta.index), 1):
            series.append(prices)
            if i % 50 == 0:
                print(f"India: fetched {i}/{len(meta)} symbols", flush=True)
    panel = pd.concat(series, axis=1)
    panel = panel.where((panel > 0) & np.isfinite(panel))
    usable = panel.dropna(axis=1)
    missing = set(INDIA_LEADERS) - set(usable)
    print("Complete histories:", len(usable.columns), "Missing references:", missing)
    if len(usable.columns) < 350 or missing:
        raise ValueError("Insufficient India history. Existing snapshot retained.")
    panel = pd.concat([panel, bench], axis=1)
    tmp = DATA_DIR/"india.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("prices.csv", panel.to_csv(index_label="Date"))
        archive.writestr("metadata.csv", meta.to_csv())
    tmp.replace(DATA_DIR/"india.zip")

def fetch_nifty500_metadata() -> pd.DataFrame:
    """Fetch NIFTY 500 company information."""

    from .config import NIFTY_URLS

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    for url in NIFTY_URLS:

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=20
            )

            response.raise_for_status()

            companies = pd.read_csv(
                StringIO(response.text)
            )

            return companies

        except requests.RequestException as error:
            print("Download failed:", error)

    raise ValueError("Unable to download NIFTY 500 data.")

def get_nifty500_tickers() -> list[str]:
    """Extract and format NSE ticker symbols."""

    companies = fetch_nifty500_metadata()

    tickers = (
        companies["Symbol"]
        .dropna()
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    # Add NSE suffix
    tickers = [
        ticker + ".NS"
        for ticker in tickers
    ]

    return tickers

def download_nifty500_prices():
    """Download three years of NIFTY 500 prices."""

    tickers = get_nifty500_tickers()

    print("Total tickers:", len(tickers))

    prices = download_stock_prices(
        tickers,
        period="3y"
    )

    print("Dataset shape:", prices.shape)

    print("Missing values:", prices.isnull().sum().sum())

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RAW_DIR / "nifty500_prices.csv"

    prices.to_csv(file_path)

    print("Prices saved to:", file_path)

    return prices

def prepare_nifty500_returns():
    """Clean Indian stock prices and calculate returns."""

    # Load Indian stock prices
    prices = load_prices("nifty500_prices.csv")

    print("Original shape:", prices.shape)

    # Check missing data
    missing = prices.isna().sum()

    print("Total missing values:", missing.sum())

    print("Stocks with missing data:", (missing > 0).sum())

    # Calculate logarithmic returns
    returns = prepare_returns(prices)

    if returns.empty:
        raise ValueError("No usable returns available.")

    print("Returns shape:", returns.shape)

    print(
        "Stocks removed:",
        prices.shape[1] - returns.shape[1]
    )

    # Save Indian returns separately
    save_returns(
        returns,
        filename="nifty500_returns.csv"
    )

    return returns