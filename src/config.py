from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"

# AI reference stocks
AI_LEADERS = ["NVDA", "MSFT", "GOOGL", "AMD", "AVGO"]

# Model configuration
TRAIN_RATIO = 0.8
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Optional walk-forward experiment. The remaining weight goes to PCA.
MOMENTUM_WINDOWS = (21, 63, 126)
MOMENTUM_WEIGHT = 0.50

# Research settings
LOOKBACK = 63
REGIME_DAYS = 200
MAX_WEIGHT = 0.20
SECTOR_LIMIT = 0.40

INDIA_LEADERS = ["TCS.NS", "INFY.NS", "HCLTECH.NS", "PERSISTENT.NS", "NETWEB.NS"]
NIFTY_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]
