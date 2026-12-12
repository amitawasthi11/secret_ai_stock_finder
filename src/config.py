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