from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def load_prices():
    return pd.read_csv(DATA_DIR / "sp500_prices.csv", index_col=0, parse_dates=True).sort_index()

def prepare_returns(prices):
    clean = prices.dropna(axis=1)
    returns = np.log(clean / clean.shift(1)).dropna()
    return returns.loc[:, returns.std() > 0]

def load_returns():
    return pd.read_csv(DATA_DIR / "sp500_returns.csv", index_col=0, parse_dates=True).sort_index()

def split_returns(returns, fraction=0.8):
    index = int(len(returns) * fraction)
    return returns.iloc[:index], returns.iloc[index:]
