"""Build a consistent rolling three-year snapshot per exchange."""
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import tempfile
import zipfile

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import BASE_DIR, INDIA_LEADERS, AI_LEADERS
from src.data import fetch_nifty500_metadata, fetch_sp500_metadata, prepare_returns
from src.backtest import experiments, rank_candidates
from src.portfolio_sim import CAPITAL, FEE, simulate

MARKETS = {
    "India": ("Asia/Kolkata", time(15, 30), "^NSEI", "NIFTY 50", 100000),
    "USA": ("America/New_York", time(16), "SPY", "SPY", 10000)
}


def target(market, now=None):
    zone, close, *_ = MARKETS[market]
    local = (now or datetime.now(ZoneInfo(zone))).astimezone(ZoneInfo(zone))
    day = local.date() - timedelta(days=int(local.time() < close))
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return pd.Timestamp(day)


def universe(market):
    if market == "India":
        meta = fetch_nifty500_metadata().rename(columns={
            "Industry": "GICS Sector", "Company Name": "Security"})
        meta["Symbol"] = meta.Symbol.str.strip() + ".NS"
    else:
        meta = fetch_sp500_metadata()
        meta["Symbol"] = meta.Symbol.str.replace(".", "-", regex=False)
    if not meta.Symbol.is_unique:
        raise ValueError('Duplicate symbols')
    return meta.set_index("Symbol")[["Security", "GICS Sector"]].dropna()


def download(symbols, day):
    data = yf.download(symbols, start=(day - pd.DateOffset(years=3)).date(),
                       end=(day + pd.Timedelta(days=1)).date(), auto_adjust=True,
                       progress=False, threads=5, timeout=15, ignore_tz=True)
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    return close.sort_index().loc[:day].where(lambda x: np.isfinite(x) & (x > 0))


def build(market, day):
    _, _, ticker, label, capital = MARKETS[market]
    bench = download([ticker], day)[ticker].dropna()
    if len(bench) < 650 or bench.index[-1] != day or not bench.index.is_unique:
        raise ValueError("Benchmark close unavailable or holiday")
    meta = universe(market)
    names = meta.index.tolist()
    if len(names) < 450:
        raise ValueError("Incomplete membership list")
    batches = [download(names[i:i+40], day) for i in range(0, len(names), 40)]
    prices = pd.concat(batches, axis=1).reindex(index=bench.index, columns=names)
    if prices.iloc[-1].count() < len(names)*0.95:
        raise ValueError("Incomplete closing prices")
    prices = prices.dropna(axis=1)
    returns = prepare_returns(prices)
    leaders = INDIA_LEADERS if market == "India" else AI_LEADERS
    if len(returns.columns) < 300 or not set(leaders).issubset(returns.columns):
        raise ValueError("Insufficient coverage or missing reference stocks")
    override = leaders if market == "India" else None
    orders = experiments(returns, meta, override)
    equity = pd.DataFrame({
        name: simulate(returns, trades).Value * (capital / CAPITAL)
        for name, trades in orders.groupby("Strategy")
    })
    aligned = bench.reindex(equity.index)
    equity[label] = aligned / aligned.iloc[0] * capital / (1 + FEE)
    ranked, _ = rank_candidates(returns, meta, override)
    stocks = ranked.rename_axis("Ticker").reset_index()
    result = equity, stocks, prices.loc[:, stocks.Ticker]
    validate(result, market, day)
    return result


def validate(result, market, day):
    equity, stocks, prices = result
    expected = {"PCA", "Momentum", "Minimum variance", "Inverse volatility",
                "Trend filter", "Sector cap", "Ridge blend", MARKETS[market][3]}
    if set(equity.columns) != expected or len(stocks) < 10 or not stocks.Ticker.is_unique:
        raise ValueError("Incomplete strategies or rankings")
    if not np.isfinite(stocks.AI_Score).all() or set(stocks.Ticker) != set(prices.columns):
        raise ValueError("Invalid ranking or screener coverage")
    for frame in (equity, prices):
        if (frame.empty or frame.index[-1] != day or not frame.index.is_unique
                or not frame.index.is_monotonic_increasing or not np.isfinite(frame).all().all()
                or (frame <= 0).any().any()):
            raise ValueError("Invalid or outdated series")


def snapshot(market, day):
    path = BASE_DIR / f"daily-{market}.zip"
    if path.exists():
        with zipfile.ZipFile(path) as archive:
            if archive.comment == day.date().isoformat().encode():
                frames = tuple(pd.read_csv(archive.open(name), index_col=0, parse_dates=[0] if name != "stocks" else False)
                               for name in ("equity", "stocks", "prices"))
                validate(frames, market, day)
                return frames
    result = build(market, day)
    if day != target(market):
        raise ValueError("Session changed during refresh")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.comment = day.date().isoformat().encode()
            for name, frame in zip(("equity", "stocks", "prices"), result):
                archive.writestr(name, frame.to_csv())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    import sys
    market = sys.argv[1]
    date = target(market)
    print(snapshot(market, date)[0].tail(1))
