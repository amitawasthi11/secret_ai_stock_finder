"""Build reproducible offline research reports from a bundled or refreshed snapshot."""
import argparse
import os
import zipfile
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from src.config import DATA_DIR, RESULTS_DIR, BASE_DIR, INDIA_LEADERS
from src.data import load_returns, prepare_returns, refresh_snapshot, refresh_india
from src.portfolio_sim import simulate, CAPITAL, FEE
from src.backtest import experiments, rank_candidates
from src.ranking import rank_with_momentum
from src.risk import report


def inputs(fresh, market="us"):
    if market == "india":
        if not (DATA_DIR/"india.zip").exists():
            refresh_india()
        with zipfile.ZipFile(DATA_DIR/"india.zip") as archive:
            prices = pd.read_csv(archive.open("prices.csv"), index_col=0, parse_dates=True)
            meta = pd.read_csv(archive.open("metadata.csv"), index_col=0)
        benchmark = prices.pop("^NSEI")
        returns = prepare_returns(prices)
        if not set(INDIA_LEADERS).issubset(returns.columns):
            raise ValueError("Missing reference stock. Review INDIA_LEADERS in src/config.py")
        return returns, meta[["Security","GICS Sector"]], benchmark

    if fresh:
        with zipfile.ZipFile(DATA_DIR/"refresh.zip") as archive:
            prices = pd.read_csv(archive.open("prices.csv"), index_col=0, parse_dates=True)
            meta = pd.read_csv(archive.open("metadata.csv"), index_col=0)
        spy = prices.pop("SPY")
        return prepare_returns(prices), meta, spy
    meta = pd.read_csv(RESULTS_DIR/"hidden_ai_stocks_new.csv", index_col="Ticker")
    bench = pd.read_csv(RESULTS_DIR/"daily_portfolio.csv", index_col=0, parse_dates=True)
    return load_returns("sp500_returns_new.csv"), meta[["Security","GICS Sector"]], bench.SPY


def run(fresh=False, market="us"):
    india = market == "india"
    leaders = INDIA_LEADERS if india else None
    benchmark = "NIFTY 50" if india else "SPY"
    returns, metadata, spy = inputs(fresh, market)
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing or not metadata.index.is_unique:
        raise ValueError("Duplicate tickers or invalid trading dates")
    folder = BASE_DIR / ("india" if india else "refreshed" if fresh else "research")
    folder.mkdir(exist_ok=True)
    orders = experiments(returns, metadata, leaders)
    curves, metrics, attribution = {}, {}, []
    for name, trades in orders.groupby("Strategy", sort=False):
        ledger = []
        daily = simulate(returns, trades, ledger)
        curves[name] = daily.Value
        metrics[name] = dict(**report(daily.Value), Fees=daily.Fee.sum())
        rows = pd.DataFrame(ledger, columns=["Date","Ticker","Gross","Fees"])
        rows["Strategy"] = name
        rows["Net"] = rows.Gross - rows.Fees
        np.testing.assert_allclose(rows.Net.sum(), daily.Value.iloc[-1]-CAPITAL, atol=1e-6)
        attribution.append(rows)
    equity = pd.DataFrame(curves)
    spy = spy.reindex(equity.index)
    if spy.isna().any():
        raise ValueError("Benchmark dates do not match the evaluation period")
    equity[benchmark] = spy/spy.iloc[0]*CAPITAL/(1+FEE)
    metrics[benchmark] = dict(**report(equity[benchmark]), Fees=CAPITAL-equity[benchmark].iloc[0])
    summary = pd.DataFrame(metrics).T.rename_axis("Strategy")
    latest, k = rank_candidates(returns, metadata, leaders)
    screen = rank_with_momentum(latest, returns).rename_axis("Ticker").reset_index()
    if india:
        screen = screen.rename(columns={"GICS Sector":"Industry"})
        coverage = metadata.rename(columns={"GICS Sector":"Industry"}).copy()
        coverage["Complete"] = coverage.index.isin(returns.columns)
        coverage["Eligible"] = coverage.index.isin(screen.Ticker)
        coverage.to_csv(folder/"coverage.csv")
    print(summary.round(4).to_string())
    equity.to_csv(folder/"equity.csv", index_label="Date")
    summary.to_csv(folder/"metrics.csv")
    orders.to_csv(folder/"allocations.csv", index=False)
    pd.concat(attribution).groupby(["Strategy","Ticker"])[["Gross","Fees","Net"]].sum().to_csv(folder/"attribution.csv")
    screen.to_csv(folder/"screen.csv", index=False)
    return folder


def dashboard(folder):
    import json
    tables = {p: json.loads(pd.read_csv(folder/(p+".csv")).to_json(orient="records"))
              for p in ["equity","metrics","allocations","attribution","screen"]}
    html = (BASE_DIR/"src"/"dashboard.html").read_text(encoding="utf8")
    if folder.name == "india":
        html = (html.replace("SPY", "NIFTY 50").replace("USD","INR").replace("en-US","en-IN")
                .replace("$10,000","₹10,000").replace("'$'+Math.round", "'₹'+Math.round")
                .replace("per dollar", "per rupee")
                .replace("Walk-forward research", "India · NIFTY 500")
                .replace("NIFTY 50 includes an entry fee.", "NIFTY 50 is a price index with a simulated entry fee. Stocks use adjusted prices. Fractional holdings are assumed.")
                .replace("Historical simulation", "Technology reference basket · " + ", ".join(INDIA_LEADERS) + ". Historical simulation"))
    else:
        html = html.replace("Walk-forward research", "US · S&amp;P 500")
    (folder/"index.html").write_text(html.replace("__DATA__", json.dumps(tables).replace("<", r"\u003c")), encoding="utf8")


def combined(us, india):
    """Single offline file with independent reports and no currency conversion."""
    import html
    page = BASE_DIR/"markets.html"
    content = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Finder · Markets</title>
<style>body{margin:0;background:#102d3d;color:white;font:16px system-ui}
nav{padding:10px 3%}select{font:inherit;padding:6px;margin-left:10px;border-radius:6px}
iframe{border:0;width:100%;height:calc(100dvh - 58px);display:block}iframe[hidden]{display:none}</style>
<nav>Market <select aria-label="Market" onchange="document.querySelectorAll('iframe').forEach((f,i)=>f.hidden=i!==this.selectedIndex)">
<option>India · INR</option><option>United States · USD</option></select></nav>"""
    for name, report in [("India",india),("US",us)]:
        attr = " hidden" if name == "US" else ""
        src = html.escape(report.read_text(encoding="utf8"), quote=True)
        content += f'<iframe title="{name}"{attr} srcdoc="{src}"></iframe>'
    page.write_text(content+"</html>", encoding="utf8")
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download and analyze a fresh snapshot")
    parser.add_argument("--fresh", action="store_true", help="Reuse the last downloaded snapshot")
    parser.add_argument("--open", action="store_true", help="Open dashboard after analysis")
    parser.add_argument("--market", choices=["us","india","both"], default="us")
    args = parser.parse_args()
    markets = ["us","india"] if args.market == "both" else [args.market]
    pages = []
    for market in markets:
        if args.download:
            (refresh_india if market == "india" else refresh_snapshot)()
        folder = run(args.download or args.fresh, market)
        dashboard(folder)
        pages.append(folder/"index.html")
    page = combined(*pages) if len(pages) == 2 else pages[0]
    print(page)
    if args.open:
        import webbrowser
        webbrowser.open(page.as_uri())
