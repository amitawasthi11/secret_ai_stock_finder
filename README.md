# Secret AI Stock Finder

Extract this whole folder. Open research/index.html directly for the offline dashboard.
In PowerShell, open the extracted project folder containing main.py and use your existing virtual environment or run:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Commands

- python -m src.backtest regenerates the original selection history.
- python -m src.backtest --compare compares PCA, momentum and inverse volatility. Inspect data/results/volatility_history.csv for target weights and momentum_comparison.csv for daily results.
- python main.py --open rebuilds all seven simulations and opens research/index.html. It uses the included historical snapshot and requires no downloads.
- python main.py --download --open requests a fresh membership table and three years of adjusted Yahoo Finance prices including SPY. This optional network path can fail due to provider changes or throttling. It writes data/refresh.zip and refreshed/index.html separately. Use python main.py --fresh to reuse it.
- The original practice modules are learning exercises. Some download prices and overwrite the original lesson CSVs. Keep the original ZIP for reproducibility.

## Reading the code

1. src/backtest.py fits PCA and chooses the number of components from training data using the Marchenko–Pastur threshold. The original score projects each stock onto a normalized average of the five reference loadings. The first 80% of observations seed the model. Every 21 sessions the training window expands and the model refits.
2. Each signal uses only returns through the prior close. The portfolio trades at the next close, then weights drift. Each purchase and sale costs 0.1% of traded value. Positions are marked to market at the end without a liquidation fee. SPY is buy-and-hold with an entry fee.
3. The top ten eligible PCA stocks receive equal weights in the baseline. The momentum variant reselects stocks using equal parts PCA percentile and average return percentile across 21, 63 and 126 sessions. The inverse volatility variant retains the PCA picks and uses normalized reciprocal standard deviations of the last 63 daily log returns. See src/portfolio_sim.py.
4. Minimum variance uses Ledoit-Wolf covariance and long-only optimization with a 20% maximum target weight. The sector variant allows four positions per sector. The trend rule switches to zero-interest cash when a daily equal-weight universe index is below its 200-day mean on a signal day. These last two rules did not change the baseline in this sample.
5. Ridge blend averages PCA and predicted-return percentiles. It fits a standardized Ridge regression using 21/63/126-day trailing log returns and 63-day volatility, targeting subsequent 21-day cross-sectional excess log returns. Training labels end by the signal date.
6. research/ contains risk metrics, equity curves, allocations, attribution and a searchable screen. The screen is a separate full-history ranking and is never used in earlier portfolio decisions. The dashboard embeds its data. To serve it privately use python -m http.server 8000 --bind 127.0.0.1 --directory research.

## Limits

Fixed membership, sector labels and requiring a complete history introduce selection bias. Cap and fee assumptions are simplified. Repeated analysis of the same short period makes these results exploratory. No trading connection is included. Returns and weights in CSVs are decimals. Risk ratios use 252 sessions and a zero risk-free rate. Entry fees affect total return and drawdown, while daily volatility uses close-to-close changes.

## India and US comparison

Open markets.html to switch between India (INR) and US (USD) offline. Rebuild from the project root:

    python main.py --market india --open
    python main.py --market us --open
    python main.py --market both --open
    python main.py --market india --download --open

The last command updates data/india.zip using the NIFTY 500 membership CSV from https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500 and three years of daily Yahoo Finance adjusted closes. Run both after a refresh to rebuild the combined file. India results go to india/ and US results to research/ or refreshed/. Legacy lesson scripts, including src.backtest --compare, are US-only.

India uses the NIFTY 50 (^NSEI) trading calendar, excluding today. It retains stocks with complete histories; see india/coverage.csv. The reference basket in src/config.py is a technology proxy, not a measure of AI revenue. Stocks classified as Information Technology and the reference basket are excluded from the candidate list. The NIFTY 50 price index excludes dividends while stock prices are adjusted. Fees are illustrative, fractional shares are assumed, and Indian taxes and execution constraints are not modeled. Market returns are independent, with no currency conversion or joint trading calendar.
