<img align="right" src="logo.png" alt="" width="116">

# AlphaMatrix

**Which stocks move like tech stocks, even outside the tech sector?**

AlphaMatrix explores that question in India and the United States. You can find companies whose shares moved like a group of technology stocks, then see what would have happened if you had invested in them.

[Explore without Python](#explore-without-python) · [See the results](#what-happened-to-the-money) · [Run the app](#run-the-app) · [Under the hood](#under-the-hood)

## A surprising result

Imagine picking a stock because it often rises and falls with companies like NVIDIA and Microsoft. Would that have made you money?

**Vertiv (VRT) ranked second** among 419 US candidates. It continued to move with the technology group during the test. Yet in the simulated portfolio, Vertiv accounted for **$579 of the $1,632 loss**.

That's the distinction at the heart of AlphaMatrix. Two stocks can move together while both lose value. A high score tells you where to look for a relationship. It cannot tell you whether the price will go up or how much money a company earns from AI.

[See Vertiv’s ranking](data/results/hidden_ai_stocks_new.csv) · [See each stock’s gain or loss](data/results/attribution.csv)

## Explore without Python

On GitHub, choose **Code → Download ZIP**. Extract the folder and double-click **[markets.html](markets.html)**. The report opens in your browser and works offline.

1. **Choose India or the US.** The charts use rupees for India and dollars for the US.
2. **Start with PCA.** This is the basic strategy. It splits the money equally among the ten highest-ranked eligible stocks.
3. **Switch from portfolio value to drawdown.** Drawdown shows how far the portfolio fell from its previous high. If ₹100 grows to ₹120 and then falls to ₹90, the drawdown is 25%.
4. **Open the stock screen.** Search for a company you know. Compare its score with those of companies in other industries.

The [Streamlit app](#run-the-app) adds individual price charts, technical indicators and sector filters. Here’s its India overview.

![AlphaMatrix showing the India portfolio alongside the NIFTY 50 and its largest decline](screenshots/Screenshot%202026-12-13%20061911.png)

## What happened to the money?

A **backtest** applies a set of rules to historical prices. In the saved Streamlit example, the simulation ran from **8 May to 11 December 2026**. Each market had its own starting amount and a benchmark, or comparison investment.

| Market | Starting amount | Basic strategy ended at | Benchmark ended at |
|---|---:|---:|---:|
| India | ₹1,00,000 | ₹1,03,837 (+3.84%) | NIFTY 50 · ₹1,07,113 (+7.11%) |
| US | $10,000 | $8,368 (−16.32%) | SPY · $9,601 (−3.99%) |

**The India portfolio made money and still fell behind the market.** In the US, both lost money, and the strategy lost more. None of the seven strategies beat its benchmark in this period.

<details>
<summary><strong>Compare all seven strategies</strong> · returns after simulated trading fees</summary>

| Strategy | What changes? | India | US |
|---|---|---:|---:|
| PCA | Split money equally across the top ten stocks | +3.84% | −16.32% |
| Momentum | Give recent price gains a say in the ranking | −2.58% | −24.90% |
| Inverse volatility | Allocate more to stocks with smaller price swings | +1.35% | −15.76% |
| Minimum variance | Account for how the stocks move together to reduce portfolio swings | −1.19% | −15.16% |
| Sector cap | Allow at most four stocks from any one sector | +3.84% | −16.32% |
| Trend filter | Switch to cash when a broad market measure falls below its 200-day average | +3.84% | −16.32% |
| Ridge blend | Combine the original score with a statistical return forecast | −11.96% | −14.69% |

The sector cap and trend filter produced the same daily balances as PCA in this run. In the US, minimum variance reduced the worst drawdown from 25.05% to 21.57%, but the portfolio still lost 15.16%.

[India daily balances](data/results/indian_benchmark_comparison.csv) · [US daily balances](research/equity.csv)

</details>

<details>
<summary><strong>Why does the offline India report show different numbers?</strong></summary>

The two reports use different saved datasets. The Streamlit example above starts with ₹1,00,000 on 8 May and uses 396 stocks with complete histories. The offline report starts with ₹10,000 on 11 May and uses 433 stocks aligned to the NIFTY 50 trading calendar. The different dates and stock lists affect percentage returns.

[Check which stocks the offline report includes](india/coverage.csv)

</details>

## Run the app

The interactive dashboard uses **Python, Streamlit and Plotly**. These PowerShell commands use the project’s own virtual environment. Development used Python 3.15 on Windows.

```powershell
git clone https://github.com/amitawasthi11/secret_ai_stock_finder.git
cd secret_ai_stock_finder
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Already downloaded the ZIP? Open PowerShell in the extracted folder and start at the third command.

Open [localhost:8501](http://localhost:8501). The app reads the included reports. Candlestick charts need an internet connection to fetch daily prices. Press **Ctrl+C** to stop the app.

| [Stock screener](screenshots/Screenshot%202026-12-13%20062109.png) | [Risk analytics](screenshots/Screenshot%202026-12-13%20062348.png) |
|---|---|
| ![Company search, price history and moving averages](screenshots/Screenshot%202026-12-13%20062109.png) | ![Portfolio risk measures and drawdown over time](screenshots/Screenshot%202026-12-13%20062348.png) |

## Under the hood

**Learn patterns → Rank stocks → Test on later dates → Compare with the market**

AlphaMatrix learns patterns from the first 80% of trading days. Every 21 sessions, it updates the model using the history available at that point. A decision made after one trading day closes takes effect at the next close.

<details>
<summary><strong>How the score works</strong> · PCA, noise filtering and validation</summary>

| Streamlit dataset | India | US |
|---|---|---|
| Reference group | TCS, Infosys, HCLTech, Persistent Systems, Netweb | NVIDIA, AMD, Broadcom, Microsoft, Alphabet |
| Complete stock histories | 396 | 495 |
| Eligible candidates | 375 | 419 |
| Initial training / test days | 592 / 149 | 601 / 151 |
| Initial components retained | 8 | 14 |

1. **Prepare prices.** [data.py](src/data.py) converts adjusted closing prices to daily log returns. The model standardizes each stock using the training period.
2. **Find common movements.** Principal component analysis (PCA) summarizes hundreds of return series as a smaller set of shared patterns. [model.py](src/model.py) retains eigenvalues above the Marchenko–Pastur threshold $(1+\sqrt{N/T})^2$, where $N$ counts stocks and $T$ counts training dates.
3. **Rank candidates.** [ranking.py](src/ranking.py) averages the reference stocks’ PCA weight vectors and scales the average to unit length. Each stock’s dot product with that vector becomes its `AI_Score`. The ranking excludes reference companies and the IT sector.
4. **Test the relationship.** [validation.py](src/validation.py) measures how closely each candidate moves with the reference group on later dates. It repeats the comparison after subtracting each series’ estimated response to the broader market. This helps separate a shared market rally from a more specific relationship.

</details>

<details>
<summary><strong>How portfolios are simulated</strong> · execution, costs and risk</summary>

[backtest.py](src/backtest.py) refits the model on an expanding window. [portfolio_sim.py](src/portfolio_sim.py) lets weights drift between trades and charges 0.10% on each amount bought or sold. The benchmark pays an initial purchase fee. Ending values use the last closing prices without a final sale.

[Risk metrics](src/risk.py) use 252 trading sessions per year and a zero risk-free rate. [Attribution](src/attribution.py) breaks the US baseline result into individual gains, losses and fees.

</details>

<details>
<summary><strong>Rebuild the reports</strong> · commands and output folders</summary>

From the repository root, activate the virtual environment with `.\.venv\Scripts\Activate.ps1`. Save copies first if you want to keep the original reports.

| Command | Output |
|---|---|
| `python main.py --market both --open` | Rebuild both offline reports and open the market selector |
| `python main.py --market us --open` | US report in [research/](research/) |
| `python main.py --market india --open` | India report in [india/](india/) |
| `python -m src.backtest --compare` | US comparison of PCA, momentum and inverse volatility |
| `python -m src.attribution` | US contribution by stock |

To rebuild the **Streamlit India** comparison from the bundled returns, run both commands in order.

```powershell
python -c "from src.backtest import indian_backtest; indian_backtest()"
python -c "from src.visualization import indian_performance_dashboard; indian_performance_dashboard()"
```

For fresh **offline** reports, run `python main.py --market both --download --open`. This replaces the India snapshot and saves the refreshed US data separately. Use `--fresh` in place of `--download` to reuse the downloads. Provider availability and incomplete histories can change the stock list.

</details>

## What to keep in mind

The model uses current company lists and keeps stocks with complete price histories. This can leave out companies that disappeared or listed recently. The simulation assumes fractional shares and omits taxes, slippage and market impact. The NIFTY 50 price index excludes dividends, while the stock series use adjusted prices.

These results cover one short period that was reviewed repeatedly during development. A fresh period would provide a stronger test. AlphaMatrix is a research project and does not place trades.

**Data sources** · [NSE Indices](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500) · [S&P 500 constituents](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) · [Yahoo Finance](https://finance.yahoo.com/) via [yfinance](https://github.com/ranaroussi/yfinance) and the chart endpoint
## Daily dashboard refresh

Run python -m streamlit run app.py from the project root. The dashboard uses a rolling three-year window and checks the latest completed weekday close in Mumbai or New York. The backtest and its start date can change as the window moves. The original lesson CSVs remain untouched.

On the default GitHub branch enable Actions and allow workflow writes to the branch. The Refresh AlphaMatrix daily closes workflow runs at 10:37, 12:37 and 15:37 UTC for India and 20:37, 21:37 and 23:37 UTC for USA on weekdays. It commits one validated ZIP per market when needed. Each update adds binary data to Git history. For long-term deployment consider external object storage. GitHub scheduling can be delayed. Run workflow_dispatch to request a manual refresh.

The app also builds missing daily snapshots on demand. Keep the app directory writable. Active sessions check for a date rollover every minute. Missing weekday closes (including exchange holidays), unavailable feeds and failed calculations hide results and retry after five minutes. Standard weekday closes are conservative on early-close and special-session days. Failed data is never filled with prior prices. Only complete stock histories qualify. A missing benchmark, missing reference stocks, fewer than 300 usable series or under 95% current price coverage block publication.

Run python test_daily.py for offline regression checks. Run python -m src.daily India or python -m src.daily USA for a specific market.
