# Secret AI Stock Finder

Research prototype using S&P 500 historical returns, PCA, a Marchenko–Pastur noise benchmark, factor-exposure ranking, sector filtering, and out-of-sample correlation checks.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

`python main.py` uses existing PCA weights and cached sector labels. `python main.py --full` refits the PCA and recalculates the RMT benchmark (slower). `python main.py --market` downloads SPY to calculate market-adjusted test correlations. Combine flags if needed.

## Layout

- `src/data.py`: historical price loading, return preprocessing, time split
- `src/model.py`: PCA and Marchenko–Pastur benchmark
- `src/ranking.py`: AI-leader signature and non-tech sector filtering
- `src/validation.py`: test correlation and market-adjusted validation
- `main.py`: pipeline entry point
- `data/`: historical CSV data and cached results
- `old_scripts/`: your original scripts, preserved for reference

## Limitations

- Scores are PCA signature projections, **not** AI revenue estimates or investment recommendations.
- Current S&P 500 membership and sector labels can create survivorship / historical classification bias.
- The sector metadata cache contains only companies previously included in your original `hidden_ai_stocks.csv`; it does **not** represent the complete current S&P 500 universe. For a full refreshed screen, download and save the complete membership/sector table.
- RMT threshold is a theoretical benchmark, not a calibrated significance test for financial time series.
- PCA rankings are trained on the first 80% of return dates; remaining dates are reserved for validation.
- The market-adjusted test measures residual co-movement, not AI-specific causation.
