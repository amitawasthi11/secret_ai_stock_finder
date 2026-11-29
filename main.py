import argparse
import numpy as np
import pandas as pd
from src.data import DATA_DIR, load_prices, load_returns, prepare_returns, split_returns
from src.model import fit_pca, rmt_summary
from src.ranking import score_stocks, load_sector_metadata, filter_nontech
from src.validation import validate, adjusted_validation

def run(full=False, market=False):
    prices = load_prices()
    calculated = prepare_returns(prices)
    returns = load_returns()
    print("Prices:", prices.shape, "Returns:", returns.shape)
    print("Returns match saved CSV:",
          calculated.shape == returns.shape
          and calculated.index.equals(returns.index)
          and calculated.columns.equals(returns.columns)
          and np.allclose(calculated.to_numpy(), returns.to_numpy(), rtol=1e-10, atol=1e-12))
    train, test = split_returns(returns)
    print("Train/test:", train.shape, test.shape)

    if full:
        weights, variance, mse = fit_pca(train, test)
        weights.to_csv(DATA_DIR / "pca_weights.csv")
        print("Top-10 explained variance (%):", round(100 * variance.sum(), 2))
        print("Test reconstruction MSE:", round(mse, 4))
        rmt, upper = rmt_summary(train)
        rmt.to_csv(DATA_DIR / "rmt_components.csv", index=False)
        print("MP upper boundary:", round(upper, 4),
              "Candidate components:", int(rmt.Above_MP.sum()))
    else:
        # Quick mode uses your existing fitted PCA weights; no retraining.
        weights = pd.read_csv(DATA_DIR / "pca_weights.csv", index_col=0)

    scores = score_stocks(weights)
    scores.to_csv(DATA_DIR / "ai_candidates.csv")
    candidates = filter_nontech(scores, load_sector_metadata())
    candidates.to_csv(DATA_DIR / "hidden_ai_stocks.csv")
    print("\nTop non-tech candidates:\n", candidates.head(10).to_string())
    results = validate(test, candidates)
    results.to_csv(DATA_DIR / "validation_results.csv", index=False)
    print("\nValidation:\n", results.to_string(index=False))

    if market:
        import yfinance as yf
        spy = yf.download("SPY", start=(returns.index.min() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                          end=(returns.index.max() + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
        close = spy["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        market_returns = np.log(close / close.shift(1))
        adjusted = adjusted_validation(train, test, candidates, market_returns)
        adjusted.to_csv(DATA_DIR / "market_adjusted_results.csv", index=False)
        print("\nMarket-adjusted validation:\n", adjusted.to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Secret AI Stock Finder")
    parser.add_argument("--full", action="store_true", help="Refit PCA and calculate RMT")
    parser.add_argument("--market", action="store_true", help="Download SPY and calculate market-adjusted validation")
    args = parser.parse_args()
    run(full=args.full, market=args.market)
