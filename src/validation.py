import numpy as np
import pandas as pd
from .ranking import LEADERS

def validate(test, candidates, top_n=10):
    leaders = [s for s in LEADERS if s in test.columns]
    if not leaders:
        raise ValueError("No AI reference stocks in test data")
    reference = test[leaders].mean(axis=1)
    stocks = [s for s in candidates.index if s in test.columns][:top_n]
    return pd.DataFrame([{
        "Stock": s, "AI_Score": candidates.loc[s, "AI_Score"],
        "Test_Correlation": test[s].corr(reference)
    } for s in stocks])

def market_model(series, market):
    aligned = pd.concat([series, market], axis=1).dropna()
    if len(aligned) < 3 or aligned.iloc[:, 1].std() == 0:
        raise ValueError("Insufficient aligned market observations")
    beta, alpha = np.polyfit(aligned.iloc[:, 1], aligned.iloc[:, 0], 1)
    return alpha, beta

def adjusted_validation(train, test, candidates, market, top_n=10):
    # Market returns must have dates matching the stock returns.
    market = market.reindex(train.index.union(test.index))
    leaders = [s for s in LEADERS if s in train.columns]
    if not leaders:
        raise ValueError("No AI reference stocks in train data")
    ai_train, ai_test = train[leaders].mean(axis=1), test[leaders].mean(axis=1)
    ai_a, ai_b = market_model(ai_train, market.reindex(train.index))
    ai_resid = ai_test - (ai_a + ai_b * market.reindex(test.index))
    rows = []
    for stock in [s for s in candidates.index if s in train.columns][:top_n]:
        a, b = market_model(train[stock], market.reindex(train.index))
        resid = test[stock] - (a + b * market.reindex(test.index))
        rows.append({"Stock": stock, "Raw_Correlation": test[stock].corr(ai_test),
                     "Market_Adjusted_Correlation": resid.corr(ai_resid)})
    return pd.DataFrame(rows)
