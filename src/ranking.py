import numpy as np
import pandas as pd
from .config import RESULTS_DIR, MOMENTUM_WINDOWS, MOMENTUM_WEIGHT

LEADERS = ["NVDA", "AMD", "AVGO", "MSFT", "GOOGL"]
EXCLUDED = set(LEADERS + ["GOOG"])

def score_stocks(weights, leaders=None):
    excluded = EXCLUDED if leaders is None else set(leaders)
    leaders = LEADERS if leaders is None else leaders
    present = [s for s in leaders if s in weights.index]
    if not present:
        raise ValueError("No known AI leaders found in PCA weights")
    signature = weights.loc[present].mean(axis=0)
    norm = np.linalg.norm(signature)
    if norm == 0:
        raise ValueError("AI signature has zero magnitude")
    # Projection score, not a probability or a cosine similarity.
    return (weights @ (signature / norm)).drop(labels=list(excluded), errors="ignore").sort_values(ascending=False).rename("AI_Score")

def load_sector_metadata():
    # The uploaded archive has sector information in hidden_ai_stocks.csv,
    # but not for all companies. This is sufficient to reproduce the original
    # non-tech shortlist without a live network call.
    file = RESULTS_DIR / "hidden_ai_stocks.csv"
    if not file.exists():
        raise FileNotFoundError("Missing cached sector data: " + str(file))
    metadata = pd.read_csv(file, index_col=0)
    return metadata[["Security", "GICS Sector"]]

def filter_nontech(scores, metadata):
    # Only stocks with known sector metadata can be classified.
    combined = scores.to_frame().join(metadata, how="inner")
    return combined.loc[combined["GICS Sector"] != "Information Technology"].sort_values("AI_Score", ascending=False)


def rank_with_momentum(candidates, history):
    """Combine percentile ranks within the same eligible universe."""
    if not 0 <= MOMENTUM_WEIGHT <= 1:
        raise ValueError("Momentum weight must be between zero and one.")
    if not MOMENTUM_WINDOWS or min(MOMENTUM_WINDOWS) < 1 or len(history) < max(MOMENTUM_WINDOWS):
        raise ValueError("Check momentum windows and available trading days.")

    ranked = candidates.copy()
    recent = history.loc[:, ranked.index].tail(max(MOMENTUM_WINDOWS))
    if not np.isfinite(recent.to_numpy()).all():
        raise ValueError("Missing or invalid return in momentum window.")

    # Log returns add over time. expm1 converts the sum to a simple return.
    columns = []
    for days in MOMENTUM_WINDOWS:
        column = f"Return_{days}d"
        ranked[column] = np.expm1(recent.tail(days).sum())
        columns.append(column)

    ranked["AI_Rank"] = ranked["AI_Score"].rank(pct=True)
    ranked["Momentum_Rank"] = ranked[columns].rank(pct=True).mean(axis=1)
    ranked["Combined_Score"] = (
        (1 - MOMENTUM_WEIGHT) * ranked["AI_Rank"]
        + MOMENTUM_WEIGHT * ranked["Momentum_Rank"]
    )
    return ranked.sort_values("Combined_Score", ascending=False, kind="stable")
