import numpy as np
import pandas as pd
from .config import RESULTS_DIR

LEADERS = ["NVDA", "AMD", "AVGO", "MSFT", "GOOGL"]
EXCLUDED = set(LEADERS + ["GOOG"])

def score_stocks(weights):
    present = [s for s in LEADERS if s in weights.index]
    if not present:
        raise ValueError("No known AI leaders found in PCA weights")
    signature = weights.loc[present].mean(axis=0)
    norm = np.linalg.norm(signature)
    if norm == 0:
        raise ValueError("AI signature has zero magnitude")
    # Projection score, not a probability or a cosine similarity.
    return (weights @ (signature / norm)).drop(labels=list(EXCLUDED), errors="ignore").sort_values(ascending=False).rename("AI_Score")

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
