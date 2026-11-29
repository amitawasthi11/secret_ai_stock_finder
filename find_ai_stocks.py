
import pandas as pd
import numpy as np

# Load PCA component weights
weights = pd.read_csv(
    "pca_weights.csv",
    index_col=0
)

# Known AI-related companies
ai_leaders = ["NVDA", "AMD", "AVGO", "MSFT", "GOOGL"]

# Keep leaders present in our dataset
ai_leaders = [
    stock for stock in ai_leaders
    if stock in weights.index
]

if not ai_leaders:
    raise ValueError("No AI leaders found in PCA weights.")

# Average component weights of AI leaders
ai_signature = weights.loc[ai_leaders].mean(axis=0)

# Normalize the signature
norm = np.linalg.norm(ai_signature)

if norm == 0:
    raise ValueError("AI signature has zero magnitude.")

ai_signature = ai_signature / norm

# Calculate similarity with every stock
scores = weights @ ai_signature

# Exclude known AI leaders
scores = scores.drop(index=ai_leaders)

# Rank highest-scoring stocks
ranking = scores.sort_values(ascending=False)

print("Top 20 candidates:")
print(ranking.head(20))

ranking.to_csv("ai_candidates.csv")

