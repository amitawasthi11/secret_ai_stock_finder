import pandas as pd
import numpy as np

from sklearn.decomposition import PCA

from src.data import (
    load_returns,
    split_returns,
    standardize_returns
)

from src.model import rmt_summary


# ==========================================
# 1. LOAD DATA
# ==========================================

returns = load_returns("sp500_returns_new.csv")

train, test = split_returns(returns)

train_scaled, test_scaled = standardize_returns(
    train,
    test
)

print("Training shape:", train_scaled.shape)
print("Testing shape:", test_scaled.shape)


# ==========================================
# 2. RANDOM MATRIX THEORY
# ==========================================

rmt_results, mp_upper = rmt_summary(train)

print("\nMarchenko-Pastur Boundary:")
print(round(mp_upper, 4))

print("\nTop 20 Eigenvalues:")
print(rmt_results.head(20).to_string(index=False))


# ==========================================
# 3. AUTOMATIC COMPONENT SELECTION
# ==========================================

n_components = int(rmt_results["Above_MP"].sum())

print("\nSelected components:", n_components)

if n_components == 0:
    raise ValueError("No components above MP boundary.")


# ==========================================
# 4. TRAIN PCA MODEL
# ==========================================

pca = PCA(
    n_components=n_components,
    svd_solver="full"
)

pca.fit(train_scaled)

train_pca = pca.transform(train_scaled)
test_pca = pca.transform(test_scaled)

print("\nOriginal shape:", train_scaled.shape)
print("PCA shape:", train_pca.shape)


# ==========================================
# 5. EXPLAINED VARIANCE
# ==========================================

variance = pca.explained_variance_ratio_

print("\nExplained Variance:")

for i, value in enumerate(variance):
    print(f"PC{i+1}: {value * 100:.2f}%")

print(
    f"\nTotal variance: {variance.sum() * 100:.2f}%"
)


# ==========================================
# 6. EXTRACT PCA WEIGHTS
# ==========================================

weights = pd.DataFrame(
    pca.components_.T,
    index=train.columns,
    columns=[
        f"PC{i+1}" for i in range(n_components)
    ]
)

print("\nPCA Weights:")
print(weights.head())

print("\nWeights shape:", weights.shape)


# ==========================================
# 7. AI LEADER SIGNATURES
# ==========================================

ai_leaders = [
    "NVDA",
    "AMD",
    "MSFT",
    "GOOGL",
    "AVGO"
]

print("\nAI Leader PCA Weights:")
print(weights.loc[ai_leaders].to_string())

# ==========================================
# 8. CREATE AI SIGNATURE
# ==========================================

leader_weights = weights.loc[ai_leaders]

# Calculate average PCA weights
ai_signature = leader_weights.mean(axis=0)

print("\nAI Signature:")
print(ai_signature)


# ==========================================
# 9. NORMALIZE AI SIGNATURE
# ==========================================

norm = np.linalg.norm(ai_signature)

if norm == 0:
    raise ValueError("AI signature has zero magnitude.")

normalized_signature = ai_signature / norm

print("\nNormalized AI Signature:")
print(normalized_signature)

print(
    "\nVector magnitude:",
    np.linalg.norm(normalized_signature)
)


# ==========================================
# 10. CALCULATE AI SCORES
# ==========================================

ai_scores = weights @ normalized_signature

ai_scores = ai_scores.rename("AI_Score")

print("\nAI Scores:")
print(ai_scores.head())


# ==========================================
# 11. REMOVE KNOWN AI LEADERS
# ==========================================

excluded = ai_leaders + ["GOOG"]

ai_scores = ai_scores.drop(
    labels=excluded,
    errors="ignore"
)


# ==========================================
# 12. RANK ALL REMAINING STOCKS
# ==========================================

ranked_stocks = ai_scores.sort_values(
    ascending=False
)

print("\nTop 30 AI Candidates:")
print(ranked_stocks.head(30).to_string())

print("\nTotal candidates:", len(ranked_stocks))


# ==========================================
# 13. SAVE RESULTS
# ==========================================

from src.config import RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

file_path = RESULTS_DIR / "ai_candidates_new.csv"

ranked_stocks.to_csv(file_path, index_label="Ticker")

print("\nResults saved successfully!")
print(file_path)

# ==========================================
# 14. FETCH COMPANY METADATA
# ==========================================

from src.data import fetch_sp500_metadata

companies = fetch_sp500_metadata()

print("\nCompany metadata:")
print(companies.head())


# ==========================================
# 15. CLEAN COMPANY METADATA
# ==========================================

metadata = companies[
    [
        "Symbol",
        "Security",
        "GICS Sector",
        "GICS Sub-Industry"
    ]
].copy()

# Match Yahoo Finance ticker format
metadata["Symbol"] = (
    metadata["Symbol"]
    .str.strip()
    .str.replace(".", "-", regex=False)
)

# Rename Symbol to Ticker
metadata = metadata.rename(
    columns={"Symbol": "Ticker"}
)


# ==========================================
# 16. CONVERT SCORES INTO DATAFRAME
# ==========================================

scores_df = ranked_stocks.rename_axis(
    "Ticker"
).reset_index()

print("\nScores DataFrame:")
print(scores_df.head())


# ==========================================
# 17. MERGE SCORES AND METADATA
# ==========================================

combined = scores_df.merge(
    metadata,
    on="Ticker",
    how="left",
    validate="one_to_one"
)

print("\nCombined Data:")
print(combined.head(10).to_string(index=False))

print("\nTotal stocks:", len(combined))

print(
    "Missing sector information:",
    combined["GICS Sector"].isna().sum()
)


# ==========================================
# 18. REMOVE TECHNOLOGY COMPANIES
# ==========================================

hidden_ai = combined[
    combined["GICS Sector"].notna()
    &
    (combined["GICS Sector"] != "Information Technology")
].copy()


# ==========================================
# 19. RANK HIDDEN AI COMPANIES
# ==========================================

hidden_ai = hidden_ai.sort_values(
    "AI_Score",
    ascending=False
).reset_index(drop=True)

hidden_ai.index = hidden_ai.index + 1

print("\nTOP 30 HIDDEN AI CANDIDATES:")
print(hidden_ai.head(30).to_string())

print("\nTotal hidden candidates:", len(hidden_ai))


# ==========================================
# 20. SECTOR DISTRIBUTION
# ==========================================

print("\nSector Distribution:")

print(
    hidden_ai["GICS Sector"].value_counts()
)


# ==========================================
# 21. SAVE HIDDEN AI STOCKS
# ==========================================

hidden_file = RESULTS_DIR / "hidden_ai_stocks_new.csv"

hidden_ai.to_csv(
    hidden_file,
    index=False
)

print("\nHidden AI candidates saved!")
print(hidden_file)

# ==========================================
# 22. OUT-OF-SAMPLE VALIDATION
# ==========================================

print("\n--- Out-of-Sample Validation ---")

# Calculate equal-weight AI leader returns
ai_test_returns = test[ai_leaders].mean(axis=1)

print("\nAI Basket Returns:")
print(ai_test_returns.head())


# ==========================================
# 23. CALCULATE TEST CORRELATIONS
# ==========================================

validation_results = []

for _, row in hidden_ai.iterrows():

    ticker = row["Ticker"]

    if ticker not in test.columns:
        continue

    correlation = test[ticker].corr(ai_test_returns)

    validation_results.append({
        "Ticker": ticker,
        "Security": row["Security"],
        "Sector": row["GICS Sector"],
        "AI_Score": row["AI_Score"],
        "Test_Correlation": correlation
    })


# ==========================================
# 24. CREATE VALIDATION DATAFRAME
# ==========================================

validation_df = pd.DataFrame(validation_results)

print("\nTop 30 Validation Results:")

print(
    validation_df.head(30).to_string(index=False)
)


# ==========================================
# 25. COMPARE MODEL PERFORMANCE
# ==========================================

top_30 = validation_df.head(30)

remaining = validation_df.iloc[30:]

top_average = top_30["Test_Correlation"].mean()

remaining_average = remaining["Test_Correlation"].mean()

print("\nAverage Top 30 Correlation:")
print(round(top_average, 4))

print("\nAverage Remaining Correlation:")
print(round(remaining_average, 4))


# ==========================================
# 26. RANK CORRELATION
# ==========================================

rank_correlation = (
    validation_df["AI_Score"].rank().corr(
        validation_df["Test_Correlation"].rank()
    )
)

print("\nSpearman Rank Correlation:")
print(round(rank_correlation, 4))


# ==========================================
# 27. SAVE VALIDATION RESULTS
# ==========================================

validation_file = (
    RESULTS_DIR / "validation_results_new.csv"
)

validation_df.to_csv(
    validation_file,
    index=False
)

print("\nValidation results saved successfully!")