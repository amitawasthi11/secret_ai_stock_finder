
import pandas as pd
import requests
from io import StringIO

# 1. Load your existing AI candidate scores
scores = pd.read_csv(
    "ai_candidates.csv",
    index_col=0
).iloc[:, 0]

scores.name = "AI_Score"

# 2. Download S&P 500 company information
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

headers = {
    "User-Agent": "MyStockResearchProject/1.0 (educational research)"
}

response = requests.get(
    url,
    headers=headers,
    timeout=30
)
response.raise_for_status()

companies = pd.read_html(
    StringIO(response.text)
)[0]

# 3. Standardize ticker symbols
companies["Symbol"] = companies["Symbol"].str.replace(
    ".", "-", regex=False
)

# 4. Keep company names and sectors
companies = companies[
    ["Symbol", "Security", "GICS Sector"]
]

companies = companies.set_index("Symbol")

# 5. Combine PCA scores with sector information
results = scores.to_frame().join(
    companies,
    how="inner"
)

# 6. Exclude known AI leaders
known_leaders = [
    "NVDA", "AMD", "AVGO",
    "MSFT", "GOOGL", "GOOG"
]

results = results.drop(
    index=known_leaders,
    errors="ignore"
)

# 7. Exclude Information Technology
hidden_ai = results[
    results["GICS Sector"] != "Information Technology"
]

# 8. Sort by score
hidden_ai = hidden_ai.sort_values(
    "AI_Score",
    ascending=False
)

# 9. Display and save
print("\nTop 20 Non-Tech AI Candidates:")
print(hidden_ai.head(20).to_string())

hidden_ai.to_csv("hidden_ai_stocks.csv")
