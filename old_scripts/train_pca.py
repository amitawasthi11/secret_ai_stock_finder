
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load historical stock returns
returns = pd.read_csv(
    "stock_returns.csv",
    index_col=0,
    parse_dates=True
)

returns = returns.sort_index()

# 2. Split data chronologically
split = int(len(returns) * 0.8)

train = returns.iloc[:split]
test = returns.iloc[split:]

print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# 3. Standardize using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(train)
X_test = scaler.transform(test)

# 4. Create and fit PCA
model = PCA(n_components=3)

train_scores = model.fit_transform(X_train)
test_scores = model.transform(X_test)

# 5. Inspect learned patterns
print("\nExplained variance:")
print(model.explained_variance_ratio_.round(4))

weights = pd.DataFrame(
    model.components_.T,
    index=returns.columns,
    columns=["PC1", "PC2", "PC3"]
)

print("\nComponent weights:")
print(weights.round(3))

# 6. Measure reconstruction error
reconstructed = model.inverse_transform(test_scores)

mse = np.mean((X_test - reconstructed) ** 2)

print("\nTest reconstruction MSE:", round(mse, 4))
