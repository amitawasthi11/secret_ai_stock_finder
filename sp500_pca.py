
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load unstandardized returns
returns = pd.read_csv(
    "sp500_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# Split by time: 80% training, 20% testing
split = int(len(returns) * 0.8)
train = returns.iloc[:split]
test = returns.iloc[split:]

# Learn scaling parameters from training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(train)
X_test = scaler.transform(test)

# Train PCA
pca = PCA(n_components=10, svd_solver="full")
train_scores = pca.fit_transform(X_train)
test_scores = pca.transform(X_test)

# Variance explained by each component
variance = pca.explained_variance_ratio_ * 100

print("Explained variance (%):")
for i, value in enumerate(variance, start=1):
    print(f"PC{i}: {value:.2f}%")

print(
    "\nTotal variance explained by top 10:",
    round(variance.sum(), 2),
    "%"
)

# Stock weights for each component
weights = pd.DataFrame(
    pca.components_.T,
    index=returns.columns,
    columns=[f"PC{i}" for i in range(1, 11)]
)

weights.to_csv("pca_weights.csv")

print("\nTop 10 stocks by absolute PC1 weight:")
print(weights["PC1"].abs().nlargest(10))

# Test reconstruction error
reconstructed = pca.inverse_transform(test_scores)
mse = np.mean((X_test - reconstructed) ** 2)

print("\nTest reconstruction MSE:", round(mse, 4))
