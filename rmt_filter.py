
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load historical returns
returns = pd.read_csv(
    "sp500_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# 2. Use the same chronological training split
split = int(len(returns) * 0.8)
train = returns.iloc[:split]

# 3. Standardize using training observations
scaler = StandardScaler()
X_train = scaler.fit_transform(train)

# 4. Fit PCA on all available components
pca = PCA(svd_solver="full")
pca.fit(X_train)

# 5. Get eigenvalues
# sklearn uses sample covariance with T-1 denominator
eigenvalues = pca.explained_variance_

# 6. Calculate the MP boundary
T, N = X_train.shape
q = N / T

# Match sklearn's sample-covariance scaling
lambda_max = (1 + np.sqrt(q)) ** 2 * T / (T - 1)

# 7. Identify eigenvalues above the boundary
signal_mask = eigenvalues > lambda_max
signal_count = signal_mask.sum()

print("Stocks:", N)
print("Training observations:", T)
print("MP upper boundary:", round(lambda_max, 4))
print("Candidate signal components:", signal_count)

# 8. Show the largest eigenvalues
results = pd.DataFrame({
    "Component": [
        f"PC{i+1}" for i in range(len(eigenvalues))
    ],
    "Eigenvalue": eigenvalues,
    "Above_MP": signal_mask
})

print("\nTop 20 components:")
print(results.head(20).to_string(index=False))

results.to_csv("rmt_components.csv", index=False)
