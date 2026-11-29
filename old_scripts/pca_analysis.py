
import pandas as pd
import numpy as np

# 1. Load daily stock returns
returns = pd.read_csv(
    "stock_returns.csv",
    index_col=0,
    parse_dates=True
)

# 2. Standardize every stock's returns
mean_returns = returns.mean()
std_returns = returns.std()

X = (returns - mean_returns) / std_returns

# 3. Create the correlation matrix
C = X.corr()

# 4. Find eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(C)

# 5. Sort components by largest eigenvalue
order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# 6. Calculate explained variance
explained_variance = (
    eigenvalues / eigenvalues.sum()
) * 100

# 7. Display the results
print("Eigenvalues:")
print(eigenvalues.round(3))

print("\nExplained Variance (%):")
print(explained_variance.round(2))

# 8. Show stock weights for each component
loadings = pd.DataFrame(
    eigenvectors,
    index=C.columns,
    columns=[
        f"PC{i+1}" for i in range(len(eigenvalues))
    ]
)

print("\nPrincipal Component Weights:")
print(loadings.round(3))
