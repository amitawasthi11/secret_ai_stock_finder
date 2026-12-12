import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def fit_pca(train, test, n_components=10):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train)
    x_test = scaler.transform(test)
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(x_train)
    weights = pd.DataFrame(pca.components_.T, index=train.columns,
                           columns=[f"PC{i+1}" for i in range(n_components)])
    scores = pca.transform(x_test)
    reconstruction_mse = np.mean((x_test - pca.inverse_transform(scores)) ** 2)
    return weights, pca.explained_variance_ratio_, reconstruction_mse

def rmt_summary(train):
    # Eigenvalues of the full training correlation matrix; no second PCA fit needed.
    # With sample-standardized returns, the matrix has unit diagonal.
    corr = train.corr().to_numpy()
    eig = np.linalg.eigvalsh(corr)[::-1]
    t, n = train.shape
    mp_upper = (1 + np.sqrt(n / t)) ** 2
    summary = pd.DataFrame({"Component": [f"PC{i+1}" for i in range(len(eig))],
                            "Eigenvalue": eig, "Above_MP": eig > mp_upper})
    return summary, mp_upper


def ridge_scores(history, names, horizon=21):
    """Pool historical monthly samples. All targets end on or before signal day."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    x = history[names]

    def features(frame):
        return np.column_stack([frame.tail(k).sum() for k in (21, 63, 126)]
                               + [frame.tail(63).std()])

    samples, targets = [], []
    for end in range(126, len(x) - horizon + 1, horizon):
        samples.append(features(x.iloc[:end]))
        future = x.iloc[end:end + horizon].sum()
        targets.append(future - future.mean())
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(np.vstack(samples), np.concatenate(targets))
    return pd.Series(model.predict(features(x)), index=names)

def analyze_market(returns):
    """Automatically apply RMT and PCA to a market."""

    from .data import split_returns

    # Split historical data
    train, test = split_returns(returns)

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)

    # Random Matrix Theory
    rmt_results, mp_upper = rmt_summary(train)

    print("\nMP Upper Boundary:", round(mp_upper, 4))

    print("\nTop 15 Eigenvalues:")
    print(rmt_results.head(15).to_string(index=False))

    # Automatically select components
    n_components = int(
        rmt_results["Above_MP"].sum()
    )

    if n_components == 0:
        raise ValueError("No components above MP boundary.")

    print("\nSelected Components:", n_components)

    # Train PCA
    weights, variance, mse = fit_pca(
        train,
        test,
        n_components=n_components
    )

    # Display explained variance
    print("\nExplained Variance:")

    for i, value in enumerate(variance):
        print(f"PC{i+1}: {value * 100:.2f}%")

    print(
        f"\nTotal Explained Variance: "
        f"{variance.sum() * 100:.2f}%"
    )

    print("\nPCA Weights Shape:", weights.shape)

    print("Reconstruction MSE:", round(mse, 4))

    return weights, variance, rmt_results