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
