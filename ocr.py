"""
Operator-Consensus Reconstruction (OCR)

Reference implementation for:
  "Operator-Consensus Reconstruction for Unsupervised Piecewise-Linear Data"

Usage:
  python ocr.py
"""

import os
import numpy as np
from scipy.spatial import KDTree
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_intersecting_subspaces(n_per_subspace=200, noise_std=0.05, seed=42):
    """
    Generate synthetic data from two intersecting 1-D subspaces in R^3.

    Parameters
    ----------
    n_per_subspace : int
        Number of points per subspace.
    noise_std : float
        Standard deviation of additive Gaussian noise.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X : ndarray of shape (2 * n_per_subspace, 3)
        Generated data points.
    """
    rng = np.random.default_rng(seed)

    t1 = rng.uniform(-1, 1, size=(n_per_subspace, 1))
    subspace1 = np.hstack([t1, 0.5 * t1, np.zeros_like(t1)])

    t2 = rng.uniform(-1, 1, size=(n_per_subspace, 1))
    subspace2 = np.hstack([t2, -0.5 * t2, 0.3 * t2])

    X = np.vstack([subspace1, subspace2])
    X += rng.normal(scale=noise_std, size=X.shape)
    return X


# ---------------------------------------------------------------------------
# Local operator estimation
# ---------------------------------------------------------------------------

def estimate_local_operators(X, k=20, local_rank=1):
    """
    Estimate a local linear reconstruction operator for each point.

    For each point x_i, a neighborhood of size k is extracted, centered,
    and a rank-r projection operator P_i = V V^T is computed via SVD,
    where V contains the top `local_rank` right singular vectors.

    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data matrix.
    k : int
        Neighborhood size.
    local_rank : int
        Rank of each local projection operator.

    Returns
    -------
    operators : list of ndarray, each of shape (d, d)
        Local projection operators.
    tree : scipy.spatial.KDTree
        KD-tree built on X (reused for reconstruction).
    """
    n, d = X.shape
    tree = KDTree(X)
    operators = []

    for i in range(n):
        _, idx = tree.query(X[i], k=k)
        neighbors = X[idx]
        centered = neighbors - neighbors.mean(axis=0)
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        V = Vt[:local_rank].T                       # (d, local_rank)
        P = V @ V.T                                  # (d, d)
        operators.append(P)

    return operators, tree


# ---------------------------------------------------------------------------
# Operator-Consensus Reconstruction
# ---------------------------------------------------------------------------

def ocr_reconstruct(X, operators, tree, k=20):
    """
    Reconstruct each point using weighted consensus of neighboring operators.

    For point x_i, the reconstruction is:

        x_hat_i = (1 / Z_i) * sum_{j in N(i)} tr(P_i^T P_j) * P_j @ x_i

    where Z_i normalises the weights.

    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data matrix.
    operators : list of ndarray
        Local projection operators (one per point).
    tree : scipy.spatial.KDTree
        KD-tree for neighbor queries.
    k : int
        Number of neighbors used in consensus.

    Returns
    -------
    X_reconstructed : ndarray of shape (n, d)
        Reconstructed data.
    """
    n, d = X.shape
    X_reconstructed = np.zeros_like(X)

    for i in range(n):
        _, idx = tree.query(X[i], k=k)
        Pi = operators[i]

        weighted_sum = np.zeros(d)
        weight_total = 0.0

        for j in idx:
            Pj = operators[j]
            weight = np.trace(Pi.T @ Pj)
            weighted_sum += weight * (Pj @ X[i])
            weight_total += weight

        if weight_total > 0:
            X_reconstructed[i] = weighted_sum / weight_total
        else:
            X_reconstructed[i] = X[i]

    return X_reconstructed


# ---------------------------------------------------------------------------
# Global PCA baseline
# ---------------------------------------------------------------------------

def pca_reconstruct(X, n_components=1):
    """
    Reconstruct data using global PCA.

    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data matrix.
    n_components : int
        Number of principal components to retain.

    Returns
    -------
    X_reconstructed : ndarray of shape (n, d)
        Reconstructed data.
    """
    mean = X.mean(axis=0)
    X_centered = X - mean
    _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
    V = Vt[:n_components].T
    X_reconstructed = X_centered @ V @ V.T + mean
    return X_reconstructed


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def mean_squared_error(X, X_hat):
    """Mean squared reconstruction error."""
    return np.mean(np.sum((X - X_hat) ** 2, axis=1))


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_comparison(X, X_pca, X_ocr, save_dir="figures"):
    """
    Save a three-panel comparison plot: original, PCA, OCR.

    Parameters
    ----------
    X : ndarray
        Original data.
    X_pca : ndarray
        PCA-reconstructed data.
    X_ocr : ndarray
        OCR-reconstructed data.
    save_dir : str
        Directory for saving the figure.
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"projection": "3d"})

    titles = ["Original Data", "PCA Reconstruction", "OCR Reconstruction"]
    datasets = [X, X_pca, X_ocr]

    for ax, title, data in zip(axes, titles, datasets):
        ax.scatter(data[:, 0], data[:, 1], data[:, 2], s=8, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    plt.tight_layout()
    path = os.path.join(save_dir, "reconstruction_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Figure saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Generating synthetic data (intersecting subspaces) ...")
    X = generate_intersecting_subspaces()

    print("Estimating local operators ...")
    operators, tree = estimate_local_operators(X, k=20, local_rank=1)

    print("Running OCR reconstruction ...")
    X_ocr = ocr_reconstruct(X, operators, tree, k=20)

    print("Running PCA reconstruction ...")
    X_pca = pca_reconstruct(X, n_components=1)

    mse_pca = mean_squared_error(X, X_pca)
    mse_ocr = mean_squared_error(X, X_ocr)

    print("")
    print("Results")
    print("-" * 40)
    print(f"PCA reconstruction MSE : {mse_pca:.6f}")
    print(f"OCR reconstruction MSE : {mse_ocr:.6f}")
    print(f"Relative improvement   : {(mse_pca - mse_ocr) / mse_pca * 100:.1f}%")
    print("-" * 40)

    plot_comparison(X, X_pca, X_ocr)
    print("Done.")


if __name__ == "__main__":
    main()
