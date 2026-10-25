"""Direction-recovery and score-error metrics."""

import numpy as np


def cosine_sq(u, v):
    """Sign-invariant squared cosine between two vectors."""
    u = np.ravel(u).astype(np.float64)
    v = np.ravel(v).astype(np.float64)
    return float((u @ v)**2 / ((u @ u) * (v @ v) + 1e-30))


def subspace_cos2(est, truth):
    """Fraction of the true subspace captured by the estimated one.

    tr(P_est P_true) / k_true: the mean squared cosine of the k_true principal
    angles, with missing estimated dimensions counted as 0. For two vectors it
    equals ``cosine_sq``.
    """
    est, truth = np.asarray(est), np.asarray(truth)
    if est.ndim == 1 and truth.ndim == 1:
        return cosine_sq(est, truth)
    Qe = np.linalg.qr(est.reshape(len(est), -1).astype(np.float64))[0]
    Qt = np.linalg.qr(truth.reshape(len(truth), -1).astype(np.float64))[0]
    return float(np.sum((Qt.T @ Qe)**2) / Qt.shape[1])


def capture(est, u):
    """Squared norm of the projection of unit-normalised u onto span(est)."""
    Qe = np.linalg.qr(np.asarray(est, dtype=np.float64).reshape(len(u), -1))[0]
    u = np.asarray(u, dtype=np.float64)
    return float(np.sum((Qe.T @ u)**2) / (u @ u))


def index_corr2(X, est, truth):
    """Sample agreement of the indices X est and X truth.

    Corr^2(est'X, truth'X) for two directions; for subspaces, the mean squared
    canonical correlation between X est and X truth. Unlike ``cosine_sq`` it
    does not depend on the coordinates of X, so it is the recovery metric for
    correlated covariates (two directions differing only along a near-null
    direction of Cov(X) give nearly the same index).
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0)
    p = X.shape[1]
    Qe = np.linalg.qr(Xc @ np.asarray(est, dtype=np.float64).reshape(p, -1))[0]
    Qt = np.linalg.qr(Xc @ np.asarray(truth, dtype=np.float64).reshape(p, -1))[0]
    return float(np.sum((Qt.T @ Qe)**2) / Qt.shape[1])


def score_mse(w_hat, w_true):
    """Relative score error  sum||w_hat - w||^2 / sum||w||^2."""
    return float(np.sum((w_hat - w_true)**2) / (np.sum(w_true**2) + 1e-10))


def top_eigvecs(H, r):
    """Leading r eigenvectors (descending) and all eigenvalues of symmetric H."""
    eigs, vecs = np.linalg.eigh(H)
    idx = np.argsort(eigs)[::-1]
    return vecs[:, idx[:r]], eigs[idx]


def second_moment(W):
    """Symmetrised (1/n) W^T W for an (n, p) matrix of score vectors."""
    H = W.T @ W / len(W)
    return 0.5 * (H + H.T)
