"""Semi-synthetic DGP on the Wisconsin Diagnostic Breast Cancer (WDBC) covariates.

Covariates are the 569 x 30 real-valued cytology features of WDBC (Street,
Wolberg and Mangasarian 1993; UCI ML repository id 17), loaded from the copy
bundled with scikit-learn (``sklearn.datasets.load_breast_cancer``), so no
download is needed. The covariates are fixed across seeds; each seed draws a
new treatment and new outcomes:

  V            preprocessed features (see ``wdbc_covariates``)
  A | V        ~ Bernoulli(sigmoid(b0 + s_T beta'V))           (weak overlap for large s_T)
  Y(0)         = m(alpha'V) + eps,   eps ~ N(0, noise^2)
  Y(1)         = Y(0) + tau(V),      tau(V) = tau0 + tau1 delta'V
  Y            = A Y(1) + (1 - A) Y(0)

alpha, beta and delta are defined through named clinical features (weights on
the Gaussianised, standardised features before whitening) and mapped to the
coordinates of V; beta = ab_dp alpha + sqrt(1 - ab_dp^2) gamma with gamma the
treatment features orthogonalised against alpha. The target is the sample
ATT, mean of tau(V_i) over the treated. Only the treatment and outcomes are
simulated; the experiment says nothing about real treatment effects.
"""

from functools import lru_cache

import numpy as np
from scipy.special import expit
from scipy.stats import norm, rankdata


@lru_cache(maxsize=None)
def _raw_wdbc():
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer()
    return d.data.astype(np.float64), tuple(d.feature_names)


def _gaussianize(X):
    """Rank-based normal scores per column (ties get their average rank)."""
    n = len(X)
    return np.column_stack([norm.ppf((rankdata(x) - 0.5) / n) for x in X.T])


@lru_cache(maxsize=None)
def wdbc_covariates(preprocess='quantile_whiten'):
    """Fixed covariates V (n x p), feature names, and the map M with X_tilde = V M^T.

    X_tilde are the per-feature standardised (optionally Gaussianised)
    features; an index g'X_tilde equals (M^T g)'V.

      quantile_whiten  normal scores per feature, then ZCA whitening (paper)
      zscore_whiten    z-scores, then ZCA whitening
      zscore           z-scores only (correlated covariates)
    """
    X, names = _raw_wdbc()
    if preprocess.startswith('quantile'):
        X = _gaussianize(X)
    Xt = (X - X.mean(0)) / X.std(0)
    if preprocess.endswith('whiten'):
        S = np.cov(Xt, rowvar=False, bias=True)
        evals, U = np.linalg.eigh(S)
        V = Xt @ (U / np.sqrt(evals)) @ U.T          # ZCA: V = X_tilde S^{-1/2}
        M = U @ np.diag(np.sqrt(evals)) @ U.T        # S^{1/2}
    elif preprocess == 'zscore':
        V, M = Xt, np.eye(Xt.shape[1])
    else:
        raise ValueError(f"unknown WDBC preprocessing {preprocess!r}")
    return V, names, M


def _index(weights, names, M):
    """Direction in V coordinates for an index sum_f w_f X_tilde_f."""
    g = np.zeros(len(names))
    for f, w in weights.items():
        g[names.index(f)] = w
    return M.T @ g


def _unit(v):
    return v / np.linalg.norm(v)


def make_wdbc_directions(dgp):
    """(alpha, beta, delta) in V coordinates; alpha, beta unit, alpha'beta = ab_dp."""
    V, names, M = wdbc_covariates(dgp['preprocess'])
    alpha = _unit(_index(dgp['alpha_features'], names, M))
    gamma = _index(dgp['beta_features'], names, M)
    gamma = _unit(gamma - (gamma @ alpha) * alpha)
    beta = dgp['ab_dp'] * alpha + np.sqrt(1 - dgp['ab_dp']**2) * gamma
    delta = _index(dgp['tau_features'], names, M)
    delta /= np.std(V @ delta)                        # tau1 is the sd of the effect modifier
    return alpha, _unit(beta), delta


OUTCOME_SURFACES = {
    # m(z), m'(z)
    'quadratic': (lambda z: z**2, lambda z: 2 * z),
    'sigmoid': (lambda z: 3 * expit(2 * z), lambda z: 6 * expit(2 * z) * (1 - expit(2 * z))),
}


def _intercept_for_share(z, s_T, share):
    """b0 with mean(sigmoid(b0 + s_T z)) = share (bisection)."""
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expit(mid + s_T * z).mean() < share else (lo, mid)
    return 0.5 * (lo + hi)


def gen_wdbc(dgp, seed):
    V, _, _ = wdbc_covariates(dgp['preprocess'])
    alpha, beta, delta = make_wdbc_directions(dgp)
    m, _ = OUTCOME_SURFACES[dgp['outcome']]
    rng = np.random.default_rng(seed)
    z_b = V @ beta
    b0 = _intercept_for_share(z_b, dgp['s_T'], dgp['treated_share'])
    e = expit(b0 + dgp['s_T'] * z_b)
    A = rng.binomial(1, e).astype(np.float32)
    Y0 = m(V @ alpha) + dgp['noise'] * rng.standard_normal(len(V))
    tau = dgp['tau0'] + dgp['tau1'] * (V @ delta)
    Y1 = Y0 + tau
    Y = np.where(A == 1, Y1, Y0)
    return dict(V=V.astype(np.float32), A=A, Y=Y.astype(np.float32), e=e, Y0=Y0, Y1=Y1,
                tau=tau, att=float(tau[A == 1].mean()), b0=b0,
                alpha=alpha.astype(np.float32), beta=beta.astype(np.float32))


def true_w_A_wdbc(V, A, beta, b0, s_T):
    """w_A(v,a) = (a - e(v)) s_T beta   (reference rho = p_V)."""
    e = expit(b0 + s_T * (V @ beta))
    return (s_T * (A - e))[:, None] * beta[None, :]


def true_w_YA_wdbc(V, Y, alpha, outcome, noise):
    """w_{Y|A=0}(v,y) = (y - m(alpha'v)) m'(alpha'v) alpha / noise^2."""
    m, dm = OUTCOME_SURFACES[outcome]
    z = V @ alpha
    return ((Y - m(z)) * dm(z) / noise**2)[:, None] * alpha[None, :]


def simulate_wdbc(dgp, seed):
    """One semi-synthetic dataset in the format of ``dgp.simulate``."""
    d = gen_wdbc(dgp, seed)
    alpha, beta, b0 = d['alpha'], d['beta'], d['b0']
    d['X'] = d.pop('V')
    d['oracle_w_A'] = lambda V, A_: true_w_A_wdbc(V, A_, beta, b0, dgp['s_T'])
    d['oracle_w_YA'] = lambda V, A_, Y_: true_w_YA_wdbc(V, Y_, alpha, dgp['outcome'],
                                                        dgp['noise'])
    return d
