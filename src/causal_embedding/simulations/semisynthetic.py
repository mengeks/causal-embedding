"""Semi-synthetic DGP on the Wisconsin Diagnostic Breast Cancer (WDBC) covariates.

Covariates are the 569 x 30 real-valued cytology features of WDBC (Street,
Wolberg and Mangasarian 1993; UCI ML repository id 17, CC BY 4.0), read from
``data/raw/wdbc/wdbc.data`` (checksum-verified; ``source: sklearn`` reads the
identical copy bundled with scikit-learn). The covariates are fixed across
seeds; each seed draws a new treatment and new outcomes:

  X       rank-based normal scores of each feature, standardised ('quantile';
          'zscore' uses plain z-scores)
  t, s    alpha'X and beta'X standardised over the 569 rows
  A | X   ~ Bernoulli(expit(b0 + s_T (s^2 - 1)))    b0: mean propensity = treated_share
  Y(0)    = t^2 - 1 + eps,   eps ~ N(0, noise^2)
  Y(1)    = Y(0) + tau(X),   tau = tau0 + tau1 sin(s)
  Y       = A Y(1) + (1 - A) Y(0)

alpha is a unit vector over named features (weights in the config) and
beta = ab_dp alpha + sqrt(1 - ab_dp^2) u, with u built from other named
features and orthogonalised against alpha. The model is rank one in alpha
(control outcome) and beta (treatment) in X and in every linear transform of
X, such as the whitened coordinates used by the networks. The target is the
sample ATT, the mean of tau over the treated. Only the treatment and the
outcomes are simulated; the experiment says nothing about real treatment
effects.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm, rankdata

UCI_FILE = Path(__file__).resolve().parents[3] / 'data' / 'raw' / 'wdbc' / 'wdbc.data'
UCI_SHA256 = 'd606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a'

_MEASURES = ('radius', 'texture', 'perimeter', 'area', 'smoothness', 'compactness',
             'concavity', 'concave points', 'symmetry', 'fractal dimension')
# column order of wdbc.data after (id, diagnosis); same names as load_breast_cancer
FEATURES = (tuple(f'mean {m}' for m in _MEASURES) + tuple(f'{m} error' for m in _MEASURES)
            + tuple(f'worst {m}' for m in _MEASURES))


@lru_cache(maxsize=None)
def load_wdbc(source='uci'):
    """Raw features (569 x 30), feature names, diagnosis (1 = malignant)."""
    if source == 'sklearn':
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer()
        return d.data.astype(np.float64), tuple(d.feature_names), 1 - d.target
    if source != 'uci':
        raise ValueError(f"unknown WDBC source {source!r}")
    if not UCI_FILE.exists():
        raise FileNotFoundError(f"{UCI_FILE} not found; set dgp.source: sklearn to use the "
                                "identical copy bundled with scikit-learn")
    blob = UCI_FILE.read_bytes()
    if hashlib.sha256(blob).hexdigest() != UCI_SHA256:
        raise ValueError(f"{UCI_FILE} does not match its SHA-256 (data/raw/wdbc/SHA256SUMS)")
    rows = [line.split(',') for line in blob.decode().splitlines() if line.strip()]
    X = np.array([[float(v) for v in r[2:]] for r in rows])
    diagnosis = np.array([r[1] == 'M' for r in rows], dtype=int)
    return X, FEATURES, diagnosis


def _gaussianize(X):
    """Rank-based normal scores per column (ties get their average rank)."""
    n = len(X)
    return np.column_stack([norm.ppf((rankdata(x) - 0.5) / n) for x in X.T])


def _std(z):
    return (z - z.mean(0)) / z.std(0)


@lru_cache(maxsize=None)
def wdbc_covariates(covariates='quantile', source='uci'):
    """Fixed covariates X (569 x 30, standardised columns) and the feature names."""
    X, names, _ = load_wdbc(source)
    if covariates == 'quantile':
        X = _gaussianize(X)
    elif covariates != 'zscore':
        raise ValueError(f"unknown WDBC covariates {covariates!r}")
    return _std(X), names


def _unit(v):
    return v / np.linalg.norm(v)


def _named(weights, names):
    g = np.zeros(len(names))
    for f, w in weights.items():
        g[names.index(f)] = w
    return g


def make_wdbc_directions(dgp):
    """Unit (alpha, beta) in X coordinates with alpha'beta = ab_dp."""
    _, names = wdbc_covariates(dgp['covariates'], dgp['source'])
    alpha = _unit(_named(dgp['alpha_features'], names))
    u = _named(dgp['u_features'], names)
    u = _unit(u - (u @ alpha) * alpha)
    beta = dgp['ab_dp'] * alpha + np.sqrt(1 - dgp['ab_dp']**2) * u
    return alpha, _unit(beta)


def _intercept_for_share(eta, share):
    """b0 with mean(expit(b0 + eta)) = share (bisection)."""
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expit(mid + eta).mean() < share else (lo, mid)
    return 0.5 * (lo + hi)


def index_constants(dgp):
    """Constants shared by all seeds: alpha, beta, the standardised indices t and s,
    the intercept b0 and the standard deviations of alpha'X and beta'X."""
    X, _ = wdbc_covariates(dgp['covariates'], dgp['source'])
    alpha, beta = make_wdbc_directions(dgp)
    za, zb = X @ alpha, X @ beta
    t, s = _std(za), _std(zb)
    b0 = _intercept_for_share(dgp['s_T'] * (s**2 - 1), dgp['treated_share'])
    return dict(alpha=alpha, beta=beta, t=t, s=s, b0=b0, sd_t=za.std(), sd_s=zb.std())


def gen_wdbc(dgp, seed):
    X, _ = wdbc_covariates(dgp['covariates'], dgp['source'])
    c = index_constants(dgp)
    rng = np.random.default_rng(seed)
    e = expit(c['b0'] + dgp['s_T'] * (c['s']**2 - 1))
    A = rng.binomial(1, e).astype(np.float32)
    Y0 = c['t']**2 - 1 + dgp['noise'] * rng.standard_normal(len(X))
    tau = dgp['tau0'] + dgp['tau1'] * np.sin(c['s'])
    Y1 = Y0 + tau
    Y = np.where(A == 1, Y1, Y0)
    return dict(X=X.astype(np.float32), A=A, Y=Y.astype(np.float32), e=e, Y0=Y0, Y1=Y1,
                tau=tau, att=float(tau[A == 1].mean()), b0=c['b0'],
                alpha=c['alpha'].astype(np.float32), beta=c['beta'].astype(np.float32))


# Oracle scores (evaluation only). X has centred columns, so on any subset of
# rows t = alpha'x / sd_t and s = beta'x / sd_s.

def true_w_A_wdbc(X, A, c, s_T):
    """w_A(x,a) = (a - e(x)) grad_x logit e(x) = (a - e) 2 s_T s beta / sd_s   (rho = p_X)."""
    s = X @ c['beta'] / c['sd_s']
    e = expit(c['b0'] + s_T * (s**2 - 1))
    return ((A - e) * 2 * s_T * s / c['sd_s'])[:, None] * c['beta'][None, :]


def true_w_YA_wdbc(X, Y, c, noise):
    """w_{Y|A=0}(x,y) = (y - m0) m0'(t) alpha / (sd_t noise^2),  m0 = t^2 - 1."""
    t = X @ c['alpha'] / c['sd_t']
    coeff = (Y - (t**2 - 1)) * 2 * t / (c['sd_t'] * noise**2)
    return coeff[:, None] * c['alpha'][None, :]


def simulate_wdbc(dgp, seed):
    """One semi-synthetic dataset in the format of ``dgp.simulate``."""
    d = gen_wdbc(dgp, seed)
    c = index_constants(dgp)
    d['oracle_w_A'] = lambda X_, A_: true_w_A_wdbc(X_, A_, c, dgp['s_T'])
    d['oracle_w_YA'] = lambda X_, A_, Y_: true_w_YA_wdbc(X_, Y_, c, dgp['noise'])
    return d
