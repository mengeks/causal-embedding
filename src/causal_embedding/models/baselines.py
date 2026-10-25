"""Classical direction estimators: SAVE, SIR and LASSO / logistic-LASSO.

They serve as baselines and as data-driven warm starts for the score-ratio
networks. Extracted from ``score_ratio_rescue.py`` (``sklearn_directions``)
and ``score_ratio_nonlinear_rank1_stable.py`` (``save_sdr``, ``sir``,
``lasso_directions``).
"""

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LassoCV, LogisticRegressionCV


def standardize(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def _slice_masks(response, n_slices):
    n = len(response)
    if len(np.unique(response)) == 2:
        return [response == lab for lab in np.unique(response)]
    order = np.argsort(response)
    return [np.isin(np.arange(n), sl) for sl in np.array_split(order, n_slices)]


def save_kernel(X, response, n_slices=3):
    """SAVE kernel sum_h (n_h/n)(I - Cov_h)^2 with Ledoit-Wolf slice covariances.

    A binary response uses one slice per class; a continuous response uses
    ``n_slices`` equal-frequency slices.
    """
    Xs = standardize(X); n, p = Xs.shape; Ip = np.eye(p)
    M = np.zeros((p, p))
    for mask in _slice_masks(response, n_slices):
        n_h = mask.sum()
        Sh = LedoitWolf().fit(Xs[mask]).covariance_ if n_h > 1 else Ip
        diff = Ip - Sh
        M += n_h / n * (diff @ diff)
    return M


def sir_kernel(X, response, n_slices=3):
    """SIR kernel sum_h (n_h/n) m_h m_h^T of slice means (zero for symmetric DGPs)."""
    Xs = standardize(X); n = len(response)
    return sum(mask.sum() / n * np.outer(Xs[mask].mean(0), Xs[mask].mean(0))
               for mask in _slice_masks(response, n_slices))


def top_directions(M, n_dirs):
    _, vecs = np.linalg.eigh(M)
    return vecs[:, ::-1][:, :n_dirs]


def save_directions(X, response, n_slices=3, n_dirs=1):
    """SAVE: detects changes in Var(X | response), including symmetric effects."""
    return top_directions(save_kernel(X, response, n_slices), n_dirs)


def sir_directions(X, response, n_slices=3, n_dirs=1):
    """Sliced inverse regression: detects changes in E[X | response]."""
    return top_directions(sir_kernel(X, response, n_slices), n_dirs)


def hybrid_directions(X, response, n_slices=3, n_dirs=1, weight=0.5):
    """SIR-SAVE hybrid (Ye and Weiss 2003): w M_SIR + (1 - w) M_SAVE.

    Covers odd (mean) and even (variance) effects, e.g. sin and quadratic
    components of a multi-index model.
    """
    M = weight * sir_kernel(X, response, n_slices) + (1 - weight) * save_kernel(X, response, n_slices)
    return top_directions(M, n_dirs)


def sir_plus_save_directions(X, response, n_slices=3, n_dirs=1):
    """First direction from SIR, the remaining n_dirs - 1 from SAVE on its complement.

    Keeps SIR's odd (mean-shift) direction and adds SAVE's even (variance)
    directions, instead of letting one kernel dominate a weighted sum.
    """
    u = top_directions(sir_kernel(X, response, n_slices), 1)
    if n_dirs == 1:
        return u
    P = np.eye(len(u)) - u @ u.T
    rest = top_directions(P @ save_kernel(X, response, n_slices) @ P, n_dirs - 1)
    return np.linalg.qr(np.hstack([u, rest]))[0]


def _unit(v, fallback_seed):
    nrm = np.linalg.norm(v)
    if nrm < 1e-10 and fallback_seed is not None:
        v = np.random.default_rng(fallback_seed).standard_normal(len(v))
        nrm = np.linalg.norm(v)
    return v / (nrm + 1e-10)


def lasso_directions(X, A, Y, lasso_max_iter=5000, logistic_max_iter=1000,
                     random_state=0, zero_fallback=False):
    """alpha_hat: LassoCV of Y on X among controls; beta_hat: L1-logistic of A on X.

    ``zero_fallback`` replaces an all-zero coefficient vector by a fixed random
    direction (seeds 42/43), as the nonlinear script did.
    """
    Xs = standardize(X)
    ctrl = A == 0
    lasso = LassoCV(cv=5, max_iter=lasso_max_iter, random_state=random_state)
    a_hat = lasso.fit(Xs[ctrl], Y[ctrl]).coef_.copy()
    logit = LogisticRegressionCV(penalty='l1', solver='liblinear', cv=5,
                                 max_iter=logistic_max_iter,
                                 random_state=random_state)
    b_hat = logit.fit(Xs, A.astype(int)).coef_.ravel().copy()
    a_hat = _unit(a_hat, 42 if zero_fallback else None)
    b_hat = _unit(b_hat, 43 if zero_fallback else None)
    return a_hat, b_hat


def _unit_dirs(D):
    """Unit vector (one direction) or the orthonormal matrix itself (several)."""
    return _unit(D.ravel(), None) if D.shape[1] == 1 else D


def baseline_directions(X, A, Y, cfg, n_alpha=1, n_beta=1):
    """All baseline estimates as {method: (alpha_hat, beta_hat)}.

    Treatment directions use (X, A) on all units; outcome directions use the
    controls only. Each estimate has ``n_alpha`` / ``n_beta`` directions (a
    vector when 1, else a p x k matrix); LASSO always gives one direction. The
    SIR-SAVE hybrid is computed when ``cfg`` has 'hybrid_weight'; SIR+SAVE
    (``sir_plus_save``) when more than one direction is requested.
    """
    ctrl = A == 0
    methods = [('save', save_directions, {}), ('sir', sir_directions, {})]
    if 'hybrid_weight' in cfg:
        methods.append(('sir_save', hybrid_directions, {'weight': cfg['hybrid_weight']}))
    if max(n_alpha, n_beta) > 1:
        methods.append(('sir_plus_save', sir_plus_save_directions, {}))
    out = {}
    for name, fn, kw in methods:
        a = fn(X[ctrl], Y[ctrl], n_slices=cfg['n_slices_y'], n_dirs=n_alpha, **kw)
        b = fn(X, A, n_slices=cfg['n_slices_a'], n_dirs=n_beta, **kw)
        out[name] = (_unit_dirs(a), _unit_dirs(b))
    out['lasso'] = lasso_directions(X, A, Y, **cfg['lasso'])
    return out
