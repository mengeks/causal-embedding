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


def whitening_matrix(X, shrinkage='ledoit_wolf', min_eig=None):
    """Regularised whitening: (W, W_inv, lam), whitened data V = (X - mean) W.

    Sigma_lam = (1 - lam) S + lam (tr S / p) I, with S the sample covariance of
    X and lam the Ledoit-Wolf intensity ('ledoit_wolf') or a fixed value in
    [0, 1]. Without ``min_eig``: ZCA, W = Sigma_lam^{-1/2} (p x p); V has
    covariance close to I (exactly I for lam = 0), shrinkage keeps
    near-singular directions from being amplified but compresses them.
    With ``min_eig``: principal components of Sigma_lam with eigenvalue below
    min_eig * tr(S)/p are dropped and the others whitened, W = U_k L_k^{-1/2}
    (p x k), so V has no amplified and no compressed directions.
    An index a'v equals (W a)'x, so a direction a of V maps back to W a, and a
    direction b of X maps to W_inv b (W_inv = L_k^{1/2} U_k', k x p); a score
    (gradient) g of x maps to W_inv g.
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / len(X)
    lam = (float(LedoitWolf().fit(X).shrinkage_) if shrinkage == 'ledoit_wolf'
           else float(shrinkage))
    p = S.shape[0]
    mu = np.trace(S) / p
    evals, U = np.linalg.eigh((1 - lam) * S + lam * mu * np.eye(p))
    if min_eig is None:
        return (U / np.sqrt(evals)) @ U.T, (U * np.sqrt(evals)) @ U.T, lam
    keep = evals >= min_eig * mu
    U, evals = U[:, keep], evals[keep]
    return U / np.sqrt(evals), (U * np.sqrt(evals)).T, lam


def _whitened(X, whiten):
    """Standardised whitened copy Z of X and the map B from directions of Z to X's."""
    X = np.asarray(X, dtype=np.float64)
    sd_x = X.std(0) + 1e-8
    W = whitening_matrix(standardize(X), whiten['shrinkage'], whiten.get('min_eig'))[0]
    Z = standardize(X) @ W
    sd_z = Z.std(0)
    return Z / sd_z, (W / sd_z) / sd_x[:, None]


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


def _sdr(fn, X, response, n_slices, n_dirs, whiten, kw):
    """SIR/SAVE-type directions; with ``whiten`` = {'shrinkage': ..., 'min_eig': ...} they
    are fitted on the regularised-whitened sample (whitening fitted on that sample) and
    mapped back."""
    if not whiten:
        return fn(X, response, n_slices=n_slices, n_dirs=n_dirs, **kw)
    Z, B = _whitened(X, whiten)
    return np.linalg.qr(B @ fn(Z, response, n_slices=n_slices, n_dirs=n_dirs, **kw))[0]


def baseline_directions(X, A, Y, cfg, n_alpha=1, n_beta=1):
    """All baseline estimates as {method: (alpha_hat, beta_hat)}.

    Treatment directions use (X, A) on all units; outcome directions use the
    controls only. Each estimate has ``n_alpha`` / ``n_beta`` directions (a
    vector when 1, else a p x k matrix); LASSO always gives one direction. The
    SIR-SAVE hybrid is computed when ``cfg`` has 'hybrid_weight'; SIR+SAVE
    (``sir_plus_save``) when more than one direction is requested. With
    cfg['whiten'] the SIR/SAVE family runs on whitened samples (correlated
    covariates, e.g. WDBC); LASSO always uses the standardised covariates.
    """
    ctrl = A == 0
    wh = cfg.get('whiten')
    methods = [('save', save_directions, {}), ('sir', sir_directions, {})]
    if 'hybrid_weight' in cfg:
        methods.append(('sir_save', hybrid_directions, {'weight': cfg['hybrid_weight']}))
    if max(n_alpha, n_beta) > 1:
        methods.append(('sir_plus_save', sir_plus_save_directions, {}))
    out = {}
    for name, fn, kw in methods:
        a = _sdr(fn, X[ctrl], Y[ctrl], cfg['n_slices_y'], n_alpha, wh, kw)
        b = _sdr(fn, X, A, cfg['n_slices_a'], n_beta, wh, kw)
        out[name] = (_unit_dirs(a), _unit_dirs(b))
    out['lasso'] = lasso_directions(X, A, Y, **cfg['lasso'])
    return out
