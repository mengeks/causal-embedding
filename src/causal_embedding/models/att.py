"""ATT estimators that adjust for a representation Z = phi(X), with overlap diagnostics.

For a representation Z (a learned index alpha_hat'X, or all of X):

  OR     mean_{A=1} [Y - m0_hat(Z)]                       outcome regression on controls
  IPW    mean_{A=1} Y - sum_{A=0} w Y / sum_{A=0} w       odds weights w = e_hat/(1 - e_hat)
  AIPW   mean_{A=1} [Y - m0_hat] - sum_{A=0} w [Y - m0_hat] / sum_{A=0} w

Each representation gets its own propensity e_Z(z) = P(A = 1 | Z = z); the
full-covariate propensity is never reused after dimension reduction. Both
nuisances are cross-fitted (K folds); m0_hat is fitted on the controls of the
training folds, and e_hat is clipped to [clip, 1 - clip].

Overlap (Clivio et al. 2026): with r_Z = (n0/n1) e_Z/(1 - e_Z), the density
ratio of treated to controls, the overlap divergence is O(Z) = E_{A=0}[r_Z^2]
(>= 1, lower is better), and the control-weight effective sample size
ESS_0 = (sum w)^2 / sum w^2 satisfies ESS_0 / n0 ~ 1 / O(Z).

Learners (``cfg``): a one-dimensional index uses cubic regression splines
(outcome: ridge with CV penalty; propensity: L2 logistic). All of X uses a
linear model (``linear``: RidgeCV / LogisticRegressionCV) or gradient boosting
for both nuisances (``gbm``).
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

RIDGE_ALPHAS = np.logspace(-3, 3, 13)
GBM = dict(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=20,
           l2_regularization=1.0)       # fixed in advance for n ~ 570, not tuned


def _learners(kind, cfg, seed):
    """(outcome model, propensity model) factories for a representation kind."""
    if kind == 'index':
        spl = dict(n_knots=cfg['spline_knots'], degree=3, extrapolation='linear')
        out = lambda: make_pipeline(StandardScaler(), SplineTransformer(**spl),
                                    RidgeCV(alphas=RIDGE_ALPHAS))
        prop = lambda: make_pipeline(StandardScaler(), SplineTransformer(**spl),
                                     LogisticRegression(C=cfg['spline_logit_C'], max_iter=2000))
        return out, prop
    if kind == 'linear':
        return (lambda: RidgeCV(alphas=RIDGE_ALPHAS),
                lambda: LogisticRegressionCV(Cs=10, cv=3, max_iter=2000))
    if kind == 'gbm':
        return (lambda: HistGradientBoostingRegressor(random_state=seed, **GBM),
                lambda: HistGradientBoostingClassifier(random_state=seed, **GBM))
    raise ValueError(f"unknown representation kind {kind!r}")


def cross_fit(Z, A, Y, kind, cfg, seed):
    """Out-of-fold m0_hat(Z_i) and e_hat(Z_i) for every unit."""
    Z = np.asarray(Z, dtype=np.float64).reshape(len(A), -1)
    make_out, make_prop = _learners(kind, cfg, seed)
    m0, e = np.empty(len(A)), np.empty(len(A))
    folds = StratifiedKFold(cfg['folds'], shuffle=True, random_state=seed)
    for tr, te in folds.split(Z, A):
        ctrl = tr[A[tr] == 0]
        m0[te] = make_out().fit(Z[ctrl], Y[ctrl]).predict(Z[te])
        e[te] = make_prop().fit(Z[tr], A[tr]).predict_proba(Z[te])[:, 1]
    return m0, np.clip(e, cfg['clip'], 1 - cfg['clip'])


def overlap(A, e):
    """ESS of the control odds weights as a fraction of n0, and O = E_{A=0}[r^2]."""
    c = A == 0
    w = e[c] / (1 - e[c])
    r = w * c.sum() / (A == 1).sum()
    return float(w.sum()**2 / (w @ w) / c.sum()), float(np.mean(r**2))


def att_from_nuisances(A, Y, m0, e):
    """OR, IPW and AIPW ATT estimates and overlap diagnostics."""
    t, c = A == 1, A == 0
    w = e[c] / (1 - e[c])
    r = Y - m0
    ess, odiv = overlap(A, e)
    return dict(OR=float(r[t].mean()),
                IPW=float(Y[t].mean() - w @ Y[c] / w.sum()),
                AIPW=float(r[t].mean() - w @ r[c] / w.sum()),
                ess=ess, odiv=odiv, max_w=float(w.max() / w.sum()))


def att_metrics(X, A, Y, att_true, e_true, alphas, cfg, seed):
    """Flat dict of ATT estimates, errors and overlap for every representation.

    ``alphas`` maps a name (oracle, sr, save, lasso, balancing, ...) to a
    direction; the index alpha'X is adjusted for. 'full_linear' and 'full_gbm'
    adjust for all of X, 'unadj' is the difference in means. ``ess_true`` and
    ``odiv_true`` use the true propensity e(X) (overlap of the full covariates).
    """
    A = np.asarray(A).astype(int)
    Y = np.asarray(Y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    ess_t, odiv_t = overlap(A, np.clip(e_true, cfg['clip'], 1 - cfg['clip']))
    row = dict(att_true=att_true, ess_true=ess_t, odiv_true=odiv_t,
               att_unadj=float(Y[A == 1].mean() - Y[A == 0].mean()))
    row['att_unadj_err'] = row['att_unadj'] - att_true
    reps = {name: ('index', X @ np.ravel(a)) for name, a in alphas.items()}
    reps.update({f'full_{k}': (k, X) for k in cfg['full_learners']})
    for name, (kind, Z) in reps.items():
        m0, e = cross_fit(Z, A, Y, kind, cfg, seed)
        est = att_from_nuisances(A, Y, m0, e)
        for k in ('OR', 'IPW', 'AIPW'):
            row[f'att_{name}_{k}'] = est[k]
            row[f'att_{name}_{k}_err'] = est[k] - att_true
        row[f'ess_{name}'] = est['ess']
        row[f'odiv_{name}'] = est['odiv']
        row[f'maxw_{name}'] = est['max_w']
    return row
