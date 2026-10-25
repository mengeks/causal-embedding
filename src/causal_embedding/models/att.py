"""ATT estimators that adjust for a representation phi(V), with overlap diagnostics.

For a representation Z = phi(V) (a learned index alpha_hat'V, or all of V):

  OR     mean_{A=1} [Y - m0_hat(Z)]                       outcome regression on controls
  IPW    mean_{A=1} Y - sum_{A=0} w Y / sum_{A=0} w       odds weights w = e_hat/(1 - e_hat)
  AIPW   mean_{A=1} [Y - m0_hat] - sum_{A=0} w [Y - m0_hat] / sum_{A=0} w

Both nuisances are cross-fitted (K folds); m0_hat is fitted on the controls of
the training folds. Overlap is summarised by the effective sample size of the
control odds weights, ESS = (sum w)^2 / sum w^2, as a fraction of n_0.

Learners (``cfg``): a one-dimensional index uses cubic regression splines
(outcome: ridge with CV penalty; propensity: L2 logistic). All of V uses
an additive linear model (``linear``: RidgeCV / LogisticRegressionCV) or
gradient boosting for the outcome (``gbm``) with the same logistic propensity.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

RIDGE_ALPHAS = np.logspace(-3, 3, 13)


def _learners(kind, cfg, seed):
    """(outcome model, propensity model) factories for a representation kind."""
    if kind == 'index':
        spl = dict(n_knots=cfg['spline_knots'], degree=3, extrapolation='linear')
        out = lambda: make_pipeline(StandardScaler(), SplineTransformer(**spl),
                                    RidgeCV(alphas=RIDGE_ALPHAS))
        prop = lambda: make_pipeline(StandardScaler(), SplineTransformer(**spl),
                                     LogisticRegression(C=cfg['spline_logit_C'], max_iter=2000))
        return out, prop
    prop = lambda: LogisticRegressionCV(Cs=10, cv=3, max_iter=2000)
    if kind == 'linear':
        return (lambda: RidgeCV(alphas=RIDGE_ALPHAS)), prop
    if kind == 'gbm':
        return (lambda: HistGradientBoostingRegressor(random_state=seed)), prop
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


def att_from_nuisances(A, Y, m0, e):
    """OR, IPW and AIPW ATT estimates and the control-weight ESS fraction."""
    t, c = A == 1, A == 0
    w = e[c] / (1 - e[c])
    r = Y - m0
    return dict(OR=float(r[t].mean()),
                IPW=float(Y[t].mean() - w @ Y[c] / w.sum()),
                AIPW=float(r[t].mean() - w @ r[c] / w.sum()),
                ess=float(w.sum()**2 / (w @ w) / c.sum()),
                max_w=float(w.max() / w.sum()))


def ess_fraction(A, e):
    """ESS of the control odds weights e/(1 - e), as a fraction of n_0."""
    w = e[A == 0] / (1 - e[A == 0])
    return float(w.sum()**2 / (w @ w) / (A == 0).sum())


def att_metrics(V, A, Y, att_true, e_true, alphas, cfg, seed):
    """Flat dict of ATT estimates, errors and ESS for every representation.

    ``alphas`` maps a name (oracle, sr, save, lasso, ...) to an estimated
    prognostic direction; the index alpha'V is adjusted for. 'full_linear'
    and 'full_gbm' adjust for all of V, 'unadj' is the difference in means.
    """
    A = np.asarray(A).astype(int)
    Y = np.asarray(Y, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    row = dict(att_true=att_true, ess_true=ess_fraction(A, e_true),
               att_unadj=float(Y[A == 1].mean() - Y[A == 0].mean()))
    row['att_unadj_err'] = row['att_unadj'] - att_true
    reps = {name: ('index', V @ np.ravel(a)) for name, a in alphas.items()}
    reps.update({f'full_{k}': (k, V) for k in cfg['full_learners']})
    for name, (kind, Z) in reps.items():
        m0, e = cross_fit(Z, A, Y, kind, cfg, seed)
        est = att_from_nuisances(A, Y, m0, e)
        for k in ('OR', 'IPW', 'AIPW'):
            row[f'att_{name}_{k}'] = est[k]
            row[f'att_{name}_{k}_err'] = est[k] - att_true
        row[f'ess_{name}'] = est['ess']
        row[f'maxw_{name}'] = est['max_w']
    return row
