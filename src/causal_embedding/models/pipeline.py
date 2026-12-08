"""Score-ratio prognostic direction pipeline (one dataset, one config).

1. Warm start (alpha_0, beta_0): SAVE / SIR / SIR-SAVE hybrid / LASSO / random / oracle.
2. Treatment score w_A: BCE propensity network (paper) or ISM network.
   beta_hat = leading k_beta eigenvectors of H_A = E[w_A w_A^T].
3. Joint score w_AY: ISM bottleneck network, W_v initialised to orth[beta_0, alpha_0].
4. alpha_hat = leading k_alpha eigenvectors of H_0 built from controls.

Target dimensions come from cfg['dims'] ({'alpha': k, 'beta': k}, default 1);
directions are vectors for k = 1 and p x k orthonormal matrices otherwise.
Optional cfg['whiten'] runs the networks on regularised-whitened covariates
(correlated real covariates); directions are reported in standardised-
covariate coordinates either way.

Every run also records the H_0 alternatives of research note A09 and the
trace-estimator spread of note A10, which need no extra training.
Oracle quantities are used only for evaluation.
"""

import os
import time
from pathlib import Path

import numpy as np

from causal_embedding.models.baselines import (baseline_directions, standardize,
                                               whitening_matrix)
from causal_embedding.models.ism import (gmm_reference_score, score_vectors, train_ism,
                                         trace_estimator_spread)
from causal_embedding.models.propensity import (PropensityNet, train_propensity,
                                                treatment_scores)
from causal_embedding.models.score_ratio_reduction import ScoreRatioNet
from causal_embedding.simulations.dgp import simulate
from causal_embedding.utils.config import baseline_cache_key, target_dims
from causal_embedding.utils.provenance import set_seed
from causal_embedding.utils.metrics import (capture, index_corr2, score_mse, second_moment,
                                            subspace_cos2, top_eigvecs)


def _columns(D):
    """List of p-vectors from a direction vector or a p x k matrix."""
    D = np.asarray(D)
    return [D] if D.ndim == 1 else [D[:, j] for j in range(D.shape[1])]


def _top(H, k):
    """Leading k eigenvectors of H (a vector when k = 1)."""
    U = top_eigvecs(H, k)[0]
    return U.ravel() if k == 1 else U


def _orth_init(first_cols, rank, p, seed):
    """Orthonormal p x rank matrix whose span starts with ``first_cols``.

    Extra columns (rank > len(first_cols)) are Gaussian, seeded.
    """
    cols = [np.asarray(c, dtype=np.float64).reshape(-1, 1) for c in first_cols]
    n_extra = rank - len(cols)
    if n_extra > 0:
        cols.append(np.random.default_rng(seed + 5555).standard_normal((p, n_extra)))
    Q, _ = np.linalg.qr(np.hstack(cols).astype(np.float32))
    return Q[:, :rank].astype(np.float32)


def _expected_methods(cfg):
    out = {'save', 'sir', 'lasso'}
    if 'hybrid_weight' in cfg['baselines']:
        out.add('sir_save')
    if max(target_dims(cfg)) > 1:
        out.add('sir_plus_save')
    return out


def cached_baselines(cfg, seed, cache_dir=None):
    """Baseline directions for (dgp, baselines config, seed), cached on disk.

    The estimators are deterministic; the L1-logistic fit takes ~2 min on the
    linear DGP, so experiments sharing a dataset compute it once.
    """
    path = Path(cache_dir) / f'{baseline_cache_key(cfg, seed)}.npz' if cache_dir else None
    if path is not None and path.exists():
        z = np.load(path)
        methods = sorted({k.rsplit('_', 1)[0] for k in z.files})
        if set(methods) >= _expected_methods(cfg):      # otherwise recompute
            return {m: (z[f'{m}_alpha'], z[f'{m}_beta']) for m in methods}
    data = simulate(cfg['dgp'], seed)
    ka, kb = target_dims(cfg)
    np.random.seed(seed)   # sklearn with random_state=None draws from NumPy's global RNG
    out = baseline_directions(standardize(data['X']), data['A'], data['Y'],
                              cfg['baselines'], ka, kb)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
        np.savez(tmp, **{f'{m}_{k}': v for m, (a, b) in out.items()
                         for k, v in (('alpha', a), ('beta', b))})
        tmp.replace(path)
    return out


def initial_directions(method, p, baselines, seed, oracle=None, dims=(1, 1)):
    """Warm start (alpha_0, beta_0) for the networks."""
    if method in baselines:
        return baselines[method]
    if method == 'random':
        rng = np.random.default_rng(seed + 7777)
        ka, kb = dims
        if (ka, kb) == (1, 1):
            beta0 = rng.standard_normal(p).astype(np.float32); beta0 /= np.linalg.norm(beta0)
            alpha0 = rng.standard_normal(p).astype(np.float32); alpha0 /= np.linalg.norm(alpha0)
            return alpha0, beta0
        beta0 = np.linalg.qr(rng.standard_normal((p, kb)))[0].astype(np.float32)
        alpha0 = np.linalg.qr(rng.standard_normal((p, ka)))[0].astype(np.float32)
        return alpha0, beta0
    if method == 'oracle':
        if oracle is None:
            raise ValueError("init method 'oracle' needs the true directions")
        return oracle
    raise ValueError(f"unknown init method {method!r}")


def fit_treatment(cfg, V, A, beta0, seed):
    """Returns (score_fn(V, A) -> w_A, info dict)."""
    p = V.shape[1]
    if cfg['rank'] == 1 and np.ndim(beta0) == 1:   # W_A = beta_0/||beta_0||, as originally
        W0 = (beta0 / np.linalg.norm(beta0)).reshape(-1, 1).astype(np.float32)
    else:
        W0 = _orth_init(_columns(beta0), cfg['rank'], p, seed)
    if cfg['objective'] == 'bce':
        net = PropensityNet(p, rank=cfg['rank'], hidden=tuple(cfg['hidden']))
        net.W_A.assign(W0, read_value=False)
        net.normalize()
        b = cfg['bce']
        ep, val, ran = train_propensity(
            net, V, A, val_frac=b['val_frac'], max_epochs=b['max_epochs'],
            lr=b['lr'], l2=b['l2'], patience=b['patience'],
            batch_size=b['batch_size'], clip_norm=b['clip_norm'],
            normalize=cfg['normalize'], seed=seed)
        info = dict(selected_epoch_A=ep, val_loss_A=val, epochs_run_A=ran,
                    norm_W_A=float(np.linalg.norm(net.W_A.numpy())))
        return (lambda V_, A_: treatment_scores(net, V_, A_)), info
    if cfg['objective'] == 'ism':
        m = cfg['ism']
        net = ScoreRatioNet(p, obs_dim=1, r_prime=cfg['rank'], s_prime=1,
                            hidden_units=tuple(m['hidden']), name='A_ism')
        net.W_v.assign(W0, read_value=False)
        ep, val, ran = train_ism(
            net, V, A.reshape(-1, 1), val_frac=m['val_frac'],
            max_epochs=m['max_epochs'], lr=m['lr'], lam1=0.0, lam2=m['lam2'],
            lam_l2=m['lam_l2'], patience=m['patience'], clip_norm=m['clip_norm'],
            stiefel=cfg['normalize'], trace=m['trace'], n_hutch=m['n_hutch'],
            seed=seed, split_offset=999)
        info = dict(selected_epoch_A=ep, val_loss_A=val, epochs_run_A=ran,
                    norm_W_A=float(np.linalg.norm(net.W_v.numpy())))
        return (lambda V_, A_: score_vectors(net, V_, A_.reshape(-1, 1))), info
    raise ValueError(f"unknown treatment objective {cfg['objective']!r}")


def fit_directions(X, A, Y, cfg, seed=0, baselines=None, oracle=None):
    """Score-ratio estimates of the treatment and prognostic directions.

    X: (n, p) covariates, A: (n,) binary treatment, Y: (n,) outcome.
    cfg: pipeline configuration (the 'pipeline' section of default.yaml).
    Directions are unit vectors (or p x k orthonormal matrices when
    cfg['dims'] asks for k > 1) in standardised-covariate coordinates.
    Returns a dict with 'beta' (treatment), 'alpha' (prognostic, from H_0),
    the warm start, the H_0 matrices of all constructions, score vectors and
    training information. ``baselines`` reuses precomputed SAVE/SIR/LASSO
    directions; ``oracle`` = (alpha, beta) is needed only for init 'oracle'.

    Python's, NumPy's global and TensorFlow's RNGs are seeded with ``seed``
    before training, so results do not depend on how the baselines were
    obtained (sklearn may draw from NumPy's global RNG).

    With cfg['whiten'] = {'shrinkage': 'ledoit_wolf' | lam, 'min_eig': c} the
    networks run on regularised-whitened covariates V (``whitening_matrix``;
    correlated real covariates, where the N(0, I) reference of the ISM
    objective would otherwise be far from the covariate distribution). Warm
    starts are mapped into V and the estimates back to standardised-covariate
    coordinates; 'W' and 'W_inv' are returned.
    """
    Xs = standardize(np.asarray(X))
    W = W_inv = None
    info = {}
    if cfg.get('whiten'):
        wh = cfg['whiten']
        W, W_inv, info['whiten_shrinkage'] = whitening_matrix(Xs, wh['shrinkage'],
                                                              wh.get('min_eig'))
        info['whiten_dim'] = W.shape[1]
    V = (Xs if W is None else Xs @ W).astype(np.float32)
    A_obs = np.asarray(A)
    Af = A_obs.astype(np.float32)
    Y = np.asarray(Y)
    AY = np.column_stack([A_obs, Y]).astype(np.float32)
    ctrl = A_obs == 0
    p, pv = Xs.shape[1], V.shape[1]     # covariates, network inputs

    # 1. Warm start
    ka, kb = target_dims(cfg)
    if baselines is None:
        baselines = baseline_directions(Xs, A_obs, Y, cfg['baselines'], ka, kb)
    ini = cfg['init']
    alpha0, beta0 = initial_directions(ini['method'], p, baselines, seed, oracle, (ka, kb))
    if 'beta_method' in ini:       # separate warm start for the treatment direction
        beta0 = initial_directions(ini['beta_method'], p, baselines, seed, oracle, (ka, kb))[1]
    if 'alpha_methods' in ini:     # several outcome warm starts, all in the joint bottleneck
        alpha0 = np.column_stack([initial_directions(m, p, baselines, seed, oracle, (ka, kb))[0]
                                  for m in ini['alpha_methods']])
    alpha0_v, beta0_v = map_directions(alpha0, W_inv), map_directions(beta0, W_inv)
    set_seed(seed)

    # 2. Treatment score -> beta_hat. With whitening the treatment network uses the
    #    whitened covariates too; whiten.treatment = false fits the BCE propensity (a
    #    likelihood for p(a | v), no reference density) on the standardised covariates
    #    and maps its score, a gradient, to the whitened coordinates: W_inv w_A(x).
    VA, MA, to_v = V, W, (lambda G: G)
    if W is not None and not (cfg['whiten'].get('treatment', True)
                              or cfg['treatment']['objective'] == 'ism'):
        VA, MA, to_v = Xs.astype(np.float32), None, (lambda G: G @ W_inv.T)
    fn_A, tr_info = fit_treatment(cfg['treatment'], VA, Af,
                                  beta0 if MA is None else beta0_v, seed)
    info.update(tr_info)
    wA_fn = lambda rows, a: to_v(fn_A(VA[rows], a))
    beta_hat = map_directions(_top(second_moment(fn_A(VA, Af)), kb), MA)
    wA_all = wA_fn(slice(None), Af)

    # 3. Joint score
    js = cfg['joint']
    net_AY = ScoreRatioNet(pv, obs_dim=2, r_prime=js['rank'], s_prime=js['s_prime'],
                           hidden_units=tuple(js['hidden']), name='AY')
    net_AY.W_v.assign(_orth_init(_columns(beta0_v) + _columns(alpha0_v), js['rank'], pv, seed),
                      read_value=False)
    ref_np = None      # N(0, I) reference unless joint.reference (a mixture fitted to V)
    if js.get('reference'):
        r = dict(js['reference'])
        if r.pop('density') != 'gmm':
            raise ValueError(f"unknown reference density {js['reference']!r}")
        ref_np, info['reference_components'] = gmm_reference_score(V, **r)
    ep, val, ran = train_ism(
        net_AY, V, AY, val_frac=js['val_frac'], max_epochs=js['max_epochs'],
        lr=js['lr'], lam1=js['lam1'], lam2=js['lam2'], lam_l2=js['lam_l2'],
        patience=js['patience'], clip_norm=js['clip_norm'], stiefel=js['stiefel'],
        trace=js['trace'], n_hutch=js['n_hutch'], seed=seed, ref_np=ref_np)
    info.update(selected_epoch_AY=ep, val_loss_AY=val, epochs_run_AY=ran)

    # 4. H_0 on controls: per-sample subtraction (paper) and the A09 alternatives
    n0 = int(ctrl.sum())
    V0, Y0 = V[ctrl], Y[ctrl]
    AY0 = np.column_stack([np.zeros(n0), Y0]).astype(np.float32)
    wAY0 = score_vectors(net_AY, V0, AY0)
    wA0 = wA_fn(ctrl, np.zeros(n0, dtype=np.float32))
    d = wAY0 - wA0
    wAY_all = score_vectors(net_AY, V, AY)
    H0 = {
        'per_sample': second_moment(d),
        'difference_ctrl': second_moment(wAY0) - second_moment(wA0),
        'difference_all': second_moment(wAY_all) - second_moment(wA_all),
    }
    alpha_hat = _top(H0[cfg['h0']['construction']], ka)
    return dict(alpha=map_directions(alpha_hat, W), beta=beta_hat,
                alpha0=alpha0, beta0=beta0, H0=H0, w_A=wA_all, d=d, w_AY_ctrl=wAY0,
                V=V, X_std=Xs, W=W, W_inv=W_inv, ctrl=ctrl, net_AY=net_AY, AY=AY,
                info=info)


def map_directions(D, M):
    """Directions D after the index-preserving coordinate change M, re-orthonormalised.

    M = None leaves D unchanged. For whitened coordinates v = W x, a direction
    b of x maps to W_inv b and a direction a of v maps back to W a.
    """
    if M is None:
        return D
    Q = np.linalg.qr(M @ np.asarray(D, dtype=np.float64).reshape(M.shape[1], -1))[0]
    return Q.ravel() if np.ndim(D) == 1 else Q


def _h0_readout(H, alpha):
    k = 1 if np.ndim(alpha) == 1 else alpha.shape[1]
    eigs = top_eigvecs(H, k)[1]
    return dict(cos2=subspace_cos2(_top(H, k), alpha), min_eig=float(eigs[-1]),
                eig_ratio=float(eigs[k - 1] / (abs(eigs[k]) + 1e-12)))


def _captures(row, prefix, est, truth):
    """Per-direction capture of a multi-dimensional truth (diagnostic)."""
    if np.ndim(truth) == 2:
        for j, u in enumerate(_columns(truth), 1):
            row[f'{prefix}_capture{j}'] = capture(est, u)


def run_pipeline(cfg, seed, cache_dir=None):
    """Simulate one dataset (cfg['dgp'], seed), fit, and evaluate against the truth.

    Returns a flat dict of metrics. ``cache_dir`` stores the deterministic
    baseline directions (optional).
    """
    t0 = time.time()
    data = simulate(cfg['dgp'], seed)
    alpha, beta = data['alpha'], data['beta']
    row = dict(seed=seed, n_treated=int(data['A'].sum()),
               n_control=int((data['A'] == 0).sum()))

    baselines = cached_baselines(cfg, seed, cache_dir)
    for name, (a_hat, b_hat) in baselines.items():
        row[f'alpha_{name}_cos2'] = subspace_cos2(a_hat, alpha)
        row[f'beta_{name}_cos2'] = subspace_cos2(b_hat, beta)

    fit = fit_directions(data['X'], data['A'], data['Y'], cfg, seed, baselines,
                         oracle=(alpha, beta))
    V, ctrl, n0 = fit['V'], fit['ctrl'], int(fit['ctrl'].sum())
    Af = data['A'].astype(np.float32)
    # Oracle scores are defined in covariate coordinates; with whitening they are
    # evaluated there and mapped to the networks' coordinates (gradients: G W_inv').
    Xo = V if fit['W'] is None else fit['X_std']
    to_v = (lambda G: G) if fit['W'] is None else (lambda G: G @ fit['W_inv'].T)
    row['alpha_init_cos2'] = subspace_cos2(fit['alpha0'], alpha)
    row['beta_init_cos2'] = subspace_cos2(fit['beta0'], beta)
    row.update({k: v for k, v in fit['info'].items() if 'AY' not in k})
    row['beta_sr_cos2'] = subspace_cos2(fit['beta'], beta)
    row['score_error_A'] = score_mse(fit['w_A'], to_v(data['oracle_w_A'](Xo, Af)))
    row['norm_wA'] = float(np.mean(np.linalg.norm(fit['w_A'], axis=1)))
    row.update({k: v for k, v in fit['info'].items() if 'AY' in k})

    alpha_v = map_directions(alpha, fit['W_inv'])    # H_0 lives in the networks' coordinates
    for name, H in fit['H0'].items():
        for k, v in _h0_readout(H, alpha_v).items():
            row[f'h0_{name}_{k}'] = v
    row['alpha_sr_cos2'] = subspace_cos2(fit['alpha'], alpha)
    _captures(row, 'alpha_init', fit['alpha0'], alpha)
    _captures(row, 'beta_init', fit['beta0'], beta)
    _captures(row, 'alpha_sr', fit['alpha'], alpha)
    _captures(row, 'beta_sr', fit['beta'], beta)
    row['score_error_YA'] = score_mse(
        fit['d'], to_v(data['oracle_w_YA'](Xo[ctrl], np.zeros(n0), data['Y'][ctrl])))
    row['norm_wAY'] = float(np.mean(np.linalg.norm(fit['w_AY_ctrl'], axis=1)))

    if 'att' in cfg:   # semi-synthetic DGPs (correlated real covariates, known ATT)
        from causal_embedding.models.att import att_metrics
        # Index agreement Corr^2(est'X, truth'X): the primary recovery metric when the
        # covariates are correlated (cos^2 depends on the coordinates).
        X = np.asarray(data['X'], dtype=np.float64)
        ests = {**baselines, 'init': (fit['alpha0'], fit['beta0']),
                'sr': (fit['alpha'], fit['beta'])}
        for name, (a_hat, b_hat) in ests.items():
            row[f'alpha_{name}_corr2'] = index_corr2(X, a_hat, alpha)
            row[f'beta_{name}_corr2'] = index_corr2(X, b_hat, beta)
        alphas = {'oracle': alpha, 'sr': fit['alpha'], 'balancing': beta,
                  **{m: baselines[m][0] for m in cfg['att']['index_baselines']}}
        row.update(att_metrics(X, data['A'], data['Y'], data['att'], data['e'],
                               alphas, cfg['att'], seed))

    if cfg['diagnostics']['trace_spread']:
        row.update(trace_estimator_spread(
            fit['net_AY'], V, fit['AY'],
            n_hutch_list=tuple(cfg['diagnostics']['n_hutch']),
            n_rep=cfg['diagnostics']['n_rep']))

    row['runtime_sec'] = round(time.time() - t0, 1)
    return row
