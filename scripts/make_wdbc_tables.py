"""Tables, LaTeX macros and report of the semi-synthetic WDBC experiment.

    python scripts/make_wdbc_tables.py

Reads   outputs/results/wdbc_quadratic/results.csv            (seeds 1-50)
        outputs/results/A11_wdbc_preprocessing/results.csv    (preprocessing note, seeds 1-20)
Writes  outputs/tables/wdbc_numbers.tex          (\\newcommand macros, prefix Wd)
        outputs/tables/tab_wdbc_main.tex         (main text: recovery, AIPW ATT, overlap)
        outputs/tables/tab_wdbc_estimators.tex   (appendix: OR / IPW / AIPW per adjustment set)
        outputs/tables/tab_wdbc_sensitivity.tex  (appendix: preprocessing arms)
        outputs/tables/wdbc_report.md            (all of the above, plain text)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'outputs' / 'results'
TAB = REPO / 'outputs' / 'tables'

# (key in results.csv, table label, macro tag, direction-recovery key or None)
REPS = [('unadj', 'Unadjusted (difference in means)', 'Unadj', None),
        ('full_linear', 'All 30 covariates, linear', 'FullLin', None),
        ('full_gbm', 'All 30 covariates, boosting', 'FullGbm', None),
        ('lasso', r'LASSO score $\hat\alpha^\top X$', 'Lasso', 'lasso'),
        ('save', r'SAVE score $\hat\alpha^\top X$', 'Save', 'save'),
        ('sr', r'Score-ratio score $\hat\alpha^\top X$ (ours)', 'SR', 'sr'),
        ('oracle', r'True prognostic score $\alpha^\top X$', 'Oracle', None),
        ('balancing', r'True balancing score $\beta^\top X$', 'Bal', None)]
MAIN_REPS = ('unadj', 'full_linear', 'full_gbm', 'lasso', 'save', 'sr', 'oracle')
ESTIMATORS = ('OR', 'IPW', 'AIPW')
ARMS = {'paper': ('Paper', r'$\lambda_k\ge0.2$, exact (paper)'),
        'min_eig_0.05': ('CutLow', r'$\lambda_k\ge0.05$'),
        'min_eig_0.1': ('CutMid', r'$\lambda_k\ge0.1$'),
        'min_eig_0.3': ('CutHigh', r'$\lambda_k\ge0.3$'),
        'ledoit_wolf': ('LW', 'Ledoit--Wolf shrinkage, all 30'),
        'shrink_0.3': ('Shrink', r'shrinkage $0.3$, all 30'),
        'exact': ('Exact', 'exact whitening, all 30'),
        'none': ('None', 'no whitening'),
        'treatment_unwhitened': ('TreatRaw', 'propensity net unwhitened'),
        'gmm_reference': ('Gmm', r'mixture reference $\rho$'),
        'zscore': ('Zscore', 'z-scores, not normal scores'),
        'noise_1': ('Noise', r'outcome noise $\sigma=1$'),
        'oracle_init': ('OracleInit', 'true warm start (reference)')}


def load(name):
    path = RES / name / 'results.csv'
    return pd.read_csv(path) if path.exists() else None


def err(df, rep, est):
    return df['att_unadj_err' if rep == 'unadj' else f'att_{rep}_{est}_err'].to_numpy()


def bias_rmse(df, rep, est):
    e = err(df, rep, est)
    return float(e.mean()), float(np.sqrt(np.mean(e**2))), float(e.std(ddof=1) / np.sqrt(len(e)))


def med(df, col):
    return float(df[col].median())


def f2(x):
    return f'{x:.2f}'


def dgp_constants():
    """Index correlation, kept components and index variance lost by the truncation."""
    from causal_embedding.models.baselines import whitening_matrix
    from causal_embedding.simulations.semisynthetic import index_constants, wdbc_covariates
    from causal_embedding.utils.config import dataset_config
    cfg, _ = dataset_config('wdbc_quadratic', REPO / 'configs' / 'experiments')
    c = index_constants(cfg['dgp'])
    X, _ = wdbc_covariates(cfg['dgp']['covariates'], cfg['dgp']['source'])
    wh = cfg['whiten']
    W, W_inv, _ = whitening_matrix(X, wh['shrinkage'], wh.get('min_eig'))
    P = W @ W_inv                                    # projection onto the kept components
    lost = lambda v: 1 - np.var(X @ P @ v) / np.var(X @ v)
    S = np.cov(X.T, bias=True)
    e = expit(c['b0'] + cfg['dgp']['s_T'] * (c['s']**2 - 1))
    return dict(corr_ts=float(np.corrcoef(c['t'], c['s'])[0, 1]), kept=W.shape[1],
                share_e99=float(np.mean(e > 0.99)),
                lost_alpha=float(lost(c['alpha'])), lost_beta=float(lost(c['beta'])),
                b0=float(c['b0']), min_eig=float(np.linalg.eigvalsh(S).min()))


def ipw_check(seeds):
    """IPW on the true prognostic index with a weaker spline penalty (C = 100) and with
    the true propensity e(X): is the IPW bias of the paper learner a smoothing artefact?"""
    from causal_embedding.models.att import att_from_nuisances, cross_fit
    from causal_embedding.simulations.dgp import simulate
    from causal_embedding.utils.config import dataset_config
    cfg, _ = dataset_config('wdbc_quadratic', REPO / 'configs' / 'experiments')
    c = dict(cfg['att'], spline_logit_C=100.0)
    weak, true_e = [], []
    for seed in seeds:
        d = simulate(cfg['dgp'], seed)
        X, A, Y = d['X'].astype(float), d['A'].astype(int), d['Y'].astype(float)
        m0, e = cross_fit(X @ d['alpha'], A, Y, 'index', c, seed)
        weak.append(att_from_nuisances(A, Y, m0, e)['IPW'] - d['att'])
        e = np.clip(d['e'], cfg['att']['clip'], 1 - cfg['att']['clip'])
        true_e.append(att_from_nuisances(A, Y, np.zeros(len(A)), e)['IPW'] - d['att'])
    rm = lambda v: (float(np.mean(v)), float(np.sqrt(np.mean(np.square(v)))))
    return dict(weak=rm(weak), true_e=rm(true_e))


def main_table(df):
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Semi-synthetic WDBC experiment: real covariates, simulated treatment '
             r'and outcomes, ' + str(len(df)) + r' replications. $\mathrm{Corr}^2$: median '
             r'$\mathrm{Corr}^2(\hat\alpha^\top X,\alpha^\top X)$. Bias and RMSE of the '
             r'cross-fitted AIPW estimate of the sample ATT (true value about '
             + f2(med(df, 'att_true')) + r'). $\mathrm{ESS}/n_0$ and $\mathcal O$: median '
             r'effective sample size of the control odds weights and overlap divergence, '
             r'each adjustment set with its own propensity score.}',
             r'\label{tab:wdbc}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{lccccc}', r'\toprule',
             r'Adjustment set & $\mathrm{Corr}^2$ & Bias & RMSE & $\mathrm{ESS}/n_0$ & '
             r'$\mathcal O$\\', r'\midrule']
    for rep, label, _, dkey in REPS:
        if rep not in MAIN_REPS:
            continue
        b, r, _ = bias_rmse(df, rep, 'AIPW')
        corr = f2(med(df, f'alpha_{dkey}_corr2')) if dkey else ('1' if rep == 'oracle' else '--')
        ess = '--' if rep == 'unadj' else f2(med(df, f'ess_{rep}'))
        odiv = '--' if rep == 'unadj' else f2(med(df, f'odiv_{rep}'))
        lines.append(' & '.join([label.replace(r' (difference in means)', ''), corr,
                                 f'{b:+.2f}', f2(r), ess, odiv]) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def estimator_table(df):
    lines = [r'\begin{table}[h]', r'\centering',
             r'\caption{WDBC experiment: bias / RMSE of the three ATT estimators for each '
             r'adjustment set (' + str(len(df)) + r' replications), median ESS fraction, '
             r'overlap divergence and largest normalised control weight. Source: '
             r'\texttt{outputs/results/wdbc\_quadratic/results.csv}.}',
             r'\label{tab:wdbc_estimators}', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\begin{tabular}{lcccccc}', r'\toprule',
             r'Adjustment set & OR & IPW & AIPW & $\mathrm{ESS}/n_0$ & $\mathcal O$ & '
             r'max $w$\\', r'\midrule']
    for rep, label, _, _ in REPS[1:]:
        cells = [label]
        for est in ESTIMATORS:
            b, r, _ = bias_rmse(df, rep, est)
            cells.append(f'{b:+.2f} / {r:.2f}')
        cells += [f2(med(df, f'ess_{rep}')), f2(med(df, f'odiv_{rep}')),
                  f2(med(df, f'maxw_{rep}'))]
        lines.append(' & '.join(cells) + r'\\')
    lines.append(r'\midrule')
    lines.append(r'True propensity $e(X)$ & & & & ' + f2(med(df, 'ess_true')) + ' & '
                 + f2(med(df, 'odiv_true')) + r' & \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def sensitivity_table(abl):
    lines = [r'\begin{table}[h]', r'\centering',
             r'\caption{WDBC preprocessing (research note A11, ' + str(abl['seed'].nunique())
             + r' paired replications): median $\mathrm{Corr}^2$ of the score-ratio (SR) and '
             r'SAVE prognostic scores and of the SR treatment score, and RMSE of the AIPW '
             r'ATT adjusting for the SR score. $\lambda_k$: eigenvalues of the covariate '
             r'correlation matrix kept by the whitening.}',
             r'\label{tab:wdbc_sensitivity}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{lcccc}', r'\toprule',
             r'Arm & SR $\hat\alpha$ & SAVE $\hat\alpha$ & SR $\hat\beta$ & RMSE (SR)\\',
             r'\midrule']
    for arm, g in abl.groupby('arm', sort=False):
        cells = [ARMS.get(arm, (arm, arm))[1]]
        cells += [f2(med(g, c)) for c in ('alpha_sr_corr2', 'alpha_save_corr2', 'beta_sr_corr2')]
        cells.append(f2(bias_rmse(g, 'sr', 'AIPW')[1]))
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def macros(df, abl, k, ipw):
    m = {'WdNSeeds': str(len(df)),
         'WdTreatedShare': f2((df['n_treated'] / (df['n_treated'] + df['n_control'])).median()),
         'WdAttTrue': f2(med(df, 'att_true')),
         'WdEssTrue': f2(med(df, 'ess_true')), 'WdOdivTrue': f'{med(df, "odiv_true"):.1f}',
         'WdCorrTS': f2(k['corr_ts']), 'WdKept': str(k['kept']),
         'WdLostAlpha': f'{100 * k["lost_alpha"]:.1f}', 'WdLostBeta': f'{100 * k["lost_beta"]:.1f}',
         'WdMinEig': f'{k["min_eig"]:.1e}'.replace('e-0', r'\times10^{-') + '}',
         'WdSRBetaCorr': f2(med(df, 'beta_sr_corr2')),
         'WdSaveBetaCorr': f2(med(df, 'beta_save_corr2')),
         'WdSRAlphaCosSq': f2(med(df, 'alpha_sr_cos2')),
         'WdSRAlphaMin': f2(df['alpha_sr_corr2'].min()),
         'WdSaveAlphaMin': f2(df['alpha_save_corr2'].min()),
         'WdShareEHigh': f'{100 * k["share_e99"]:.1f}',
         'WdIpwWeakBias': f'{ipw["weak"][0]:+.2f}', 'WdIpwWeakRmse': f2(ipw['weak'][1]),
         'WdIpwTrueEBias': f'{ipw["true_e"][0]:+.2f}', 'WdIpwTrueERmse': f2(ipw['true_e'][1]),
         'WdSRBeatsInit': str(int((df['alpha_sr_corr2'] > df['alpha_init_corr2']).sum()))}
    for rep, _, tag, dkey in REPS:
        if dkey:
            m[f'Wd{tag}AlphaCorr'] = f2(med(df, f'alpha_{dkey}_corr2'))
        if rep != 'unadj':
            m[f'Wd{tag}Ess'] = f2(med(df, f'ess_{rep}'))
            m[f'Wd{tag}Odiv'] = f2(med(df, f'odiv_{rep}'))
        for est in (('AIPW',) if rep == 'unadj' else ESTIMATORS):
            b, r, _ = bias_rmse(df, rep, est)
            suffix = '' if est == 'AIPW' else est.title()
            m[f'Wd{tag}Bias{suffix}'] = f'{b:+.2f}'
            m[f'Wd{tag}Rmse{suffix}'] = f2(r)
    if abl is not None:
        for arm, g in abl.groupby('arm'):
            tag = 'WdAbl' + ARMS.get(arm, (arm.title().replace('_', ''),))[0]
            m[f'{tag}SRAlpha'] = f2(med(g, 'alpha_sr_corr2'))
            m[f'{tag}SaveAlpha'] = f2(med(g, 'alpha_save_corr2'))
            m[f'{tag}SRBeta'] = f2(med(g, 'beta_sr_corr2'))
            m[f'{tag}SRRmse'] = f2(bias_rmse(g, 'sr', 'AIPW')[1])
    return m


def report(df, abl, k, ipw):
    md = ['# Semi-synthetic WDBC experiment (generated by scripts/make_wdbc_tables.py)', '',
          f"{len(df)} seeds; treated share {(df['n_treated'] / (df['n_treated'] + df['n_control'])).median():.3f}; "
          f"true sample ATT median {med(df, 'att_true'):.3f}; corr(t, s) = {k['corr_ts']:.3f}; "
          f"b0 = {k['b0']:.3f}.", '',
          f"Overlap under the true propensity: median ESS/n0 {med(df, 'ess_true'):.3f}, "
          f"overlap divergence {med(df, 'odiv_true'):.2f}.", '',
          f"Whitening keeps {k['kept']} of 30 principal components; index variance lost: "
          f"alpha {100 * k['lost_alpha']:.2f}%, beta {100 * k['lost_beta']:.2f}%.", '',
          '## Direction recovery (median [IQR])', '',
          '| method | Corr2 alpha | cos2 alpha | Corr2 beta | cos2 beta |', '|---|---|---|---|---|']
    q = lambda c: f"{df[c].median():.3f} [{df[c].quantile(.25):.3f}, {df[c].quantile(.75):.3f}]"
    for m in ('lasso', 'sir', 'save', 'init', 'sr'):
        md.append(f"| {m} | {q(f'alpha_{m}_corr2')} | {q(f'alpha_{m}_cos2')} | "
                  f"{q(f'beta_{m}_corr2')} | {q(f'beta_{m}_cos2')} |")
    md += ['', f"SR improves on its SAVE warm start for alpha on "
           f"{int((df['alpha_sr_corr2'] > df['alpha_init_corr2']).sum())} of {len(df)} seeds; "
           f"min Corr2 alpha (SR) {df['alpha_sr_corr2'].min():.3f}.", '',
           '## ATT estimation', '',
           '| adjustment set | estimator | bias (MC se) | RMSE | median ESS/n0 | median O | median max w |',
           '|---|---|---|---|---|---|---|']
    for rep, label, _, _ in REPS:
        for est in (('AIPW',) if rep == 'unadj' else ESTIMATORS):
            b, r, se = bias_rmse(df, rep, est)
            extra = (['', '', ''] if rep == 'unadj' else
                     [f"{med(df, f'ess_{rep}'):.3f}", f"{med(df, f'odiv_{rep}'):.2f}",
                      f"{med(df, f'maxw_{rep}'):.3f}"])
            md.append(f'| {label} | {est} | {b:+.3f} ({se:.3f}) | {r:.3f} | ' + ' | '.join(extra) + ' |')
    md += ['', 'IPW on the true prognostic index (check of the spline propensity): '
           f"spline penalty C = 100 bias {ipw['weak'][0]:+.3f}, RMSE {ipw['weak'][1]:.3f}; "
           f"true propensity e(X) bias {ipw['true_e'][0]:+.3f}, RMSE {ipw['true_e'][1]:.3f}."]
    if abl is not None:
        md += ['', f"## Preprocessing (A11, seeds {abl['seed'].min()}-{abl['seed'].max()})", '',
               '| arm | Corr2 alpha SR | Corr2 alpha SAVE | Corr2 alpha init | Corr2 beta SR | '
               'cos2 alpha SR | AIPW RMSE SR | AIPW RMSE SAVE | median ESS SR |',
               '|---|---|---|---|---|---|---|---|---|']
        for arm, g in abl.groupby('arm', sort=False):
            md.append(f"| {arm} | " + ' | '.join(f'{med(g, c):.3f}' for c in (
                'alpha_sr_corr2', 'alpha_save_corr2', 'alpha_init_corr2', 'beta_sr_corr2',
                'alpha_sr_cos2'))
                + f" | {bias_rmse(g, 'sr', 'AIPW')[1]:.3f} | {bias_rmse(g, 'save', 'AIPW')[1]:.3f}"
                f" | {med(g, 'ess_sr'):.3f} |")
    return '\n'.join(md) + '\n'


def main():
    df, abl = load('wdbc_quadratic'), load('A11_wdbc_preprocessing')
    if df is None:
        raise SystemExit('no WDBC results yet: run bash experiments/run_wdbc.sh')
    k = dgp_constants()
    ipw = ipw_check(sorted(df['seed']))
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / 'tab_wdbc_main.tex').write_text(main_table(df))
    (TAB / 'tab_wdbc_estimators.tex').write_text(estimator_table(df))
    if abl is not None:
        (TAB / 'tab_wdbc_sensitivity.tex').write_text(sensitivity_table(abl))
    lines = ['% Generated by scripts/make_wdbc_tables.py; do not edit.']
    lines += [rf'\newcommand{{\{n}}}{{{v}}}' for n, v in sorted(macros(df, abl, k, ipw).items())]
    (TAB / 'wdbc_numbers.tex').write_text('\n'.join(lines) + '\n')
    (TAB / 'wdbc_report.md').write_text(report(df, abl, k, ipw))
    print((TAB / 'wdbc_report.md').read_text())


if __name__ == '__main__':
    main()
