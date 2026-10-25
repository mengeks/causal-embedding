"""Tables, LaTeX macros and report of the semi-synthetic WDBC experiment.

    python scripts/make_wdbc_tables.py

Reads   outputs/results/wdbc_{quadratic,sigmoid}/results.csv      (seeds 1-50)
        outputs/results/A11_wdbc_preprocessing/results.csv        (preprocessing note)
        outputs/results/tune_wdbc_warmstart/results.csv           (seeds 101-130)
Writes  outputs/tables/wdbc_numbers.tex        (\\newcommand macros, prefix Wd)
        outputs/tables/tab_wdbc_main.tex       (main text: directions, AIPW ATT, ESS)
        outputs/tables/tab_wdbc_estimators.tex (appendix: OR / IPW / AIPW per representation)
        outputs/tables/tab_wdbc_sensitivity.tex (appendix: preprocessing and warm start)
        outputs/tables/wdbc_report.md          (all of the above, plain text)
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'outputs' / 'results'
TAB = REPO / 'outputs' / 'tables'

SURFACES = {'wdbc_quadratic': ('Q', r'$m(z)=z^2$'), 'wdbc_sigmoid': ('S', r'$m(z)=3\,\sigma(2z)$')}
# (key in results.csv, table label, macro tag, direction column or None)
REPS = [('unadj', 'Unadjusted', 'Unadj', None),
        ('full_linear', r'All 30 covariates, linear', 'FullLin', None),
        ('full_gbm', r'All 30 covariates, boosting', 'FullGbm', None),
        ('lasso', r'LASSO index', 'Lasso', 'alpha_lasso_cos2'),
        ('save', r'SAVE index', 'Save', 'alpha_save_cos2'),
        ('sr', r'Score-ratio index (ours)', 'SR', 'alpha_sr_cos2'),
        ('oracle', r'True index $\alpha^\top V$', 'Oracle', None)]
ESTIMATORS = ('OR', 'IPW', 'AIPW')


def load(name):
    path = RES / name / 'results.csv'
    return pd.read_csv(path) if path.exists() else None


def err_col(rep, est):
    return 'att_unadj_err' if rep == 'unadj' else f'att_{rep}_{est}_err'


def bias_rmse(df, rep, est):
    e = df[err_col(rep, est)].values
    return float(e.mean()), float(np.sqrt(np.mean(e**2))), float(e.std(ddof=1) / np.sqrt(len(e)))


def f3(x):
    return f'{x:.3f}'


def f2(x):
    return f'{x:.2f}'


def main_table(dfs):
    cols = ' & '.join(rf'\multicolumn{{4}}{{c}}{{{SURFACES[ds][1]}}}' for ds in dfs)
    rules = ''.join(rf'\cmidrule(lr){{{2 + 4*i}-{5 + 4*i}}}' for i in range(len(dfs)))
    sub = ' & '.join(['Adjustment set'] + [r'$\cos^2\hat\alpha$ & Bias & RMSE & ESS'] * len(dfs))
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Semi-synthetic WDBC experiment (real covariates, simulated treatment '
             r'and outcomes; ' + str(len(next(iter(dfs.values())))) + r' replications). '
             r'Median $\cos^2(\hat\alpha,\alpha)$; bias and RMSE of the cross-fitted AIPW '
             r'estimate of the sample ATT; median effective sample size of the control odds '
             r'weights as a fraction of $n_0$. The unadjusted row is the difference in means.}',
             r'\label{tab:wdbc}', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\begin{tabular}{l' + 'cccc' * len(dfs) + '}', r'\toprule',
             ' & ' + cols + r'\\', rules, sub + r'\\', r'\midrule']
    for rep, label, _, dcol in REPS:
        cells = [label]
        for df in dfs.values():
            b, r, _ = bias_rmse(df, rep, 'AIPW')
            ess = '--' if rep == 'unadj' else f2(df[f'ess_{rep}'].median())
            cos = f2(df[dcol].median()) if dcol else ('1' if rep == 'oracle' else '--')
            cells += [cos, f'{b:+.2f}', f2(r), ess]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def estimator_table(dfs):
    lines = [r'\begin{table}[h]', r'\centering',
             r'\caption{WDBC experiment: bias / RMSE of the three ATT estimators for each '
             r'adjustment set, median ESS fraction and median largest normalised control '
             r'weight. Source: \texttt{outputs/results/wdbc\_\{quadratic,sigmoid\}/results.csv}.}',
             r'\label{tab:wdbc_estimators}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{llccccc}', r'\toprule',
             r'Outcome & Adjustment set & OR & IPW & AIPW & ESS & max $w$\\', r'\midrule']
    for ds, df in dfs.items():
        for i, (rep, label, _, _) in enumerate(REPS[1:]):
            cells = [SURFACES[ds][1] if i == 0 else '', label]
            for est in ESTIMATORS:
                b, r, _ = bias_rmse(df, rep, est)
                cells.append(f'{b:+.2f} / {r:.2f}')
            cells += [f2(df[f'ess_{rep}'].median()), f2(df[f'maxw_{rep}'].median())]
            lines.append(' & '.join(cells) + r'\\')
        lines.append(r'\midrule' if ds != list(dfs)[-1] else r'\bottomrule')
    lines += [r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def sensitivity_table(abl, tune):
    """Median cos^2(alpha_hat) and SR-index AIPW RMSE per preprocessing / warm-start arm."""
    lines = [r'\begin{table}[h]', r'\centering',
             r'\caption{WDBC sensitivity analyses: median $\cos^2(\hat\alpha,\alpha)$ for the '
             r'score-ratio (SR), SAVE and LASSO directions and RMSE of the AIPW ATT adjusting '
             r'for the score-ratio index. Top: covariate preprocessing (seeds 1--50; each '
             r'arm defines the indices on its own features). Bottom: warm start, on tuning '
             r'seeds 101--130. Q = quadratic, S = sigmoid outcome.}',
             r'\label{tab:wdbc_sensitivity}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{llcccc}', r'\toprule',
             r'& Arm & SR & SAVE & LASSO & RMSE (SR)\\', r'\midrule']
    for title, df, names in (('Preprocessing', abl, ARM_LABELS), ('Warm start', tune, TUNE_LABELS)):
        if df is None:
            continue
        first = True
        for (ds, arm), g in df.groupby(['dataset', 'arm'], sort=False):
            cells = [title if first else '', f"{SURFACES[ds][0]}: {names.get(arm, arm)}"]
            cells += [f2(g[c].median()) for c in ('alpha_sr_cos2', 'alpha_save_cos2',
                                                  'alpha_lasso_cos2')]
            cells.append(f2(bias_rmse(g, 'sr', 'AIPW')[1]))
            lines.append(' & '.join(cells) + r'\\')
            first = False
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


ARM_LABELS = {'quantile_whiten': 'normal scores + whitening (paper)',
              'zscore_whiten': 'z-scores + whitening', 'zscore': 'z-scores only'}
TUNE_LABELS = {'save': r'SAVE ($\beta_0,\alpha_0$)', 'lasso': r'LASSO ($\beta_0,\alpha_0$)',
               'b_lasso_a_save': r'L1-logit $\beta_0$, SAVE $\alpha_0$',
               'b_lasso_a_union': r'L1-logit $\beta_0$, SAVE+LASSO $\alpha_0$ (paper)'}


def macros_for(dfs, abl):
    m = {}
    for ds, df in dfs.items():
        t = 'Wd' + SURFACES[ds][0]
        m[f'{t}NSeeds'] = str(len(df))
        m[f'{t}EssTrue'] = f2(df['ess_true'].median())
        m[f'{t}TreatedShare'] = f2((df['n_treated'] / (df['n_treated'] + df['n_control'])).median())
        m[f'{t}SRBetaMed'] = f2(df['beta_sr_cos2'].median())
        for rep, _, tag, dcol in REPS:
            if dcol:
                m[f'{t}{tag}AlphaMed'] = f2(df[dcol].median())
            if rep != 'unadj':
                m[f'{t}{tag}Ess'] = f2(df[f'ess_{rep}'].median())
            for est in (('AIPW',) if rep == 'unadj' else ESTIMATORS):
                b, r, _ = bias_rmse(df, rep, est)
                suffix = '' if est == 'AIPW' else est.title()
                m[f'{t}{tag}Bias{suffix}'] = f'{b:+.2f}'
                m[f'{t}{tag}Rmse{suffix}'] = f2(r)
    if abl is not None:
        for (ds, arm), g in abl.groupby(['dataset', 'arm']):
            tag = 'Wd' + SURFACES[ds][0] + {'quantile_whiten': 'Qw', 'zscore_whiten': 'Zw',
                                            'zscore': 'Z'}[arm]
            m[f'{tag}SRAlphaMed'] = f2(g['alpha_sr_cos2'].median())
            m[f'{tag}SaveAlphaMed'] = f2(g['alpha_save_cos2'].median())
    return m


def report(dfs, abl, tune):
    md = ['# Semi-synthetic WDBC experiment (generated by scripts/make_wdbc_tables.py)', '']
    for ds, df in dfs.items():
        md += [f'## {ds} ({len(df)} seeds)', '',
               f"treated share {(df['n_treated'] / (df['n_treated'] + df['n_control'])).median():.3f}, true ATT median "
               f"{df['att_true'].median():.3f}, ESS fraction under the true propensity "
               f"{df['ess_true'].median():.3f}", '',
               '| adjustment set | median cos2 alpha [IQR] | estimator | bias (MC se) | RMSE | median ESS | median max w |',
               '|---|---|---|---|---|---|---|']
        for rep, label, _, dcol in REPS:
            q = (f"{df[dcol].median():.3f} [{df[dcol].quantile(.25):.3f}, "
                 f"{df[dcol].quantile(.75):.3f}]") if dcol else ''
            for est in (('AIPW',) if rep == 'unadj' else ESTIMATORS):
                b, r, se = bias_rmse(df, rep, est)
                ess = '' if rep == 'unadj' else f"{df[f'ess_{rep}'].median():.3f}"
                mw = '' if rep == 'unadj' else f"{df[f'maxw_{rep}'].median():.3f}"
                md.append(f'| {label} | {q} | {est} | {b:+.3f} ({se:.3f}) | {r:.3f} | {ess} | {mw} |')
        md += ['', f"beta: median cos2 SR {df['beta_sr_cos2'].median():.3f}, L1-logistic "
               f"{df['beta_lasso_cos2'].median():.3f}, SAVE {df['beta_save_cos2'].median():.3f}", '']
    for title, df, names in (('Preprocessing (A11, seeds 1-50)', abl, ARM_LABELS),
                             ('Warm start (tuning seeds 101-130)', tune, TUNE_LABELS)):
        if df is None:
            continue
        md += [f'## {title}', '', '| dataset | arm | SR | SAVE | LASSO | init | SR-index AIPW RMSE |',
               '|---|---|---|---|---|---|---|']
        for (ds, arm), g in df.groupby(['dataset', 'arm'], sort=False):
            md.append(f"| {ds} | {arm} | " + ' | '.join(
                f'{g[c].median():.3f}' for c in ('alpha_sr_cos2', 'alpha_save_cos2',
                                                 'alpha_lasso_cos2', 'alpha_init_cos2'))
                + f" | {bias_rmse(g, 'sr', 'AIPW')[1]:.3f} |")
        md.append('')
    return '\n'.join(md) + '\n'


def main():
    dfs = {ds: df for ds in SURFACES if (df := load(ds)) is not None}
    abl, tune = load('A11_wdbc_preprocessing'), load('tune_wdbc_warmstart')
    if not dfs:
        raise SystemExit('no WDBC results yet: run bash experiments/run_wdbc.sh')
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / 'tab_wdbc_main.tex').write_text(main_table(dfs))
    (TAB / 'tab_wdbc_estimators.tex').write_text(estimator_table(dfs))
    if abl is not None or tune is not None:
        (TAB / 'tab_wdbc_sensitivity.tex').write_text(sensitivity_table(abl, tune))
    m = macros_for(dfs, abl)
    lines = ['% Generated by scripts/make_wdbc_tables.py; do not edit.']
    lines += [rf'\newcommand{{\{k}}}{{{v}}}' for k, v in sorted(m.items())]
    (TAB / 'wdbc_numbers.tex').write_text('\n'.join(lines) + '\n')
    (TAB / 'wdbc_report.md').write_text(report(dfs, abl, tune))
    print((TAB / 'wdbc_report.md').read_text())


if __name__ == '__main__':
    main()
