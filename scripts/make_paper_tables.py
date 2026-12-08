"""Paper tables, LaTeX number macros, ablation summaries, replication check.

    python scripts/make_paper_tables.py

Reads   outputs/results/<experiment>/results.csv  (scripts/run_simulation.py)
        outputs/results/legacy/*.csv               (original runs, Sep 2026)
Writes  outputs/tables/paper_numbers.tex           (\\newcommand macros used by the manuscript)
        outputs/tables/tab_<dataset>_seeds.tex     (per-seed breakdowns)
        outputs/tables/ablations.md, ablations.csv (research-note comparisons)
        outputs/tables/replication_check.md        (package rerun vs original CSVs)
and prints the success criteria of configs/default.yaml.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from causal_embedding.utils.config import evaluation_criteria

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'outputs' / 'results'
TAB = REPO / 'outputs' / 'tables'

# Extra columns reported per research note (besides the two direction metrics).
NOTE_COLUMNS = {
    'A01_treatment_objective': ['score_error_A', 'selected_epoch_A'],
    'A03_initialization': ['beta_init_cos2', 'alpha_init_cos2'],
    'A04_propensity_rank': ['score_error_A'],
    'A05_joint_score_rank': ['selected_epoch_AY', 'score_error_YA'],
    'A06_wa_normalization': ['norm_W_A', 'norm_wA', 'score_error_A'],
    'A08_propensity_hidden': ['score_error_A', 'selected_epoch_A'],
    'A09_h0_construction': ['h0_per_sample_cos2', 'h0_difference_ctrl_cos2',
                            'h0_difference_all_cos2', 'h0_per_sample_min_eig',
                            'h0_difference_ctrl_min_eig', 'h0_difference_all_min_eig'],
    'A10_trace_estimator': ['selected_epoch_AY', 'trace_exact', 'trace_hutch4_sd',
                            'trace_hutch8_sd'],
}


METHODS = {'save': 'Save', 'sir': 'Sir', 'lasso': 'Lasso', 'sir_save': 'Hybrid',
           'sir_plus_save': 'SirPlusSave'}

# Rank-2 tuning record: (experiment, hyperparameters varied, selected arm or None).
TUNING = [
    ('tune_rank2_s0_start', 'starting configuration', 'start'),
    ('tune_rank2_s1_warmstart', 'SIR-SAVE weight w (0 = SAVE, 1 = SIR) x outcome slices', 'w0.1_slices3'),
    ('tune_rank2_s1b_sirplussave', 'SIR+SAVE warm start x outcome slices', None),
    ('tune_rank2_s2_joint', 'joint-network width x early-stopping patience', 'h64_pat100'),
    ('tune_rank2_s2b_joint_wider', 'joint-network width, grid extended to 128', 'h64_pat100'),
    ('tune_rank2_s3_joint_lr', 'joint learning rate x joint-network depth', '2x64_lr3.0e-3'),
]


def load(name):
    path = RES / name / 'results.csv'
    return pd.read_csv(path) if path.exists() else None


def med(x):
    return float(np.median(x))


def fmt_range(x, nd=3):
    x = np.asarray(x, dtype=float)
    return f"{np.median(x):.{nd}f} [{x.min():.{nd}f}, {x.max():.{nd}f}]"


def criterion(df, crit):
    b, a = df['beta_sr_cos2'].values, df['alpha_sr_cos2'].values
    n_ok = int(np.sum((b >= crit['floor']) & (a >= crit['floor'])))
    ok = (med(b) >= crit['median_beta'] and med(a) >= crit['median_alpha']
          and n_ok >= crit['min_frac_above_floor'] * len(df))
    return ok, n_ok


def per_seed_table(df, groups, caption, label):
    """Booktabs table: one row per seed, (beta, alpha) column pairs per method."""
    spec = 'l' + 'cc' * len(groups)
    top = ' & '.join([''] + [rf'\multicolumn{{2}}{{c}}{{{g}}}' for g, _ in groups]) + r'\\'
    rules = ''.join(rf'\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}' for i in range(len(groups)))
    sub = ' & '.join(['Seed'] + [r'$\hat\beta$ & $\hat\alpha$'] * len(groups)) + r'\\'
    lines = [r'\begin{table}[h]', r'\centering', rf'\caption{{{caption}}}',
             rf'\label{{{label}}}', r'\small', rf'\begin{{tabular}}{{{spec}}}', r'\toprule',
             top, rules, sub, r'\midrule']
    cols = [c for _, pair in groups for c in pair]
    for _, r in df.sort_values('seed').iterrows():
        lines.append(' & '.join([str(int(r['seed']))] + [f"{r[c]:.3f}" for c in cols]) + r'\\')
    lines += [r'\midrule',
              ' & '.join(['Median'] + [f"{med(df[c]):.3f}" for c in cols]) + r'\\',
              r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def main_tables(macros, report):
    crit = evaluation_criteria()
    names = {'linear_rank1': 'Lin', 'nonlinear_rank1': 'Nl', 'nonlinear_rank2': 'Mi'}
    for ds, tag in names.items():
        df = load(ds)
        if df is None:
            report.append(f"- {ds}: no results yet")
            continue
        ok, n_ok = criterion(df, crit[ds])
        c = crit[ds]
        report.append(f"- {ds}: beta {fmt_range(df['beta_sr_cos2'])}, alpha "
                      f"{fmt_range(df['alpha_sr_cos2'])}, seeds >= {c['floor']}: "
                      f"{n_ok}/{len(df)} -> {'PASS' if ok else 'FAIL'}")
        macros.update({
            f'{tag}NSeeds': str(len(df)),
            f'{tag}SRBetaMed': f"{med(df['beta_sr_cos2']):.3f}",
            f'{tag}SRAlphaMed': f"{med(df['alpha_sr_cos2']):.3f}",
            f'{tag}SRSeedsAboveFloor': str(n_ok),
            f'{tag}InitBetaMed': f"{med(df['beta_init_cos2']):.3f}",
            f'{tag}InitAlphaMed': f"{med(df['alpha_init_cos2']):.3f}",
        })
        for m, camel in METHODS.items():
            if f'beta_{m}_cos2' in df:
                macros[f'{tag}{camel}BetaMed'] = f"{med(df[f'beta_{m}_cos2']):.3f}"
                macros[f'{tag}{camel}AlphaMed'] = f"{med(df[f'alpha_{m}_cos2']):.3f}"
        for d, word in (('alpha', 'Alpha'), ('beta', 'Beta')):
            for j, num in ((1, 'One'), (2, 'Two')):
                for stage, st in (('sr', 'SR'), ('init', 'Init')):
                    col = f'{d}_{stage}_capture{j}'
                    if col in df:
                        macros[f'{tag}{st}Cap{word}{num}'] = f"{med(df[col]):.3f}"
        groups = [('Score ratio', ('beta_sr_cos2', 'alpha_sr_cos2'))]
        shown = (('sir_save', 'SIR-SAVE'),) if ds == 'nonlinear_rank2' else ()
        groups += [(lab, (f'beta_{m}_cos2', f'alpha_{m}_cos2'))
                   for m, lab in shown + (('save', 'SAVE'), ('sir', 'SIR'), ('lasso', 'LASSO'))]
        if ds == 'nonlinear_rank2':
            what = (r"Per-seed fraction of the two-dimensional subspace captured, "
                    r"$\operatorname{tr}(\widehat P P)/2$, rank-two multi-index model "
                    r"(LASSO estimates one direction, so at most 0.5).")
        else:
            what = (r"Per-seed $\cos^2$ between estimated and true directions, "
                    + ('linear' if ds == 'linear_rank1' else 'nonlinear') + r" rank-one model.")
        caption = (what + r" Source: \texttt{outputs/results/"
                   + ds.replace('_', r'\_') + r"/results.csv}.")
        (TAB / f'tab_{ds}_seeds.tex').write_text(
            per_seed_table(df, groups, caption, f'tab:{ds}_seeds'))

    for name, word in (('nonlinear_rank2_untuned', 'Untuned'),
                       ('nonlinear_rank2_oracle_init', 'OracleInit')):
        ref = load(name)
        if ref is not None:
            macros[f'Mi{word}AlphaMed'] = f"{med(ref['alpha_sr_cos2']):.3f}"
            macros[f'Mi{word}BetaMed'] = f"{med(ref['beta_sr_cos2']):.3f}"
    mi = load('nonlinear_rank2')
    if mi is not None:   # paired: seeds on which SR beats its own warm start
        for d, word in (('alpha', 'Alpha'), ('beta', 'Beta')):
            macros[f'MiSRBeatsInit{word}'] = str(int((mi[f'{d}_sr_cos2'] > mi[f'{d}_init_cos2']).sum()))

    a03 = load('A03_initialization')
    if a03 is not None:
        for ds, tag in names.items():
            g = a03[(a03.dataset == ds) & (a03.arm == 'random')]
            if len(g):
                macros[f'{tag}RandomBetaMed'] = f"{med(g['beta_sr_cos2']):.3f}"
                macros[f'{tag}RandomAlphaMed'] = f"{med(g['alpha_sr_cos2']):.3f}"
                macros[f'{tag}RandomNSeeds'] = str(len(g))


def main_hashes():
    """Config hash of each dataset's main configuration."""
    from causal_embedding.utils.config import config_hash, expand_experiment
    out = {}
    for ds in ('linear_rank1', 'nonlinear_rank1'):
        _, jobs, _ = expand_experiment(REPO / 'configs' / 'experiments' / f'{ds}.yaml')
        out[ds] = config_hash(jobs[0][2])
    return out


def paired(g_arm, g_ref, col):
    """Median paired difference (arm - main) and #seeds where arm > main."""
    m = g_arm[['seed', col]].merge(g_ref[['seed', col]], on='seed', suffixes=('', '_ref'))
    diff = m[col] - m[f'{col}_ref']
    return f"{np.median(diff):+.3f} ({int((diff > 0).sum())}/{len(diff)})"


def _arm(df, ds, arm):
    return df[(df.dataset == ds) & (df.arm == arm)].sort_values('seed')


def _paired_main(df, ds, arm, col, main_hash):
    """(seeds where main beats arm, median of main - arm) on the same data."""
    m = _arm(df, ds, arm)[['seed', col]].merge(
        df[(df.dataset == ds) & (df.config_hash == main_hash)][['seed', col]],
        on='seed', suffixes=('_arm', '_main'))
    diff = m[f'{col}_main'] - m[f'{col}_arm']
    return int((diff > 0).sum()), float(np.median(diff))


def ablation_macros(macros):
    """Numbers quoted in the manuscript's Appendix B (controlled comparisons)."""
    ref = main_hashes()
    tags = {'linear_rank1': 'Lin', 'nonlinear_rank1': 'Nl'}
    a01, a04 = load('A01_treatment_objective'), load('A04_propensity_rank')
    a05, a06 = load('A05_joint_score_rank'), load('A06_wa_normalization')
    a08, a03 = load('A08_propensity_hidden'), load('A03_initialization')
    if any(x is None for x in (a01, a03, a04, a05, a06, a08)):
        return
    for ds, t in tags.items():
        wins, gain = _paired_main(a01, ds, 'ism', 'beta_sr_cos2', ref[ds])
        macros[f'AblObjWins{t}'], macros[f'AblObjGain{t}'] = str(wins), f'{gain:.3f}'
        for arm, word in (('r2', 'Two'), ('r5', 'Five')):
            macros[f'AblRank{word}Wins{t}'] = str(_paired_main(a04, ds, arm, 'beta_sr_cos2', ref[ds])[0])
        macros[f'AblNormNone{t}'] = f"{med(_arm(a06, ds, 'none')['beta_sr_cos2']):.3f}"
    macros['AblRankFiveNl'] = f"{med(_arm(a04, 'nonlinear_rank1', 'r5')['beta_sr_cos2']):.3f}"
    macros['AblNormMaxNorm'] = f"{a06[a06.arm == 'none']['norm_W_A'].max():.1f}"
    macros['AblHiddenLinearNl'] = f"{med(_arm(a08, 'nonlinear_rank1', 'linear')['beta_sr_cos2']):.3f}"
    macros['AblJointOneLin'] = f"{med(_arm(a05, 'linear_rank1', 'r1')['alpha_sr_cos2']):.3f}"
    gains = [-_paired_main(a03, ds, 'oracle', c, ref[ds])[1]
             for ds in tags for c in ('beta_sr_cos2', 'alpha_sr_cos2')]
    macros['AblInitOracleMaxGain'] = f'{max(gains):.2f}'


def ablation_tables(suffix=''):  # suffix selects e.g. outputs/results/A*_20seeds
    md, rows, ref_hash = [], [], main_hashes()
    for name, extra in NOTE_COLUMNS.items():
        df = load(name + suffix)
        if df is None:
            md.append(f"## {name}{suffix}\n\n_no results yet_\n")
            continue
        cols = ['beta_sr_cos2', 'alpha_sr_cos2'] + [c for c in extra if c in df]
        md.append(f"## {name}{suffix}\n")
        md.append('| dataset | arm | n | ' + ' | '.join(cols)
                  + ' | Δβ vs main (wins) | Δα vs main (wins) |')
        md.append('|' + '---|' * (5 + len(cols)))
        for (ds, arm), g in df.groupby(['dataset', 'arm'], sort=False):
            ref = df[(df.dataset == ds) & (df.config_hash == ref_hash[ds])]
            is_main = bool(len(g)) and g.config_hash.iloc[0] == ref_hash[ds]
            nd = {c: (1 if 'epoch' in c else 3) for c in cols}
            if is_main or ref.empty:
                cmp_b = cmp_a = 'main' if is_main else '-'
            else:
                cmp_b, cmp_a = paired(g, ref, 'beta_sr_cos2'), paired(g, ref, 'alpha_sr_cos2')
            md.append(f"| {ds} | {arm}{' (main)' if is_main else ''} | {len(g)} | "
                      + ' | '.join(fmt_range(g[c], nd[c]) for c in cols)
                      + f" | {cmp_b} | {cmp_a} |")
            for c in cols:
                rows.append(dict(note=name, seeds=suffix or '_5seeds', dataset=ds, arm=arm,
                                 is_main=is_main, metric=c, n=len(g), median=med(g[c]),
                                 min=g[c].min(), max=g[c].max()))
        md.append('')
    header = ("# Research-note comparisons\n\n"
              "Median [min, max] over seeds. Δ = median over seeds of (arm − main) on the same "
              "data; wins = seeds where the arm beats the main configuration. Generated by "
              f"scripts/make_paper_tables.py from outputs/results/A*{suffix}/results.csv.\n")
    (TAB / f'ablations{suffix}.md').write_text(header + '\n' + '\n'.join(md))
    pd.DataFrame(rows).to_csv(TAB / f'ablations{suffix}.csv', index=False)


def tuning_tables(macros):
    """Summary of the rank-2 hyperparameter search (tuning seeds 101-110)."""
    md = ["# Rank-2 hyperparameter search\n",
          "Tuning seeds 101-110 (the evaluation seeds 1-20 were not used). Score = median over "
          "seeds of the mean of the alpha- and beta-subspace fractions captured. Generated by "
          "scripts/make_paper_tables.py from outputs/results/tune_rank2_*/results.csv.\n"]
    for name, what, chosen in TUNING:
        df = load(name)
        if df is None:
            continue
        df = df.assign(score=(df.alpha_sr_cos2 + df.beta_sr_cos2) / 2)
        md += [f"## {name}: {what}\n", "| arm | score | alpha | beta | alpha min | beta min |",
               "|---|---|---|---|---|---|"]
        g = df.groupby('arm', sort=False)
        tab = pd.DataFrame({'score': g.score.median(), 'alpha': g.alpha_sr_cos2.median(),
                            'beta': g.beta_sr_cos2.median(), 'amin': g.alpha_sr_cos2.min(),
                            'bmin': g.beta_sr_cos2.min()}).sort_values('score', ascending=False)
        for arm, r in tab.iterrows():
            mark = ' **(selected)**' if arm == chosen else ''
            md.append(f"| {arm}{mark} | {r.score:.3f} | {r.alpha:.3f} | {r.beta:.3f} | "
                      f"{r.amin:.3f} | {r.bmin:.3f} |")
        md.append('')
        if chosen in tab.index:
            stage = {'s0': 'Start', 's1': 'One', 's1b': 'OneB', 's2': 'Two', 's2b': 'TwoB',
                     's3': 'Three'}[name.split('_')[2]]
            macros[f'MiTune{stage}Score'] = f"{tab.loc[chosen, 'score']:.3f}"
    diag = load('tune_rank2_diag_oracle_init')
    if diag is not None:
        md += ["## Diagnostic on the tuning seeds: stage-2 configuration started from the true subspaces\n",
               f"alpha {fmt_range(diag.alpha_sr_cos2)}, beta {fmt_range(diag.beta_sr_cos2)} "
               "(inadmissible reference; separates warm-start from learning error).\n"]
    ev = {k: load(k) for k in ('nonlinear_rank2', 'nonlinear_rank2_untuned', 'nonlinear_rank2_oracle_init')}
    if all(v is not None for v in ev.values()):
        tuned = ev['nonlinear_rank2']
        md += ["## Held-out evaluation, seeds 1-20\n", "| run | alpha | beta |", "|---|---|---|"]
        for k, lab in (('nonlinear_rank2', 'tuned score ratio'), ('nonlinear_rank2_untuned', 'untuned score ratio'),
                       ('nonlinear_rank2_oracle_init', 'tuned, oracle warm start (reference)')):
            md.append(f"| {lab} | {fmt_range(ev[k].alpha_sr_cos2)} | {fmt_range(ev[k].beta_sr_cos2)} |")
        for m, lab in (('sir_save', 'SIR-SAVE hybrid (warm start)'), ('sir_plus_save', 'SIR+SAVE'),
                       ('save', 'SAVE'), ('sir', 'SIR'), ('lasso', 'LASSO (one direction)')):
            md.append(f"| {lab} | {fmt_range(tuned[f'alpha_{m}_cos2'])} | {fmt_range(tuned[f'beta_{m}_cos2'])} |")
        u = ev['nonlinear_rank2_untuned'].set_index('seed')
        t = tuned.set_index('seed')
        for d in ('alpha', 'beta'):
            diff = t[f'{d}_sr_cos2'] - u[f'{d}_sr_cos2']
            md.append(f"\nTuned minus untuned, {d}: median {diff.median():+.3f}, tuned better on "
                      f"{int((diff > 0).sum())}/{len(diff)} seeds.")
    (TAB / 'tuning_rank2.md').write_text('\n'.join(md) + '\n')


def replication_check():
    pairs = [
        ('linear_rank1', 'sr_nn_linear_stable.csv',
         lambda d: d[d['hidden_A'] == '(8,)'], 'beta_final_cos2', 'alpha_final_cos2'),
        ('nonlinear_rank1', 'sr_nn_nonlinear_rank1_stable.csv',
         lambda d: d[d['init_mode'] == 'save'], 'beta_sr_cos2', 'alpha_sr_cos2'),
    ]
    lines = ["# Replication check: package pipeline vs original stable scripts\n",
             "Original: outputs/results/legacy (Sep 2026, Aries GPU, unseeded TensorFlow).",
             "Package: outputs/results/<dataset>/results.csv (this repository, seeded, seeds 1-20;",
             "the 'seeds 1-5' rows use the first five of them).",
             "The original scripts did not seed TensorFlow or the mini-batch order, so",
             "per-seed values are not expected to match; data, warm starts and baselines",
             "are deterministic and should match exactly.\n",
             "| dataset | quantity | original | rerun |", "|---|---|---|---|"]
    for ds, legacy_csv, sel, bcol, acol in pairs:
        new = load(ds)
        old_path = RES / 'legacy' / legacy_csv
        if new is None or not old_path.exists():
            continue
        old = sel(pd.read_csv(old_path))
        first5 = new[new.seed <= 5]
        lines.append(f"| {ds} | SR cos2 beta, seeds 1-5 | {fmt_range(old[bcol])} | {fmt_range(first5['beta_sr_cos2'])} |")
        lines.append(f"| {ds} | SR cos2 alpha, seeds 1-5 | {fmt_range(old[acol])} | {fmt_range(first5['alpha_sr_cos2'])} |")
        lines.append(f"| {ds} | SR cos2 beta, seeds 1-{len(new)} | - | {fmt_range(new['beta_sr_cos2'])} |")
        lines.append(f"| {ds} | SR cos2 alpha, seeds 1-{len(new)} | - | {fmt_range(new['alpha_sr_cos2'])} |")
        for col in ('beta_init_cos2', 'alpha_init_cos2'):
            if col in old:
                lines.append(f"| {ds} | {col}, seeds 1-5 | {fmt_range(old[col])} | "
                             f"{fmt_range(first5[col])} |")
    rerun_dir = RES / 'exploration'
    for ds, legacy_csv, sel, bcol, acol in pairs:
        path = rerun_dir / legacy_csv
        if path.exists():
            d = sel(pd.read_csv(path))
            lines.append(f"| {ds} | original script rerun here, beta | - | {fmt_range(d[bcol])} |")
            lines.append(f"| {ds} | original script rerun here, alpha | - | {fmt_range(d[acol])} |")
    (TAB / 'replication_check.md').write_text('\n'.join(lines) + '\n')


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    macros, report = {}, []
    main_tables(macros, report)
    ablation_macros(macros)
    tuning_tables(macros)
    lines = ['% Generated by scripts/make_paper_tables.py -- do not edit by hand.',
             '% Sources: outputs/results/{linear_rank1,nonlinear_rank1,A03_initialization}/results.csv']
    lines += [rf'\newcommand{{\{k}}}{{{v}}}' for k, v in sorted(macros.items())]
    (TAB / 'paper_numbers.tex').write_text('\n'.join(lines) + '\n')
    ablation_tables()
    replication_check()
    print('Success criteria (configs/default.yaml: evaluation):')
    print('\n'.join(report))
    print(f'wrote {TAB.relative_to(REPO)}/: paper_numbers.tex, tab_*_seeds.tex, '
          'ablations.{md,csv}, replication_check.md')


if __name__ == '__main__':
    main()
