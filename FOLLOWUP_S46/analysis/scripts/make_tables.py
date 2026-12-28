"""Write the manuscript's data tables (LaTeX bodies + editable CSV) from the verified CSVs.

Usage: python -I -B make_tables.py <build_dir> <out_dir>
  build_dir: working copy of the handoff CSVs (already checked by verify_independent.py)
  out_dir:   PAPER_ch3_erx/tex/tables  (LaTeX)  and  <out_dir>/../../appendix_tables (CSV)
No number in a table is typed by hand.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

B = Path(sys.argv[1]); O = Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
CSV = O.parent.parent / 'appendix_tables'; CSV.mkdir(exist_ok=True)
NAME = {'prostate': 'Prostate', 'fundus': 'Fundus', 'MNMS': 'M\\&Ms', 'BUSI': 'BUSI'}
PLAIN = {'prostate': 'Prostate', 'fundus': 'Fundus', 'MNMS': 'M&Ms', 'BUSI': 'BUSI'}
ORDER = ['prostate', 'fundus', 'MNMS', 'BUSI']
SEEDS = [42, 1337, 2024]


def sgn(x, d=2):
    s = f'{x:+.{d}f}'
    return s.replace('-', '$-$').replace('+', '$+$') if s.strip('+-0.') else s.replace('-', '').replace('+', '')


def num(x, d=2):
    return f'{x:.{d}f}'.replace('-', '$-$')


def pv(x):
    if x < .001:
        return '$<$.001'
    if .049 < x < .051:
        return f'{x:.5f}'.lstrip('0')
    return f'{x:.3f}'.lstrip('0')


def ci(lo, hi, d=2):
    def f(v):
        if abs(v) < .005:
            return f'{v:+.4f}'.replace('-', '$-$').replace('+', '$+$')
        return num(v, d)
    return f'[{f(lo)}, {f(hi)}]'


def write(name, body):
    (O / f'{name}.tex').write_text(body + '\n', encoding='utf-8')


reg = pd.read_csv(B / 'registered_24.csv')
runs = pd.read_csv(B / 'd36_runs.csv')
main = pd.read_csv(B / 'main_table.csv')

# ---------- Table 2: primary comparison ----------
rows = []
for _, r in main.iterrows():
    nm = r.benchmark.replace('&', '\\&')
    rows.append(f'{nm} & {r["T0.80_mean"]:.2f} $\\pm$ {r["T0.80_std"]:.2f} & {r.daep_mean:.2f} $\\pm$ {r.daep_std:.2f} & '
                f'{sgn(r.delta)} & {ci(r.lo95, r.hi95)} & {ci(r.lo90, r.hi90)} & {pv(r.p)} & {pv(r.holm)} & {pv(r.p_tost)} \\\\')
write('tab2_primary', '\n'.join(rows))
main.to_csv(CSV / 'table2_primary.csv', index=False, float_format='%.6g')

# ---------- Appendix C: 24 registered rows grouped by reading ----------
RULES = [('selected', 'Source-validation checkpoint (primary reading)'),
         ('final', 'Final iteration (secondary reading)'),
         ('swad_class_log', 'Final fixed-window weight average (secondary reading)')]
CONTR = [('daep-T0.80', 'DAEP $-$ threshold'), ('oracle-T0.80', 'Oracle $-$ threshold'),
         ('ungated-T0.80', 'No gate $-$ threshold')]
lines = []; csvrows = []
for rule, title in RULES:
    lines.append(f'\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\[1pt]')
    for c, cname in CONTR:
        g = reg[(reg.rule == rule) & (reg.contrast == c)].set_index('dataset')
        for ds in ORDER:
            if ds not in g.index:
                continue
            v = g.loc[ds]
            k = int(sum(v[f'seed{s}'] > 0 for s in SEEDS))
            met = 'Yes' if v.registered_rule_met else 'No'
            lines.append(f'{cname} & {NAME[ds]} & {sgn(v.delta)} & {ci(v.lo95, v.hi95)} & {k} & {pv(v.p)} & '
                         f'{pv(v.holm)} & {pv(v.p_tost)} & {v.mde_approx:.2f} & {met} \\\\')
            csvrows.append(dict(reading=rule, contrast=c, benchmark=PLAIN[ds], pair_42=v.seed42, pair_1337=v.seed1337,
                                pair_2024=v.seed2024, delta=v.delta, lo95=v.lo95, hi95=v.hi95, lo90=v.lo90, hi90=v.hi90,
                                positive_pairs=k, p=v.p, p_sign=v.p_sign, holm=v.holm, p_tost=v.p_tost,
                                mde_approx=v.mde_approx, registered_rule_met=v.registered_rule_met,
                                equivalent=v.equivalent))
    if rule != 'swad_class_log':
        lines.append('\\midrule')
write('appC_registered', '\n'.join(lines))
pd.DataFrame(csvrows).to_csv(CSV / 'appendixC_registered_24.csv', index=False, float_format='%.6g')

# ---------- Appendix C: per-pair differences at the primary reading ----------
lines = []
for c, cname in CONTR:
    g = reg[(reg.rule == 'selected') & (reg.contrast == c)].set_index('dataset')
    for ds in ORDER:
        if ds in g.index:
            v = g.loc[ds]
            lines.append(f'{cname} & {NAME[ds]} & {sgn(v.seed42)} & {sgn(v.seed1337)} & {sgn(v.seed2024)} & '
                         f'{ci(v.lo90, v.hi90)} \\\\')
write('appC_pairs', '\n'.join(lines))

# ---------- Appendix C: exploratory oracle minus no gate ----------
A = runs[runs.arm.isin(['A', 'B'])]
lines = []; cr = []
for rule, title in RULES:
    for ds in ['prostate', 'fundus']:
        g = A[A.dataset == ds]
        x = g[g['mode'] == 'oracle'].set_index('seed').loc[SEEDS, rule].values
        y = g[g['mode'] == 'ungated'].set_index('seed').loc[SEEDS, rule].values
        d = x - y; m = d.mean(); se = d.std(ddof=1) / np.sqrt(3); tq = stats.t.ppf(.975, 2)
        p = 2 * stats.t.sf(abs(m / se), 2)
        short = {'selected': 'Source validation', 'final': 'Final iteration', 'swad_class_log': 'Weight average'}[rule]
        lines.append(f'{short} & {NAME[ds]} & {sgn(m)} & {ci(m - tq * se, m + tq * se)} & {int((d > 0).sum())} & {pv(p)} \\\\')
        cr.append(dict(reading=rule, benchmark=PLAIN[ds], delta=m, lo95=m - tq * se, hi95=m + tq * se, p=p,
                       positive_pairs=int((d > 0).sum())))
write('appC_oracle_ungated', '\n'.join(lines))
pd.DataFrame(cr).to_csv(CSV / 'appendixC_exploratory_oracle_minus_nogate.csv', index=False, float_format='%.6g')

# ---------- Appendix C: checkpoint timing ----------
lines = []
MODE = [('daep', 'DAEP'), ('T0.80', 'Threshold'), ('oracle', 'Oracle'), ('ungated', 'No gate')]
ITERS = {'prostate': '60,000', 'fundus': '30,000', 'MNMS': '60,000', 'BUSI': '30,000'}
for ds in ORDER:
    for m, mn in MODE:
        g = A[(A.dataset == ds) & (A['mode'] == m)]
        if not len(g):
            continue
        it = g.set_index('seed').loc[SEEDS, 'iteration'].values
        lines.append(f'{NAME[ds]} & {mn} & {ITERS[ds]} & ' + ' / '.join(f'{i:,}' for i in it) +
                     f' & {it.mean():,.0f} & {g.gap.mean():.2f} \\\\')
write('appC_timing', '\n'.join(lines))

# ---------- Appendix D: 12-run audit ----------
op = pd.read_csv(B / 'operating_point.csv')
lines = []
for ds in ORDER:
    for _, v in op[op.dataset == ds].sort_values('seed', key=lambda s: s.map({42: 0, 1337: 1, 2024: 2})).iterrows():
        lb = np.floor(10 * v.lower_bound_pct) / 10
        lines.append(f'{NAME[ds]} & {v.seed} & {v.coverage_pct:.3f} & {v.correct_among_accepted_pct:.3f} & '
                     f'{v.errors_accepted_per_1000_eligible:.2f} & {v.all_rejected_per_1000_eligible:.2f} & '
                     f'{lb:.1f} & {100 - lb:.1f} \\\\')
write('appD_audit', '\n'.join(lines))
op.to_csv(CSV / 'appendixD_audit_12_runs.csv', index=False, float_format='%.6g')

# Appendix D windows (five windows) are written by make_tables_rev.py from window_bounds.csv.

# ---------- Appendix D: teacher diagnostic (transcribed) ----------

# ---------- Single-seed sensitivity (seed 1337) ----------
lines = []
c = runs[runs.seed == 1337]
for ds in ORDER:
    vals = []
    for tau, arm, mode in [('0.70', 'C', 'T0.70'), ('0.80', 'A', 'T0.80'), ('0.95', 'C', 'T0.95')]:
        v = c[(c.dataset == ds) & (c.arm == arm) & (c['mode'] == mode)].selected
        assert len(v) == 1, (ds, tau)
        vals.append(f'{v.iloc[0]:.2f}')
    lines.append(f'{NAME[ds]} & ' + ' & '.join(vals) + ' \\\\')
write('appC_tau', '\n'.join(lines))
print('tables written to', O)
