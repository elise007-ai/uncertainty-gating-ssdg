"""Revision tables built from the independent audit (window_bounds.csv) and the logged student histories.

argv[1] window_bounds.csv (audit_windows_indep.py), argv[2] RESULTS_THESIS/ch3_s46_d36 directory, argv[3] output dir.
Writes appD_windows.tex (five windows), appC_tau_ret.tex (tau sweep: Dice and retention floor),
appC_matched.tex (matched-iteration contrasts), appD_weights.tex (DAEP mean weight) and CSV copies.
Every range endpoint is a per-run conservative lower bound floored to one decimal."""
import csv, math, os, statistics, sys
from pathlib import Path

wb, res, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
order = [('prostate', 'Prostate'), ('fundus', 'Fundus'), ('MNMS', 'M\\&Ms'), ('BUSI', 'BUSI')]
rows = list(csv.DictReader(open(wb)))


def floor1(x):
    return math.floor(10 * x) / 10


def sel(**kw):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def write(name, lines):
    (out / name).write_text('\n'.join(lines) + '\n', encoding='utf8')


# D2: windows
wins = ['first20', 'start_to_s', 'whole', 'after20_to_s', 'last80']
lines, csvrows = [], []
for ds, nm in order:
    cells = []
    for w in wins:
        v = [float(r['lower_bound_pct']) for r in sel(stage='v19A', gate='fixmatch', dataset=ds, window=w)]
        assert len(v) == 3
        cells.append(f'{floor1(min(v)):.1f}--{floor1(max(v)):.1f}')
        csvrows.append(dict(benchmark=nm.replace('\\', ''), window=w, floor_min=floor1(min(v)), floor_max=floor1(max(v))))
    lines.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
write('appD_windows.tex', lines)
with open(out / 'appD_windows.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(csvrows[0])); w.writeheader(); w.writerows(csvrows)

# DAEP continuous weight, final 80%
lines = []
for ds, nm in order:
    v = [float(r['mean_weight']) for r in sel(stage='v19A', gate='daep', dataset=ds, window='last80')]
    f20 = [float(r['rejected_pct']) for r in sel(stage='v19A', gate='fixmatch', dataset=ds, window='first20')]
    assert len(v) == 3 and len(f20) == 3
    lines.append(f'{nm} & {min(v):.4f}--{max(v):.4f} & {min(f20):.1f}--{max(f20):.1f} \\\\')
write('appD_weights.tex', lines)

# tau sweep: Dice at validation checkpoint (from runs.csv) and final-80% floor (seed 1337)
runs = list(csv.DictReader(open(res / 'runs.csv')))
lines = []
for ds, nm in order:
    dice, lb = [], []
    for tau in ('0.7', '0.8', '0.95'):
        r = [x for x in rows if x['gate'] == 'fixmatch' and x['dataset'] == ds and x['window'] == 'last80'
             and x['seed'] == '1337' and float(x['tau']) == float(tau) and x['stage'] in ('v19A', 'v19C')]
        assert len(r) == 1, (ds, tau, len(r))
        lb.append(floor1(float(r[0]['lower_bound_pct'])))
        j = [x for x in runs if x['job'] == r[0]['job']]
        assert len(j) == 1
        dice.append(float(j[0]['at_val']))
    lines.append(f'{nm} & ' + ' & '.join(f'{d:.2f}' for d in dice) + ' & '
                 + ' & '.join(f'{v:.1f}' for v in lb) + ' \\\\')
write('appC_tau_ret.tex', lines)

# matched iteration contrasts, DAEP minus threshold, stage A
A = [r for r in runs if r['stage'] == 'A']
hist = {}
for r in csv.DictReader(open(res / 'history.csv')):
    hist.setdefault(r['job'], {})[int(r['iteration'])] = float(r['test'])
by = {(r['dataset'], r['gate'], int(r['seed'])): r for r in A}
lines = []
for ds, nm in order:
    own, at_d, at_t, end = [], [], [], []
    for s in (42, 1337, 2024):
        D, Tr = by[(ds, 'daep', s)], by[(ds, 'threshold', s)]
        hd, ht = hist[D['job']], hist[Tr['job']]
        i_d, i_t = int(D['val_it']), int(Tr['val_it'])
        own.append(float(D['at_val']) - float(Tr['at_val']))
        at_d.append(hd[i_d] - ht[i_d]); at_t.append(hd[i_t] - ht[i_t])
        last = max(hd); assert last == max(ht); end.append(hd[last] - ht[last])
    fmt = lambda v: ('$+$' if statistics.mean(v) >= 0 else '$-$') + f'{abs(statistics.mean(v)):.2f}'
    lines.append(f'{nm} & {fmt(own)} & {fmt(at_d)} & {fmt(at_t)} & {fmt(end)} \\\\')
write('appC_matched.tex', lines)
print(open(out / 'appD_windows.tex').read(), open(out / 'appD_weights.tex').read(),
      open(out / 'appC_tau_ret.tex').read(), open(out / 'appC_matched.tex').read(), sep='\n')
