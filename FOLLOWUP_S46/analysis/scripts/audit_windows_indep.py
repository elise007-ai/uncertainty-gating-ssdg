"""Independent recomputation of the error-retention windows from the archived [accept] lines.

Reads only log.txt and run_config.json from the two follow-up archives (argv[1], argv[2]) and the selected
iterations from RESULTS_THESIS/ch3_s46_d36/runs.csv (argv[3]). Writes window_bounds.csv to argv[4].
Bound per run: E0 = sum n*a0*(1-q1), R1 = sum n*(1-a0), LB = E0/(E0+R1), a0 = max(a-5e-5, 0), q1 = min(q+5e-5, 1).
A window with a = 0 (prec 'nan') contributes no accepted errors. Counts are summed before division."""
import csv, io, json, math, os, re, sys, zipfile

LINE = re.compile(r'\[accept\] iter (\d+): (.+)')
CELL = re.compile(r'd(\d+):share=([0-9.]+),prec=([0-9.]+|nan),px=(\d+)')


def runs(paths):
    if os.path.isdir(paths[0]):              # release v1.3: FOLLOWUP_S46/runs given twice or once
        for job in sorted(os.listdir(paths[0])):
            d = os.path.join(paths[0], job)
            cfg = json.load(open(os.path.join(d, 'run_config.json')))
            yield job, open(os.path.join(d, 'log.txt'), encoding='utf8').read(), cfg.get('args', cfg)
        return
    for path in paths:
        outer = zipfile.ZipFile(path)
        for name in outer.namelist():
            if not name.endswith('.zip'):
                continue
            inner = zipfile.ZipFile(io.BytesIO(outer.read(name)))
            for m in inner.namelist():
                if m.endswith('/log.txt') and '/v19' in m:
                    cfg = json.loads(inner.read(m[:-7] + 'run_config.json'))
                    yield m.split('/')[-2], inner.read(m).decode(), cfg.get('args', cfg)


def bound(rows, conservative=True):
    E = R = N = W = 0.0
    for it, g, a, q, n in rows:
        if conservative:
            a, q = max(a - 5e-5, 0.0), min(q + 5e-5, 1.0)
        E += n * a * (1 - q); R += n * (1 - a); N += n; W += n * a
    return E, R, N, W


sel = {r['job']: int(r['val_it']) for r in csv.DictReader(open(sys.argv[3]))}
out = []
for job, log, cfg in runs(sys.argv[1:3]):
    stage, ds, method = job.split('_')[:3]
    if method not in ('fixmatch', 'daep') or stage not in ('v19A', 'v19C'):
        continue
    T = int(cfg['max_iterations'])
    recs = []
    for it, body in LINE.findall(log):
        for g, a, q, n in CELL.findall(body):
            a = float(a)
            if q == 'nan':
                assert a == 0.0, job
                q = 1.0
            recs.append((int(it), int(g), a, float(q), int(n)))
    assert len(recs) == int(cfg['domain_num']) * T // 500, job
    s = sel.get(job)
    wins = {'first20': lambda it: it <= 0.2 * T, 'whole': lambda it: True, 'last80': lambda it: it > 0.2 * T,
            'start_to_s': lambda it: s is not None and it <= s,
            'after20_to_s': lambda it: s is not None and 0.2 * T < it <= s}
    for w, f in wins.items():
        rows = [r for r in recs if f(r[0])]
        if not rows:
            continue
        E0, R1, N, _ = bound(rows, True)
        E, R, _, W = bound(rows, False)
        out.append(dict(job=job, stage=stage, dataset=ds, gate=method, seed=cfg['seed'], tau=cfg.get('conf_thresh'),
                        T=T, selected=s, window=w, mean_weight=W / N, rejected_pct=100 * R / N,
                        errors_per_1000=1000 * E / N, rejected_per_1000=1000 * R / N,
                        lower_bound_pct=100 * E0 / (E0 + R1)))
cols = list(out[0])
with open(sys.argv[4], 'w', newline='') as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(out)


def floor1(x):
    return math.floor(x * 10) / 10


print('v19A threshold runs, lower bound floors by window (min-max over 3 runs):')
for ds in ('prostate', 'fundus', 'MNMS', 'BUSI'):
    cells = []
    for wname in ('first20', 'start_to_s', 'whole', 'after20_to_s', 'last80'):
        v = [r['lower_bound_pct'] for r in out if r['stage'] == 'v19A' and r['gate'] == 'fixmatch'
             and r['dataset'] == ds and r['window'] == wname]
        cells.append(f'{wname}={floor1(min(v)):.1f}-{floor1(max(v)):.1f}(n{len(v)})')
    print(' ', ds, ' '.join(cells))
print('selected fraction of budget, v19A threshold:',
      sorted(round(r['selected'] / r['T'] * 100, 1) for r in out
             if r['stage'] == 'v19A' and r['gate'] == 'fixmatch' and r['window'] == 'whole'))
print('first-20% rejected share, v19A threshold (%):',
      [round(r['rejected_pct'], 1) for r in out if r['stage'] == 'v19A' and r['gate'] == 'fixmatch' and r['window'] == 'first20'])
print('DAEP mean weight, final 80%:',
      round(min(r['mean_weight'] for r in out if r['gate'] == 'daep' and r['window'] == 'last80'), 4), '-',
      round(max(r['mean_weight'] for r in out if r['gate'] == 'daep' and r['window'] == 'last80'), 4),
      'n', sum(1 for r in out if r['gate'] == 'daep' and r['window'] == 'last80'))
print('v19C threshold sweep and v19A seed 1337, final 80% floors:')
for r in sorted(out, key=lambda r: (r['dataset'], float(r['tau']))):
    if r['window'] == 'last80' and r['gate'] == 'fixmatch' and r['seed'] == 1337 and r['stage'] in ('v19A', 'v19C'):
        print(f"  {r['dataset']:9s} tau={r['tau']} {r['stage']} LB={floor1(r['lower_bound_pct']):.1f} acc={100-r['rejected_pct']:.2f}")
