"""Matched-iteration DAEP minus threshold from the logged student test histories (RESULTS_THESIS history.csv)
and the validation-chosen iterations (runs.csv). Descriptive and retrospective. argv[1] = RESULTS_THESIS dir."""
import csv, os, statistics, sys
d = sys.argv[1]
runs = [r for r in csv.DictReader(open(os.path.join(d, 'runs.csv'))) if r['stage'] == 'A']
hist = {}
for r in csv.DictReader(open(os.path.join(d, 'history.csv'))):
    hist.setdefault(r['job'], {})[int(r['iteration'])] = float(r['test'])
by = {(r['dataset'], r['gate'], int(r['seed'])): r for r in runs}
for ds in ('prostate', 'fundus', 'MNMS', 'BUSI'):
    own, at_d, at_t, end = [], [], [], []
    for s in (42, 1337, 2024):
        D, Tr = by[(ds, 'daep', s)], by[(ds, 'threshold', s)]
        hd, ht = hist[D['job']], hist[Tr['job']]
        id_, it_ = int(D['val_it']), int(Tr['val_it'])
        own.append(float(D['at_val']) - float(Tr['at_val']))
        at_d.append(hd[id_] - ht[id_]); at_t.append(hd[it_] - ht[it_])
        last = max(hd); end.append(hd[last] - ht[last])
    print(f'{ds:9s} own {statistics.mean(own):+.2f}  at DAEP {statistics.mean(at_d):+.2f}  '
          f'at threshold {statistics.mean(at_t):+.2f}  end {statistics.mean(end):+.2f}')
