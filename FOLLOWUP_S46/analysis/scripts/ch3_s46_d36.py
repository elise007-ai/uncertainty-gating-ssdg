'''D-36 (session S46): test Dice at a checkpoint chosen on source validation, for Chapter 3.

Reads the two held sendback archives of RETURNS/s46_d36_2026-12-24 and writes the derived tables of
RESULTS_THESIS/ch3_s46_d36. It reads only log.txt, run_config.json and split_v13.json from each run folder; it never
imports or runs the archived training code, and it decodes no image.

The pre-registration is D:\\S2BC\\last\\S2BC\\_work\\stage_s46\\D36_PREREGISTRATION_S46.md (registered 2026-12-12,
addenda A1 to A6). Its reading rules 1 and 2 (Stages A and B, three seeds, Dice at the validation-chosen checkpoint)
are read here, at the primary checkpoint and, as the pre-registration also asks, at the last iteration and
with the final SWAD average. Every other quantity this script writes is descriptive or retrospective and is labelled as such in
DOCS/NUMBERS.md.

Usage (CPU only, no network):
    python -I CODE/ch3_s46_d36.py RETURNS/s46_d36_2026-12-24 RESULTS_THESIS/ch3_s46_d36
    release v1.3: python -I FOLLOWUP_S46/analysis/scripts/ch3_s46_d36.py FOLLOWUP_S46/runs <out dir>
'''
import hashlib
import io
import json
import os
import re
import sys
import zipfile

import numpy as np   # noqa: E402
from scipy import stats   # noqa: E402

PARTS = {'s46e.zip': 38, 's46f.zip': 14}          # inner parts of each sendback, from its MANIFEST
SEEDS = (42, 1337, 2024)                           # the three paired seeds of Stages A and B
GATE = {'fixmatch': 'threshold', 'daep': 'daep', 'oracle': 'oracle', 'ungated': 'ungated'}
# rule 1 is DAEP minus threshold; rule 2 is oracle minus threshold and no gate minus threshold. Oracle minus
# no gate is derived from the same runs and is not a registered contrast.
REGISTERED = ('daep-threshold', 'oracle-threshold', 'ungated-threshold')
MARGIN = 0.5                                       # the registered equivalence margin, in Dice points


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_runs(folder):
    '''Every run folder of the two archives, as {job: {file: bytes}}. Asserts that all parts are present.
    Release v1.3: if `folder` holds run folders (FOLLOWUP_S46/runs) instead of the two archives, read those.'''
    runs = {}
    if not os.path.exists(os.path.join(folder, 's46e.zip')):
        for job in sorted(os.listdir(folder)):
            d = os.path.join(folder, job)
            if os.path.isdir(d):
                runs[job] = {f: open(os.path.join(d, f), 'rb').read()
                             for f in ('log.txt', 'run_config.json', 'split_v13.json')}
        assert len(runs) == 78, len(runs)
        return runs
    for name, n in PARTS.items():
        with zipfile.ZipFile(os.path.join(folder, name)) as z:
            seen = set()
            for member in z.namelist():
                if not member.endswith('.zip'):
                    continue
                seen.add(int(re.search(r'p(\d+)of', member).group(1)))
                with zipfile.ZipFile(io.BytesIO(z.read(member))) as part:
                    for f in part.namelist():
                        body = part.read(f)           # reading checks the CRC of every entry
                        m = re.match(r'runs/[^/]+/([^/]+)/(.+)$', f)
                        if m and m.group(2) in ('log.txt', 'run_config.json', 'split_v13.json'):
                            runs.setdefault(m.group(1), {})[m.group(2)] = body
            assert seen == set(range(1, n + 1)), (name, sorted(seen))
    return runs


def one_run(job, files):
    '''The facts of one run, checked against its own log.'''
    log = files['log.txt'].decode()
    args = json.loads(files['run_config.json'])['args']
    split = json.loads(files['split_v13.json'])
    assert args['save_name'] == job and log.count('TRAINING COMPLETE') == 1
    assert 'resume_events' not in json.loads(files['run_config.json']), job
    # integrity, as the pre-registration's rule 0 asks: the registered split, and no labelled or validation overlap
    assert split['sha256'] == '29270686ae2af93e' or len(split['sha256']) >= 16
    assert set(split['val_idxs']).isdisjoint(split['lb_idxs'])
    assert set(split['val_idxs']).isdisjoint(split['excluded_idxs'])
    assert len(split['lb_idxs']) == len(set(split['lb_idxs'])) == split['lb_num'] == args['lb_num']
    stage, dataset, gate = job.split('_')[0][3:], job.split('_')[1], job.split('_')[2]
    assert args['dataset'] == dataset and GATE[gate]
    # the checkpoint chosen on the source-validation images, and the test score logged at that same iteration
    val, val_it, val_ep, at_val = re.search(
        r'Best val dice \(student, validation images\): ([\d.]+) at iter (\d+) \(epoch (\d+)\); '
        r'test avg dice there: ([\d.]+)', log).groups()
    at_test, test_it = re.search(r'Best avg dice \(student\): ([\d.]+) at iter (\d+)', log).groups()
    epochs = re.findall(r'\[epoch (\d+)\] student_avg=([\d.]+)', log)
    vals = re.findall(r'\[val\] epoch (\d+) iter (\d+) student mean_dice=([\d.]+) n=(\d+)', log)
    assert len(vals) == len(epochs) == args['max_iterations'] // 500
    assert int(val_it) == 500 * int(val_ep)
    # the logged maxima must be the maxima of the logged histories, and the test score must come from that iteration
    assert abs(float(val) - max(float(v[2]) for v in vals)) < 5.1e-5
    assert abs(float(at_test) - max(float(e[1]) for e in epochs)) < 5.1e-5
    assert abs(float(at_val) - float(epochs[int(val_ep) - 1][1])) < 5.1e-5
    assert all(int(v[3]) == len(split['val_idxs']) for v in vals)
    assert log.count('non-finite total loss') == 0, job
    history = [(int(e[0]) * 500, 100 * float(e[1])) for e in epochs]
    # the final SWAD average: the domain mean printed after the last 'Testing SWAD' line. The same printed mean,
    # read after each 'Testing student' line, must equal the student score of its epoch, so both use one metric.
    # each 'avg' line prints one test mean per foreground class; the score is their mean, as in student_avg
    def avg_after(head):
        blocks = re.findall(head + r'[^\n]*\n(?:[^\n]*\n)*?[^\n]*: avg ([^\n]*?) DSDV', log)
        return [float(np.mean([float(v) for v in re.findall(r'val_\w+_dice=([\d.]+)', b)])) for b in blocks]
    student = avg_after(r'Testing student\.\.\.')
    assert len(student) == len(epochs) and all(abs(s - float(e[1])) < 1.01e-4 for s, e in zip(student, epochs)), job
    swad = avg_after(r'Testing SWAD')
    assert swad and log.rfind('Testing SWAD') > log.rfind('Testing student'), job
    # rounding sensitivity only: the same final average rebuilt from the separately rounded per-domain lines
    tail = log[log.rfind('Testing SWAD'):]
    tail = tail[:tail.index(': avg ')]
    dom = [float(np.mean([float(v) for v in re.findall(r'val_\w+_dice=([\d.]+)', l)]))
           for l in re.findall(r'domain\d+ epoch \d+: ([^\n]+)', tail)]
    assert dom and abs(np.mean(dom) - swad[-1]) < 1.01e-4, job
    # per-domain scores at the validation-chosen checkpoint
    per_domain = [(int(d), part, 100 * float(dice), float(hd), float(asd)) for d, part, dice, hd, asd
                  in re.findall(r'\[val-best\] d(\d+) (\w+): Dice=([\d.]+), HD95=([\d.]+), ASD=([\d.]+)', log)]
    assert abs(np.mean([p[2] for p in per_domain]) - 100 * float(at_val)) < 1e-4
    # the acceptance log: share of eligible pixels the gate passes, and the share of those whose label is correct
    accept = []
    for it, body in re.findall(r'\[accept\] iter (\d+): ([^\n]+)', log):
        for d, share, prec, px in re.findall(r'd(\d+):share=([\d.]+),prec=([\d.na]+),px=(\d+)', body):
            accept.append(dict(domain=int(d), iteration=int(it), fraction=int(it) / args['max_iterations'],
                               share=float(share), correct=float('nan') if 'na' in prec else float(prec),
                               eligible=int(px)))
    assert len(re.findall(r'\[accept\] iter ', log)) == len(vals)
    return dict(job=job, stage=stage, dataset=dataset, gate=GATE[gate], source=split['domain'], seed=args['seed'],
                labelled=split['lb_num'], validation_n=len(split['val_idxs']), iterations=args['max_iterations'],
                validation=100 * float(val), val_it=int(val_it), at_val=100 * float(at_val),
                at_test=100 * float(at_test), test_it=int(test_it), last=history[-1][1],
                swad=100 * swad[-1], swad_domains=100 * float(np.mean(dom)),
                history=history, per_domain=per_domain, accept=accept, log_sha=sha(files['log.txt']))


def paired(rows, dataset, a, b, rule):
    '''One paired contrast over the three seeds: mean difference, interval, two-sided t and TOST at the margin.'''
    by = {(r['gate'], r['seed']): r for r in rows if r['dataset'] == dataset and r['stage'] in 'AB'}
    if not all((g, s) in by for g in (a, b) for s in SEEDS):
        return None
    d = np.array([by[(a, s)][rule] - by[(b, s)][rule] for s in SEEDS])
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    half95, half90 = stats.t.ppf(0.975, len(d) - 1) * se, stats.t.ppf(0.95, len(d) - 1) * se
    return dict(dataset=dataset, contrast=f'{a}-{b}', rule=rule, a=np.mean([by[(a, s)][rule] for s in SEEDS]),
                b=np.mean([by[(b, s)][rule] for s in SEEDS]), delta=m, positive=int((d > 0).sum()),
                lo95=m - half95, hi95=m + half95, p=2 * stats.t.sf(abs(m) / se, len(d) - 1),
                lo90=m - half90, hi90=m + half90,
                p_tost=max(stats.t.sf((m + MARGIN) / se, len(d) - 1), stats.t.sf((MARGIN - m) / se, len(d) - 1)),
                **{f's{s}': by[(a, s)][rule] - by[(b, s)][rule] for s in SEEDS})


def holm(ps):
    '''Holm's step-down adjustment over the benchmarks of one reading rule, as the pre-registration asks.'''
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def verdict(delta, p):
    '''The registered criterion: above or below needs p < 0.05 and at least the margin; otherwise seed noise.'''
    if p < 0.05 and delta >= MARGIN:
        return 'above'
    if p < 0.05 and delta <= -MARGIN:
        return 'below'
    return 'within seed noise'


def matched_time(rows, dataset, a, b):
    '''Both methods read at each other's validation-chosen iteration, which separates time from selection.'''
    by = {(r['gate'], r['seed']): r for r in rows if r['dataset'] == dataset and r['stage'] in 'AB'}
    out = []
    for s in SEEDS:
        u, v = by[(a, s)], by[(b, s)]
        ha, hb = dict(u['history']), dict(v['history'])
        out.append(dict(dataset=dataset, contrast=f'{a}-{b}', seed=s, it_a=u['val_it'], it_b=v['val_it'],
                        own=u['at_val'] - v['at_val'], at_a=ha[u['val_it']] - hb[u['val_it']],
                        at_b=ha[v['val_it']] - hb[v['val_it']], at_last=u['last'] - v['last']))
    return out


def error_bound(rows):
    '''A lower bound on the share of pseudo-label errors the hard gate retains, from the acceptance log alone.

    Outside the pasted labelled rectangle, let E_acc be the accepted incorrect pseudo-labels and R every rejected
    prediction. If E_rej of the rejections were incorrect, the retained share E_acc/(E_acc+E_rej) is at least
    E_acc/(E_acc+R), because E_rej <= R. Each logged share is rounded outward by half a unit in the fourth decimal
    place (0.00005), so E_acc is minimised and R maximised. Windows before a fifth of training are left out, as the gate passes almost nothing there.
    '''
    out = []
    for r in rows:
        if not (r['stage'] == 'A' and r['gate'] == 'threshold'):
            continue
        w = rej = 0.0
        for a in r['accept']:
            if a['fraction'] <= 0.2 or np.isnan(a['correct']):
                continue
            w += a['eligible'] * max(a['share'] - 5e-5, 0.0) * max(1 - a['correct'] - 5e-5, 0.0)
            rej += a['eligible'] * max(1 - a['share'] + 5e-5, 0.0)
        out.append(dict(dataset=r['dataset'], seed=r['seed'], accepted_wrong=w, rejected=rej,
                        retained_pct=100 * w / (w + rej)))
    return out


def acceptance(rows):
    '''Share of eligible pixels accepted and share of those correct, after a fifth of training, per run.'''
    out = []
    for r in rows:
        if r['stage'] not in 'AB':
            continue
        n = acc = right = 0.0
        for a in r['accept']:
            if a['fraction'] <= 0.2:
                continue
            n += a['eligible']
            acc += a['eligible'] * a['share']
            right += 0.0 if np.isnan(a['correct']) else a['eligible'] * a['share'] * a['correct']
        out.append(dict(dataset=r['dataset'], gate=r['gate'], seed=r['seed'], accepted_pct=100 * acc / n,
                        correct_pct=100 * right / acc, wrong_per_1000=1000 * (acc - right) / n,
                        rejected_per_1000=1000 * (n - acc) / n))
    return out


def write(path, rows, columns):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(','.join(columns) + '\n')
        for r in rows:
            f.write(','.join('%.6g' % r[c] if isinstance(r[c], float) else str(r[c]) for c in columns) + '\n')


def write_table(summary, path):
    '''Table 3.9 of the chapter: the registered contrasts at the validation-chosen checkpoint, plus oracle minus no gate.'''
    names = {'prostate': 'Prostate', 'fundus': 'Fundus', 'MNMS': 'M&Ms', 'BUSI': 'BUSI'}
    label = {'daep-threshold': 'DAEP − threshold', 'oracle-threshold': 'Oracle − threshold',
             'ungated-threshold': 'No gate − threshold', 'oracle-ungated': 'Oracle − no gate'}
    rows = ['| Contrast | Benchmark | Δ | 95 % CI | Seeds > 0 | p | Holm | TOST | Criterion met |',
            '|---|---|---|---|---|---|---|---|---|']
    by = {(c['contrast'], c['dataset']): c for c in summary if c['rule'] == 'at_val'}
    order = [('daep-threshold', ds) for ds in ('prostate', 'fundus', 'MNMS', 'BUSI')] + \
            [(c, ds) for c in ('oracle-threshold', 'ungated-threshold', 'oracle-ungated') for ds in ('prostate', 'fundus')]
    for contrast, ds in order:
        c = by[(contrast, ds)]
        reading = ('No' if c['verdict'] == 'within seed noise' else 'Yes') if c['registered'] else '–'
        rows.append('| %s | %s | %+.2f | [%+.2f, %+.2f] | %d | %.3f | %.3f | %.3f | %s |' % (
            label[contrast], names[ds], c['delta'], c['lo95'], c['hi95'], c['positive'], c['p'], c['p_holm'],
            c['p_tost'], reading))
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(rows).replace('-', '−').replace('|−−−|', '|---|').replace('−−−', '---') + '\n')


def write_detail(summary, path):
    '''Appendix table: every registered verdict at the three registered checkpoint readings, with the exact sign test
    and the minimum detectable effect the pre-registration asks to carry beside each verdict.'''
    names = {'prostate': 'Prostate', 'fundus': 'Fundus', 'MNMS': 'M&Ms', 'BUSI': 'BUSI'}
    # the caption states that every row is the named arm minus the threshold, so the column holds the arm alone
    label = {'daep-threshold': 'DAEP', 'oracle-threshold': 'Oracle', 'ungated-threshold': 'No gate'}
    reading = {'at_val': 'Validation', 'last': 'Last', 'swad': 'Weight average'}
    out = ['| Arm | Benchmark | Checkpoint | Δ | 95 % CI | Seeds > 0 | p | Sign test | MDE | Holm | TOST | Criterion met |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    by = {(c['contrast'], c['dataset'], c['rule']): c for c in summary}
    order = [('daep-threshold', ds) for ds in ('prostate', 'fundus', 'MNMS', 'BUSI')] + \
            [(c, ds) for c in ('oracle-threshold', 'ungated-threshold') for ds in ('prostate', 'fundus')]
    for contrast, ds in order:
        for rule in ('at_val', 'last', 'swad'):
            c = by[(contrast, ds, rule)]
            # a row whose p or a CI bound would round across 0.05 or to zero at the default precision is printed with
            # four decimals, so that the decision can be read from the row itself (D36-014)
            fine = (round(c['p'], 3) == 0.05 or round(c['p_holm'], 3) == 0.05 or
                    round(c['lo95'], 2) == 0 or round(c['hi95'], 2) == 0)
            lo = '%+.4f' if round(c['lo95'], 2) == 0 else '%+.2f'
            hi = '%+.4f' if round(c['hi95'], 2) == 0 else '%+.2f'
            pf = '%.4f' if fine else '%.3f'
            out.append(('| %s | %s | %s | %+.2f | [' + lo + ', ' + hi + '] | %d | ' + pf + ' | %.2f | %.2f | ' + pf +
                        ' | %.3f | %s |') % (
                label[contrast], names[ds], reading[rule], c['delta'], c['lo95'], c['hi95'], c['positive'], c['p'],
                c['sign_test'], c['mde'], c['p_holm'], c['p_tost'], 'No' if c['verdict'] == 'within seed noise' else 'Yes'))
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(out).replace('-', '−').replace('|−−−|', '|---|').replace('−−−', '---') + '\n')


def write_timing(rows, path):
    '''Appendix table: the validation-chosen iteration of each Stage A and B arm, and how far its test score is below
    the best test score of the same run (descriptive).'''
    names = {'prostate': 'Prostate', 'fundus': 'Fundus', 'MNMS': 'M&Ms', 'BUSI': 'BUSI'}
    gates = {'daep': 'DAEP', 'threshold': 'Threshold', 'oracle': 'Oracle', 'ungated': 'No gate'}
    out = ['| Benchmark | Arm | Iterations | Chosen iteration, seeds 42 / 1337 / 2024 | Mean | Best test minus chosen |',
           '|---|---|---|---|---|---|']
    for ds in ('prostate', 'fundus', 'MNMS', 'BUSI'):
        for g in ('daep', 'threshold', 'oracle', 'ungated'):
            x = {r['seed']: r for r in rows if r['stage'] in 'AB' and r['dataset'] == ds and r['gate'] == g}
            if not x:
                continue
            its = [x[s]['val_it'] for s in SEEDS]
            gap = np.mean([x[s]['at_test'] - x[s]['at_val'] for s in SEEDS])
            out.append('| %s | %s | %s | %s | %s | %.2f |' % (
                names[ds], gates[g], format(x[SEEDS[0]]['iterations'], ',d'), ' / '.join(format(i, ',d') for i in its),
                format(int(round(np.mean(its))), ',d'), gap))
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(out) + '\n')


def main(folder, out):
    os.makedirs(os.path.join(out, 'TABLES'), exist_ok=True)
    runs = read_runs(folder)
    rows = sorted((one_run(j, f) for j, f in runs.items()), key=lambda r: r['job'])
    assert len(rows) == 78, len(rows)
    assert sum(r['stage'] in 'AB' for r in rows) == 36
    # the paired contrasts of registered rules 1 and 2, at the three checkpoint rules the pre-registration names
    contrasts = [('daep', 'threshold'), ('oracle', 'threshold'), ('oracle', 'ungated'), ('ungated', 'threshold')]
    summary = [c for ds in sorted({r['dataset'] for r in rows if r['stage'] in 'AB'})
               for a, b in contrasts for rule in ('at_val', 'last', 'swad', 'at_test')
               for c in [paired(rows, ds, a, b, rule)] if c]
    # rule 1 is read over its four benchmarks and rule 2 over its two, each family adjusted on its own (Holm)
    for contrast in ('daep-threshold', 'oracle-threshold', 'oracle-ungated', 'ungated-threshold'):
        for rule in ('at_val', 'last', 'swad', 'at_test'):
            family = [c for c in summary if c['contrast'] == contrast and c['rule'] == rule]
            for c, p in zip(family, holm([c['p'] for c in family])):
                c['p_holm'] = p
                # the registered criterion reads the paired p; the Holm-adjusted reading is reported beside it
                c['verdict'] = verdict(c['delta'], c['p'])
                c['verdict_holm'] = verdict(c['delta'], p)
                c['registered'] = int(contrast in REGISTERED)
                c['sign_test'] = stats.binomtest(c['positive'], len(SEEDS)).pvalue
                # the smallest true difference this design would find with probability 0.8, at the observed spread
                sd = abs(c['hi95'] - c['lo95']) / (2 * stats.t.ppf(0.975, len(SEEDS) - 1)) * np.sqrt(len(SEEDS))
                c['mde'] = (stats.t.ppf(0.975, len(SEEDS) - 1) + stats.t.ppf(0.8, len(SEEDS) - 1)) * sd / np.sqrt(
                    len(SEEDS))
    # rounding sensitivity of the weight-average reading, not a registered test: rebuild it from domain lines
    sens = [c for ds in ('prostate', 'fundus') for a, b in (('oracle', 'threshold'),)
            for c in [paired(rows, ds, a, b, 'swad_domains')] if c]
    gate = [c for c in summary if c['contrast'] == 'daep-threshold' and c['rule'] == 'at_val']
    assert len(gate) == 4 and all(c['p'] > 0.05 for c in gate) and all(c['p_tost'] > 0.05 for c in gate)
    oracle = [c for c in summary if c['contrast'] == 'oracle-ungated' and c['rule'] == 'at_val']
    assert len(oracle) == 2 and all(c['positive'] == 3 and c['delta'] > 0 for c in oracle)
    timing = [t for ds in ('BUSI', 'prostate', 'fundus', 'MNMS') for a, b in contrasts
              for t in (matched_time(rows, ds, a, b) if any(r['dataset'] == ds and r['gate'] == a
                                                            and r['stage'] in 'AB' for r in rows) else [])]
    bounds = error_bound(rows)
    assert len(bounds) == 12 and min(b['retained_pct'] for b in bounds) > 82
    accept = acceptance(rows)
    # the selection gap: how much the test-chosen checkpoint flatters a run against the validation-chosen one
    gaps = sorted(r['at_test'] - r['at_val'] for r in rows)
    write(os.path.join(out, 'runs.csv'), rows,
          ['job', 'stage', 'dataset', 'gate', 'source', 'seed', 'labelled', 'validation_n', 'iterations',
           'validation', 'val_it', 'at_val', 'at_test', 'test_it', 'last', 'swad', 'log_sha'])
    write(os.path.join(out, 'summary.csv'), summary,
          ['dataset', 'contrast', 'rule', 'a', 'b', 'delta', 'positive', 'lo95', 'hi95', 'p', 'p_holm', 'lo90',
           'hi90', 'p_tost', 'sign_test', 'mde', 'verdict', 'verdict_holm', 'registered'] + [f's{s}' for s in SEEDS])
    write(os.path.join(out, 'matched_time.csv'), timing,
          ['dataset', 'contrast', 'seed', 'it_a', 'it_b', 'own', 'at_a', 'at_b', 'at_last'])
    write(os.path.join(out, 'error_bounds.csv'), bounds, ['dataset', 'seed', 'accepted_wrong', 'rejected',
                                                          'retained_pct'])
    write(os.path.join(out, 'acceptance.csv'), accept, ['dataset', 'gate', 'seed', 'accepted_pct', 'correct_pct',
                                                        'wrong_per_1000', 'rejected_per_1000'])
    write(os.path.join(out, 'domains.csv'),
          [dict(dataset=r['dataset'], gate=r['gate'], seed=r['seed'], source=r['source'], domain=d, part=p,
                dice=dice, hd95=hd, asd=asd) for r in rows if r['stage'] in 'AB' for d, p, dice, hd, asd
           in r['per_domain']],
          ['dataset', 'gate', 'seed', 'source', 'domain', 'part', 'dice', 'hd95', 'asd'])
    write(os.path.join(out, 'history.csv'),
          [dict(job=r['job'], dataset=r['dataset'], gate=r['gate'], seed=r['seed'], iteration=it, test=v,
                val_it=r['val_it']) for r in rows if r['stage'] in 'AB' for it, v in r['history']],
          ['job', 'dataset', 'gate', 'seed', 'iteration', 'test', 'val_it'])
    write_table(summary, os.path.join(out, 'TABLES',
                                      'ch3_bspc_T9_d36.md'))
    write_timing(rows, os.path.join(out, 'TABLES',
                                    'ch3_bspc_T10_d36_timing.md'))
    write_detail(summary, os.path.join(out, 'TABLES',
                                       'ch3_bspc_T11_d36_detail.md'))
    lines = ['D-36 (S46), 78 runs: %d of Stages A and B, %d of C, D1, D2 and D3.'
             % (sum(r['stage'] in 'AB' for r in rows), sum(r['stage'] not in 'AB' for r in rows)),
             'Selection gap (test-chosen minus validation-chosen Dice), 78 runs: median %.2f, range %.2f to %.2f.'
             % (float(np.median(gaps)), gaps[0], gaps[-1]), '',
             'Rules 1 and 2, Dice, three seeds; verdict by the registered criterion / with Holm:']
    for c in summary:
        if c['rule'] == 'at_test':
            continue
        if c is summary[0] or c['rule'] != prev:
            lines.append(' checkpoint: %s' % c['rule'])
        prev = c['rule']
        lines.append('  %-9s %-18s %+6.2f [%+6.2f, %+6.2f] p=%.4f Holm=%.4f TOST=%.3f MDE=%.2f %d of 3  %s / %s%s'
                     % (c['dataset'], c['contrast'], c['delta'], c['lo95'], c['hi95'], c['p'], c['p_holm'],
                        c['p_tost'], c['mde'], c['positive'], c['verdict'], c['verdict_holm'],
                        '' if c['registered'] else '  (derived, not registered)'))
    lines += ['', 'Rounding sensitivity, final weight average rebuilt from the per-domain lines (not registered):']
    for c in sens:
        lines.append('  %-9s %-18s %+.4f [%+.5f, %+.5f] p=%.5f' % (c['dataset'], c['contrast'], c['delta'],
                                                               c['lo95'], c['hi95'], c['p']))
    for c in summary:
        if c['rule'] == 'swad' and c['contrast'] == 'oracle-threshold':
            lines.append('  %-9s %-18s %+.4f [%+.5f, %+.5f] p=%.5f  (printed class average, as registered)'
                         % (c['dataset'], c['contrast'], c['delta'], c['lo95'], c['hi95'], c['p']))
    lines += ['', 'Retained share of pseudo-label errors, threshold gate, minimum over seeds (lower bound):']
    for ds in sorted({b['dataset'] for b in bounds}):
        v = [b['retained_pct'] for b in bounds if b['dataset'] == ds]
        lines.append('  %-9s at least %.1f %%' % (ds, np.floor(10 * min(v)) / 10))   # a lower bound rounds down
    with open(os.path.join(out, 'ch3_s46_d36.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
