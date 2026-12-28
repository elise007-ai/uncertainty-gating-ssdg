#!/usr/bin/env python3
"""check_runs_d36_s46.py (S46, 2026-12-12) - the rule-0 checks of D-36, read from the run folders. Stdlib only.

  python check_runs_d36_s46.py --selftest
  python check_runs_d36_s46.py identity --model ../model
  python check_runs_d36_s46.py runs --model ../model --jobs jobs/jobs_D36smoke.txt [--smoke]

identity: compares the four fundus identity smokes (v12 twice, v13 at its defaults twice, same seed).
  PASS or FAIL by the six conditions of identity() (prereg rule 0.1, addendum A2).
runs: per run of the job list, checks the code facts of rule 0 (none of them reads a result):
  the v13 hash, no resume_events, the registered split hash, no labeled index in the validation set,
  [val] student and ema lines and one ASD per class on every test line at every evaluation,
  [accept] lines with shares in [0, 1] at every logged iteration, TRAINING COMPLETE, best_val.pth.
"""
import argparse, glob, json, os, re, sys, tempfile

V13 = '12170d835b687166'
V12 = '915347736f4855da'
SPLIT = '29270686ae2af93e'
NUM = r'-?\d+(?:\.\d+)?(?:e[-+]?\d+)?'
ITER_RX = re.compile(r'\] iter (\d+): (loss=.*)$')
TEST_RX = re.compile(r'\] domain(\d+) epoch (\d+): (.*)$')
EPOCH_RX = re.compile(r'\] \[epoch (\d+)\] student_avg=(' + NUM + r')\s+ema_avg=(' + NUM + ')')
VAL_RX = re.compile(r'\] \[val\] epoch (\d+) iter (\d+) (student|ema) mean_dice=(' + NUM + r') .*split_sha256=(\w+)$')
ACC_RX = re.compile(r'\] \[accept\] iter (\d+): (.*)$')
ACC_ITEM = re.compile(r'^d(\d+):share=(' + NUM + r'),prec=(nan|' + NUM + r'),px=(\d+)$')


def _unit(txt):
    return 10.0 ** -(len(txt.split('.')[1]) if '.' in txt else 0)


def numbers(log):
    """Every logged training number in order, as (name, value, unit of the last printed digit):
    iter-line fields, test dice and hd, epoch averages. asd= is v13-only and is not compared."""
    out = []
    for ln in open(log, errors='replace'):
        m = ITER_RX.search(ln)
        if m:
            for k, v in re.findall(r'(\w+)=(' + NUM + ')', m.group(2)):
                out.append((f'iter{m.group(1)}:{k}', float(v), _unit(v)))
            continue
        m = TEST_RX.search(ln)
        if m:
            toks = re.findall(r'(val_\w+_dice|hd)=(' + NUM + ')', m.group(3))
            for j, (k, v) in enumerate(toks):
                out.append((f'd{m.group(1)}e{m.group(2)}:{k}#{j}', float(v), _unit(v)))
            continue
        m = EPOCH_RX.search(ln)
        if m:
            out += [(f'e{m.group(1)}:student_avg', float(m.group(2)), _unit(m.group(2))),
                    (f'e{m.group(1)}:ema_avg', float(m.group(3)), _unit(m.group(3)))]
    return out


def family(name):
    return 'hd' if ':hd#' in name else 'dice' if '_dice#' in name else 'avg' if '_avg' in name else 'iter'


# Fixed in S46 (addendum A2) from three runs of ONE code (v13 at its defaults, fundus, seed 43; S46b sendback):
# the largest difference between any two of them, per family, times 5. No v12-versus-v13 data existed then.
SAME_CODE_MAX = {'iter': 0.0028, 'dice': 0.0082, 'avg': 0.0024, 'hd': 3.18}
BOUND = {k: 5 * v for k, v in SAME_CODE_MAX.items()}
IDS = ('v12a', 'v12b', 'v13a', 'v13b')
# Fields equal to the last digit in all three same-code S46b runs (schedule and gate statistics of the threshold
# gate). A v13 run must log them exactly as both v12 runs do. Other numbers move by GPU noise (A2).
EXACT = ('cw', 'w_mean', 'w_min', 'U_ale', 'U_epi', 'S_mean')
ID_PREFIX = 'v19id2'                                # S46c names; the S46b v19id_ runs stay as they are
V13_ONLY = {'conf_thresh': 0.8, 'val_split': '', 'log_accept': 0}


def identity(model):
    """Rule 0.1 on the server: v12 twice, v13 at its defaults twice, same flags and seed. PASS needs all of:
    (1) the hashes; (2) the same split.json; (3) the same args apart from save_name and the v13-only flags at
    their defaults; (4) the same logged names; (5) the EXACT fields within one unit of their last printed digit in all four runs;
    (6) per family, every v12-v13 difference <= BOUND."""
    d = os.path.join(model, 'fundus', 'train_fourierfuse_v16')
    want = {'v12a': V12, 'v12b': V12, 'v13a': V13, 'v13b': V13}
    vals, splits, args, bad = {}, {}, {}, []
    for k in IDS:
        r = os.path.join(d, f'{ID_PREFIX}_fundus_fixmatch_{k}')
        log, rc, sp = (os.path.join(r, f) for f in ('log.txt', 'run_config.json', 'split.json'))
        if not all(os.path.exists(f) for f in (log, rc, sp)):
            print(f'[identity] {k}: log.txt, run_config.json or split.json missing in {r}'); return 'FAIL'
        c = json.load(open(rc))
        if not str(c.get('script_sha256', '')).startswith(want[k]):
            bad.append(f'{k}: script_sha256 {str(c.get("script_sha256"))[:16]} != {want[k]}')
        if 'TRAINING COMPLETE' not in open(log, errors='replace').read():
            bad.append(f'{k}: no TRAINING COMPLETE')
        vals[k], splits[k] = numbers(log), json.load(open(sp))
        a = dict(c.get('args', {})); a.pop('save_name', None)
        if k.startswith('v13'):
            for f, dv in V13_ONLY.items():
                if a.pop(f, None) != dv:
                    bad.append(f'{k}: --{f} is not at its default {dv!r}')
        args[k] = a
    if any(splits[k] != splits['v12a'] for k in IDS):
        bad.append('split.json differs between the runs')
    for k in IDS[1:]:
        dk = sorted(f for f in set(args[k]) | set(args['v12a']) if args[k].get(f) != args['v12a'].get(f))
        if dk:
            bad.append(f'{k}: args differ from v12a in {dk}')
    keys = {k: [n for n, _, _ in vals[k]] for k in IDS}
    if any(keys[k] != keys['v12a'] for k in IDS) or len(keys['v12a']) < 30:
        bad.append(f'logged numbers differ in name or count: {[len(keys[k]) for k in IDS]}')
    for b in bad:
        print('[identity] ' + b)
    if bad:
        return 'FAIL'
    V = {k: [v for _, v, _ in vals[k]] for k in IDS}
    U = [u for _, _, u in vals['v12a']]
    names = keys['v12a']
    exact = [i for i in range(len(names)) if names[i].startswith('iter') and names[i].split(':')[1] in EXACT]
    for i in exact:
        if max(V[k][i] for k in IDS) - min(V[k][i] for k in IDS) > U[i] * 1.0001:   # one last-digit unit
            bad.append(f'{names[i]} differs: ' + ', '.join(f'{k} {V[k][i]}' for k in IDS))
    for fam in ('iter', 'dice', 'avg', 'hd'):
        idx = [i for i in range(len(names)) if family(names[i]) == fam]
        w12 = max(abs(V['v12a'][i] - V['v12b'][i]) for i in idx)
        w13 = max(abs(V['v13a'][i] - V['v13b'][i]) for i in idx)
        cross = max(abs(V[x][i] - V[y][i]) for i in idx for x in ('v12a', 'v12b') for y in ('v13a', 'v13b'))
        ok = cross <= BOUND[fam]
        print(f'[identity] {fam:<4} n={len(idx):<3} v12-v12 {w12:.4g}  v13-v13 {w13:.4g}  v12-v13 {cross:.4g}'
              f'  bound {BOUND[fam]:.4g}  {"ok" if ok else "OVER"}')
        if not ok:
            bad.append(f'{fam}: v12-v13 difference {cross:.4g} over the bound {BOUND[fam]:.4g}')
    print(f'[identity] {len(exact)} schedule and gate-statistic numbers compared exactly')
    for b in bad:
        print('[identity] ' + b)
    return 'FAIL' if bad else 'PASS'


def check_run(rdir, name, smoke):
    p = []
    log, rc = os.path.join(rdir, 'log.txt'), os.path.join(rdir, 'run_config.json')
    if not (os.path.exists(log) and os.path.exists(rc)):
        return ['log.txt or run_config.json missing']
    c = json.load(open(rc))
    if not str(c.get('script_sha256', '')).startswith(V13):
        p.append(f'script_sha256 {str(c.get("script_sha256"))[:16]} is not v13 {V13}')
    if not str(c.get('v13_val_split_sha256', '')).startswith(SPLIT):
        p.append(f'v13_val_split_sha256 {str(c.get("v13_val_split_sha256"))[:16]} != {SPLIT}')
    if c.get('resume_events'):
        p.append(f'resume_events present: {c["resume_events"]}')
    if c.get('args', {}).get('resume') != 'off':
        p.append('args.resume is not off')
    sv = os.path.join(rdir, 'split_v13.json')
    if not os.path.exists(sv):
        p.append('split_v13.json missing')
    else:
        s = json.load(open(sv))
        if set(s['lb_idxs']) & set(s['val_idxs']):
            p.append('a labeled index is in the validation set')
        if set(s['lb_idxs']) & set(s['excluded_idxs']):
            p.append('a labeled index is an excluded image')
        if not s['sha256'].startswith(SPLIT):
            p.append('split_v13.json names another split')
    txt = open(log, errors='replace').read().splitlines()
    n_parts = None
    evals, val, acc, iters, domains = 0, {}, [], [], set()
    for ln in txt:
        if ln.rstrip().endswith('Testing student...'):
            evals += 1
        m = TEST_RX.search(ln)
        if m:
            domains.add(int(m.group(1)))
            nd = len(re.findall(r'val_\w+_dice=', m.group(3))); na = len(re.findall(r'asd=' + NUM, m.group(3)))
            n_parts = nd if n_parts is None else n_parts
            if na != nd:
                p.append(f'test line without one asd per class: {ln.strip()[:120]}')
        m = VAL_RX.search(ln)
        if m:
            val.setdefault(m.group(3), []).append(int(m.group(2)))
            if m.group(5) != SPLIT:
                p.append(f'[val] line names split {m.group(5)}')
            if not 0 <= float(m.group(4)) <= 1:
                p.append(f'[val] mean_dice outside [0, 1]: {m.group(4)}')
        m = ACC_RX.search(ln)
        if m:
            acc.append(int(m.group(1)))
            items = m.group(2).split()
            if not items:
                p.append(f'[accept] iter {m.group(1)} is empty')
            for it in items:
                q = ACC_ITEM.match(it)
                if not q:
                    p.append(f'[accept] item not parsed: {it}'); continue
                sh, pr = float(q.group(2)), q.group(3)
                if not 0 <= sh <= 1 or (pr != 'nan' and not 0 <= float(pr) <= 1):
                    p.append(f'[accept] iter {m.group(1)} share or precision outside [0, 1]: {it}')
        m = ITER_RX.search(ln)
        if m:
            iters.append(int(m.group(1)))
    if evals == 0:
        p.append('no evaluation')
    for k in ('student', 'ema'):
        if len(val.get(k, [])) != evals:
            p.append(f'[val] {k} lines {len(val.get(k, []))} != evaluations {evals}')
    if acc != iters:
        p.append(f'[accept] lines at iters {acc[:5]}... != logged iters {iters[:5]}...')
    if 'TRAINING COMPLETE' not in '\n'.join(txt):
        p.append('no TRAINING COMPLETE')
    if not any('Best val dice (student, validation images)' in ln for ln in txt):
        p.append('no "Best val dice" summary line')
    bv = os.path.join(rdir, 'best_val.pth')
    if not (os.path.exists(bv) and os.path.getsize(bv) > (1 << 20)):
        p.append('best_val.pth missing or small')
    if not smoke and any('non-finite' in ln for ln in txt):
        print(f'[runs] note {name}: {sum("non-finite" in ln for ln in txt)} non-finite lines (UNSTABLE is read later)')
    return p


def runs(model, jobs, smoke):
    n_ok, n = 0, 0
    for line in open(jobs):
        if not line.strip() or line.startswith('#'):
            continue
        name, ds, _ = line.rstrip('\n').split('\t')
        n += 1
        p = check_run(os.path.join(model, ds, 'train_fourierfuse_v16', name), name, smoke)
        print(f'[runs] {"OK  " if not p else "FAIL"} {name}' + ''.join(f'\n         - {x}' for x in p))
        n_ok += not p
    print(f'[runs] {n_ok}/{n} runs pass the rule-0 checks')
    return n_ok == n


def selftest(real=''):
    T = tempfile.mkdtemp()

    def mk(ds, name, sha, extra_val=True, asd=True, acc_bad=False, lb_in_val=False, split=SPLIT):
        d = os.path.join(T, ds, 'train_fourierfuse_v16', name); os.makedirs(d)
        L = ['[0] [v13_split] x']
        for it, ep in ((10, 1), (20, 2)):
            L.append(f'[t] iter {it}: loss=1.{it}, sup=0.9, cw=0.009, w_mean=0.5')
            L.append(f'[t] [accept] iter {it}: d1:share={"1.2" if acc_bad else "0.4"},prec=0.9,px=100 d2:share=0.3,prec=nan,px=50')
            for who in ('student', 'EMA teacher'):
                L.append(f'[t] Testing {who}...')
                for dc in (1, 2):
                    L.append(f'[t] domain{dc} epoch {ep}: val_cup_dice=0.2 val_disc_dice=0.4{ep} hd=100.0 hd=101.0'
                             + (' asd=10.0 asd=11.0' if asd else ''))
            L.append(f'[t] [epoch {ep}] student_avg=0.3{ep}  ema_avg=0.2  best_avg=0.3 @ iter 10')
            L.append(f'[t] [val] epoch {ep} iter {it} student mean_dice=0.5 n=3 empty_gt=0 dice_cup=0.5 split_sha256={split}')
            if extra_val:
                L.append(f'[t] [val] epoch {ep} iter {it} ema mean_dice=0.4 n=3 empty_gt=0 dice_cup=0.4 split_sha256={split}')
        L += ['[t] TRAINING COMPLETE — FourierFuse v16 summary', '[t]   Best val dice (student, validation images): 0.5']
        open(os.path.join(d, 'log.txt'), 'w').write('\n'.join(L) + '\n')
        json.dump({'script_sha256': sha + '0' * 48, 'v13_val_split_sha256': SPLIT + '0' * 48,
                   'args': {'resume': 'off'}}, open(os.path.join(d, 'run_config.json'), 'w'))
        json.dump({'sha256': SPLIT + '0' * 48, 'lb_idxs': [1, 2] + ([7] if lb_in_val else []), 'val_idxs': [7, 8],
                   'excluded_idxs': []}, open(os.path.join(d, 'split_v13.json'), 'w'))
        open(os.path.join(d, 'best_val.pth'), 'wb').write(b'0' * (2 << 20))
        return d
    good = mk('fundus', 'g', V13)
    assert check_run(good, 'g', True) == [], check_run(good, 'g', True)
    for kw, frag in ((dict(sha=V12), 'not v13'), (dict(sha=V13, extra_val=False), '[val] ema'),
                     (dict(sha=V13, asd=False), 'asd'), (dict(sha=V13, acc_bad=True), 'outside [0, 1]'),
                     (dict(sha=V13, lb_in_val=True), 'labeled index'), (dict(sha=V13, split='0' * 16), 'names split')):
        nm = 'b%d' % abs(hash(frag) % 10 ** 6)
        p = check_run(mk('fundus', nm, **kw), nm, True)
        assert any(frag in x for x in p), (kw, p)
    # identity: four runs, perturbed one way at a time
    def ident(dv13=0.0, dv12=0.0, sha13=V13, split13=None, arg13=None, stable13=None):
        root = tempfile.mkdtemp()
        for k in IDS:
            v13 = k.startswith('v13'); dl = dv13 if v13 else (dv12 if k == 'v12b' else 0.0)
            d = os.path.join(root, 'fundus', 'train_fourierfuse_v16', f'{ID_PREFIX}_fundus_fixmatch_{k}'); os.makedirs(d)
            L = []
            for it in (10, 20):
                wm = stable13 if (v13 and stable13) else 0.201
                L.append(f'[t] iter {it}: loss={1.5 + dl:.4f}, sup=0.9000, unsup=0.8, spec=0.1, cw=0.009, '
                         f'w_mean={wm:.3f}, w_min=0.4, U_ale=0.0, U_dom=0.0, S_mean=1.0')
                for dc in (1, 2, 3, 4):
                    L.append(f'[t] domain{dc} epoch {it // 10}: val_cup_dice={0.2 + dl:.4f} val_disc_dice=0.4 '
                             f'hd=100.0 hd=101.0' + (' asd=1.0 asd=2.0' if v13 else ''))
                L.append(f'[t] [epoch {it // 10}] student_avg=0.3  ema_avg=0.2  best_avg=0.3 @ iter 10')
            L.append('[t] TRAINING COMPLETE')
            open(os.path.join(d, 'log.txt'), 'w').write('\n'.join(L) + '\n')
            a = {'seed': 43, 'save_name': k, 'method': 'fixmatch'}
            if v13:
                a.update(V13_ONLY); a.update(arg13 or {})
            json.dump({'script_sha256': (sha13 if v13 else V12) + '0' * 48, 'args': a},
                      open(os.path.join(d, 'run_config.json'), 'w'))
            json.dump(split13 if (v13 and split13) else {'lb_idxs': [1, 2]}, open(os.path.join(d, 'split.json'), 'w'))
        return identity(root)
    assert ident() == 'PASS'
    assert ident(dv13=0.002, dv12=0.001) == 'PASS'                 # noise under the bounds
    assert ident(dv13=0.05) == 'FAIL'                              # dice and loss over the bounds
    assert ident(sha13=V12) == 'FAIL'                              # the S46b failure mode: wrong trainer
    assert ident(split13={'lb_idxs': [1, 3]}) == 'FAIL'
    assert ident(arg13={'log_accept': 1}) == 'FAIL'
    assert ident(stable13=0.202) == 'PASS'                         # one last-digit unit is allowed
    assert ident(stable13=0.205) == 'FAIL'                         # an EXACT field moves
    if real:                                                       # replay the real same-code S46b runs
        import itertools, shutil
        for perm in itertools.permutations(sorted(os.listdir(real)), 2):
            root = tempfile.mkdtemp()
            for k, src in zip(IDS, (perm[0], perm[1], perm[0], perm[1])):
                d = os.path.join(root, 'fundus', 'train_fourierfuse_v16', f'{ID_PREFIX}_fundus_fixmatch_{k}')
                shutil.copytree(os.path.join(real, src), d)
                rc = json.load(open(os.path.join(d, 'run_config.json')))
                rc['script_sha256'] = (V13 if k.startswith('v13') else V12) + '0' * 48
                if not k.startswith('v13'):                        # the real runs are v13: drop its flags
                    for f in V13_ONLY:
                        rc['args'].pop(f, None)
                json.dump(rc, open(os.path.join(d, 'run_config.json'), 'w'))
            others = [x for x in sorted(os.listdir(real)) if x not in perm]
            d = os.path.join(root, 'fundus', 'train_fourierfuse_v16', f'{ID_PREFIX}_fundus_fixmatch_v13b')
            shutil.rmtree(d); shutil.copytree(os.path.join(real, others[0]), d)
            rc = json.load(open(os.path.join(d, 'run_config.json'))); rc['script_sha256'] = V13 + '0' * 48
            json.dump(rc, open(os.path.join(d, 'run_config.json'), 'w'))
            assert identity(root) == 'PASS', ('same-code runs fail', perm)
        print(f'[check_runs_d36] real same-code replay: 6 role orders PASS')
    print('[check_runs_d36] self-test PASSED')


def main():
    if '--selftest' in sys.argv:
        i = sys.argv.index('--selftest')
        selftest(sys.argv[i + 1] if len(sys.argv) > i + 1 else ''); return
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['identity', 'runs'])
    ap.add_argument('--model', default='../model'); ap.add_argument('--jobs', default='')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.mode == 'identity':
        v = identity(a.model); print(f'[identity] VERDICT {v}'); sys.exit(0 if v == 'PASS' else 1)
    ok = runs(a.model, a.jobs, a.smoke); print('[runs] ALL OK' if ok else '[runs] NOT ALL OK'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
