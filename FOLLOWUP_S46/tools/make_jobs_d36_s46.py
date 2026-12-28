#!/usr/bin/env python3
"""make_jobs_d36_s46.py (S46, 2026-12-12) - the D-36 job lists, built from make_jobs_rev.py.

  python -I make_jobs_d36_s46.py --make_jobs_rev <make_jobs_rev.py> --returns <RETURNS dir> --out_dir <dir>

Writes jobs_D36p1.txt (seed 1337, 54 runs), jobs_D36p2.txt (seeds 42 and 2024, 108 runs),
jobs_D36smoke.txt (v13 feature smokes, 20 iterations) and identity_D36.sh (the rule-0.1 identity smoke,
four runs, addendum A2).
Every line is make_jobs_rev.job() of its benchmark; the only differences from the matching held v18
run_config.json are the flags named in ALLOWED. The script asserts this flag by flag.
"""
import argparse, glob, hashlib, json, os, runpy, shlex

GATES = {'fixmatch': '--method fixmatch', 'daep': '--method daep',
         'ungated': '--method percentile_gate --pg_keep_frac 1.0', 'oracle': '--method oracle_gate'}
DOMAINS = {'prostate': [1, 2, 3, 4, 5, 6], 'fundus': [1, 2, 3, 4], 'MNMS': [1, 2, 3, 4], 'BUSI': [1, 2]}
OURS = {'prostate': 5, 'fundus': 3, 'MNMS': 4, 'BUSI': 2}
DS4 = ['prostate', 'MNMS', 'fundus', 'BUSI']              # longest first, as in make_jobs_rev.py
D36 = '--val_split val_split_s46.json --log_accept 1 --resume off'
ALLOWED = {'--lb_domain', '--seed', '--save_name', '--gpu', '--resume', '--val_split', '--log_accept',
           '--conf_thresh'}
HOURS = {'prostate': 13.2, 'fundus': 7.8, 'MNMS': 11.3, 'BUSI': 4.9}   # prereg medians (S46)
# held references (RETURNS/<session>/runs/<ds>/<name>/run_config.json), per (dataset, gate)
REFS = {('prostate', 'fixmatch'): 'S11/runs/prostate/v18B_prostate_fixmatch_s*',
        ('fundus', 'fixmatch'): 'S11/runs/fundus/v18B_fundus_fixmatch_s*',
        ('MNMS', 'fixmatch'): 'S10/runs/MNMS/v18B_MNMS_fixmatch_s*',
        ('BUSI', 'fixmatch'): 'S10/runs/BUSI/v18B_BUSI_fixmatch_s*',
        ('prostate', 'daep'): ('S06/runs/prostate/v18A_prostate_daep_default_s1337',
                              'S25/runs/prostate/v18A_prostate_daep_default_s*'),
        ('fundus', 'daep'): 'S25/runs/fundus/v18A_fundus_daep_default_s*',
        ('prostate', 'ungated'): 'S30/runs/prostate/v18G_prostate_ungated_s*',
        ('fundus', 'ungated'): 'S30/runs/fundus/v18G_fundus_ungated_s*',
        ('prostate', 'oracle'): 'S31/runs/prostate/v18H_prostate_oracle_s*',
        ('fundus', 'oracle'): 'S31/runs/fundus/v18H_fundus_oracle_s*'}
# M&Ms and BUSI have no held v18 DAEP run_config (their DAEP runs are v16, S01). Their reference is the
# held v18 threshold run of the same benchmark with only --method changed.
DERIVED = {('MNMS', 'daep'): ('MNMS', 'fixmatch'), ('BUSI', 'daep'): ('BUSI', 'fixmatch')}


def flags(argv_tokens):
    """--flag -> value ('' for a bare switch); asserts no flag repeats."""
    out, i, t = {}, 0, argv_tokens
    while i < len(t):
        assert t[i].startswith('--'), t[i]
        k = t[i]
        v = t[i + 1] if i + 1 < len(t) and not t[i + 1].startswith('--') else ''
        assert k not in out, f'repeated flag {k}'
        out[k] = v
        i += 2 if v != '' else 1
    return out


def load_refs(returns):
    refs = {}
    for key, pat in REFS.items():
        pats = pat if isinstance(pat, tuple) else (pat,)
        paths = sorted(p for q in pats for p in glob.glob(os.path.join(returns, q, 'run_config.json')))
        assert paths, f'no held run_config for {key}: {pat}'
        fl = []
        for p in paths:
            f = flags(json.load(open(p))['argv'][1:])
            fl.append({k: v for k, v in f.items() if k not in ALLOWED})
        assert all(x == fl[0] for x in fl), f'held refs of {key} disagree beyond seed/name/gpu'
        refs[key] = (fl[0], [os.path.relpath(p, returns) for p in paths])
    for key, src in DERIVED.items():
        f = dict(refs[src][0]); assert f['--method'] == 'fixmatch'; f['--method'] = 'daep'
        refs[key] = (f, ['derived from ' + ', '.join(refs[src][1])])
    return refs


def held_v12(returns):
    """Held run folders whose code/ trainer copy has the v12 hash (from the held manifests)."""
    out = set()
    for m in glob.glob(os.path.join(returns, 'S43', '_manifests', 'p*', 'MANIFEST.txt')):
        for ln in open(m):
            t = ln.rstrip('\n').split('\t')
            if len(t) == 3 and t[0].endswith('/code/train_fourierfuse_v18_revision.py') and t[2].startswith(
                    '915347736f4855da'):
                out.add('/'.join(t[0].split('/')[2:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--make_jobs_rev', required=True); ap.add_argument('--returns', required=True)
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    mj = runpy.run_path(a.make_jobs_rev, run_name='make_jobs_rev')
    job, DATASET = mj['job'], mj['DATASET']
    for ds in DS4:
        assert f'--lb_domain {OURS[ds]} ' in DATASET[ds], ds
    refs = load_refs(a.returns)

    def line(stage, ds, gate, lb, seed, tau=None, smoke=False, prefix='v19'):
        t = '' if tau is None else f'_tau{tau}'
        name = (f'{prefix}{stage}_{ds}_{gate}{t}_lb{lb}_s{seed}' if not smoke
                else f'{prefix}_{ds}_{gate}{t}_lb{lb}')
        extra = GATES[gate] + ' ' + D36 + ('' if tau is None else f' --conf_thresh {tau}')
        ln = job(name, ds, extra, seed, smoke=smoke)
        old = f'--lb_domain {OURS[ds]} '
        assert ln.count(old) == 1
        return ln.replace(old, f'--lb_domain {lb} '), name

    def arms(seed):
        L = []
        for ds in DS4:                                                      # A
            for g in ('fixmatch', 'daep'):
                L.append(('A', ds, g, OURS[ds], None))
        for ds in ('prostate', 'fundus'):                                   # B
            for g in ('ungated', 'oracle'):
                L.append(('B', ds, g, OURS[ds], None))
        for ds in DS4:                                                      # D1
            for lb in DOMAINS[ds]:
                if lb != OURS[ds]:
                    for g in ('fixmatch', 'daep'):
                        L.append(('D1', ds, g, lb, None))
        for lb in DOMAINS['prostate']:                                      # D2
            if lb != OURS['prostate']:
                L.append(('D2', 'prostate', 'oracle', lb, None))
        for ds in DS4:                                                      # C
            for tau in ('0.70', '0.95'):
                L.append(('C', ds, 'fixmatch', OURS[ds], tau))
        for lb in DOMAINS['prostate']:                                      # D3
            if lb != OURS['prostate']:
                L.append(('D3', 'prostate', 'ungated', lb, None))
        return [line(st, ds, g, lb, seed, tau) + ((st, ds, g, lb, tau),) for st, ds, g, lb, tau in L]

    p1 = arms(1337); p2 = arms(42) + arms(2024)
    # ---- assertions: counts, names, hours, flags against the held references ----
    assert len(p1) == 54 and len(p2) == 108
    names = [n for _, n, _ in p1 + p2]; assert len(set(names)) == 162
    cnt = {}
    for _, _, (st, *_r) in p1:
        cnt[st] = cnt.get(st, 0) + 1
    assert cnt == {'A': 8, 'B': 4, 'D1': 24, 'D2': 5, 'C': 8, 'D3': 5}, cnt
    h1 = round(sum(HOURS[k[1]] for _, _, k in p1), 1); h2 = round(sum(HOURS[k[1]] for _, _, k in p2), 1)
    assert (h1, h2) == (579.2, 1158.4), (h1, h2)
    for ln, name, (st, ds, g, lb, tau) in p1 + p2:
        n2, ds2, cmd = ln.split('\t'); assert (n2, ds2) == (name, ds)
        f = flags(shlex.split(cmd))
        assert f['--lb_domain'] == str(lb) and f['--save_name'] == name
        assert f['--val_split'] == 'val_split_s46.json' and f['--log_accept'] == '1' and f['--resume'] == 'off'
        assert f.get('--conf_thresh') == tau
        ref = refs[(ds, g)][0]
        got = {k: v for k, v in f.items() if k not in ALLOWED}
        assert got == ref, (name, set(got.items()) ^ set(ref.items()))
    # Phase 2 lines are the Phase 1 lines with only --seed and the name changed
    by = {k: ln for ln, _, k in p1}
    for ln, name, k in p2:
        s = name.rsplit('_s', 1)[1]
        assert ln == by[k].replace('_s1337', f'_s{s}').replace('--seed 1337', f'--seed {s}'), name

    # ---- smoke list (v13 features, 20 iterations, seed 43 as in make_jobs_rev.py) ----
    sm = [('fundus', 'fixmatch', 3, None), ('fundus', 'daep', 3, None), ('fundus', 'ungated', 3, None),
          ('fundus', 'oracle', 3, None), ('fundus', 'fixmatch', 3, '0.70'), ('fundus', 'fixmatch', 1, None),
          ('prostate', 'fixmatch', 5, None), ('prostate', 'oracle', 1, None), ('MNMS', 'daep', 4, None),
          ('MNMS', 'fixmatch', 1, None), ('BUSI', 'fixmatch', 2, None), ('BUSI', 'daep', 1, None)]
    smoke = [line('', ds, g, lb, 43, tau, smoke=True, prefix='v19smoke') for ds, g, lb, tau in sm]
    for ln, name in smoke:
        f = flags(shlex.split(ln.split('\t')[2]))
        assert f['--max_iterations'] == '20' and f['--num_eval_iter'] == '10'
    # ---- identity smoke (rule 0.1, addendum A2): v12 twice, v13 at its defaults twice, interleaved ----
    # S46b ran v13 three times because the "v12 copy" was taken after v13 was installed. The script now takes
    # v12 from a held run folder whose code/ copy has the v12 hash, and checks both hashes itself.
    idl, _ = line('', 'fundus', 'fixmatch', 3, 43, smoke=True, prefix='v19id2')
    base = idl.split('	')[2]
    for tok in ('--val_split val_split_s46.json ', '--log_accept 1 '):
        assert base.count(tok) == 1; base = base.replace(tok, '')
    assert 'val_split' not in base and 'log_accept' not in base and 'conf_thresh' not in base
    V12SRC = '../model/fundus/train_fourierfuse_v16/v18J_fundus_fixmatch_ramp10_s1337/code/train_fourierfuse_v18_revision.py'
    T12, T13 = 'train_fourierfuse_v18_revision_v12.py', 'train_fourierfuse_v18_revision.py'
    ident = ['#!/bin/sh',
             '# D-36 rule 0.1 identity smoke (S46c). Four 20-iteration runs on GPU 0, one after another, about 8 min.',
             'set -e', 'mkdir -p console_logs/S46c',
             f'cp -f {V12SRC} {T12}',
             f'h12=$(sha256sum {T12} | cut -c1-16) ; h13=$(sha256sum {T13} | cut -c1-16)',
             'echo "v12 copy $h12 ; v13 $h13" | tee console_logs/S46c/identity_hashes.txt',
             '[ "$h12" = "915347736f4855da" ] || { echo "STOP: the v12 copy is not v12" ; exit 3 ; }',
             '[ "$h13" = "12170d835b687166" ] || { echo "STOP: the installed trainer is not v13" ; exit 3 ; }']
    for tr, k in ((T12, 'v12a'), (T13, 'v13a'), (T12, 'v12b'), (T13, 'v13b')):
        nm = f'v19id2_fundus_fixmatch_{k}'
        ident.append(f'python {tr} {base.replace("--save_name v19id2_fundus_fixmatch_lb3", "--save_name " + nm)}'
                     f' --gpu 0 > console_logs/S46c/{nm}.console.log 2>&1')
    assert sum('--save_name v19id2_fundus_fixmatch_v1' in x for x in ident) == 4
    assert V12SRC.split('/')[4] + '/code/train_fourierfuse_v18_revision.py' in held_v12(a.returns)

    os.makedirs(a.out_dir, exist_ok=True)
    out = {'jobs_D36p1.txt': [ln for ln, _, _ in p1], 'jobs_D36p2.txt': [ln for ln, _, _ in p2],
           'jobs_D36smoke.txt': [ln for ln, _ in smoke], 'identity_D36.sh': ident}
    for fn, lines in out.items():
        with open(os.path.join(a.out_dir, fn), 'w', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')
        h = hashlib.sha256(open(os.path.join(a.out_dir, fn), 'rb').read()).hexdigest()[:16]
        print(f'[d36] wrote {fn}: {len(lines)} lines, sha256 {h}')
    for key in sorted(refs):
        print(f'[d36] reference {key[0]}/{key[1]}: {"; ".join(refs[key][1])}')
    print(f'[d36] phase 1: 54 runs {cnt}, {h1} run-hours; phase 2: 108 runs, {h2} run-hours')
    print('[d36] every line equals its held v18 reference apart from ' + ', '.join(sorted(ALLOWED)))
    print('[d36] ALL ASSERTIONS PASSED')


if __name__ == '__main__':
    main()
