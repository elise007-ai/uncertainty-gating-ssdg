#!/usr/bin/env python3
"""
inventory_s46.py  (S46, D-36 Step 0)
============================================================================
READ-ONLY inventory of the four benchmarks, listed exactly as the trainer's
dataloaders list them (dataloaders/dataloader.py of trainer v12):
  * Prostate / Fundus / M&Ms: glob(<image_dir> + '*.png'), sorted; the mask is
    image_path.replace('image', 'mask').
  * BUSI: glob(<domain_dir> + '*.png'), sorted; a name without 'mask' opens an
    entry, a name with 'mask' joins the last entry; test = the last
    int(0.2 * n) entries, train = the first n - int(0.2 * n).
The list index of an entry is the index the trainer's selected_idxs refers to.

Per entry it records the relative path, byte size and sha256 of the image and
of each mask. It decodes no image, imports no torch, writes nothing but --out.
Checks: train counts equal the trainer's domain_len; every mask exists; byte-
identical images within train, between train and test, and across domains.
It also reports the name patterns of each domain (digits -> '#') and the
group counts of two candidate subject keys (prefix before the first '_',
prefix before the last '_'); the subject key itself is fixed in the D-36
pre-registration, not here.

  python inventory_s46.py --data_root ../../data --out console_logs/S46a/inventory_s46.json
  python inventory_s46.py --selftest
============================================================================
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, re, shutil, sys, tempfile, time
from collections import Counter, defaultdict

DOMAIN_LEN = {'prostate': [225, 305, 136, 373, 338, 133],
              'fundus':   [50, 99, 320, 320],
              'MNMS':     [1030, 1342, 525, 550],
              'BUSI':     [350, 168]}
NAMES = {'prostate': {1: 'BIDMC', 2: 'BMC', 3: 'HK', 4: 'I2CVB', 5: 'RUNMC', 6: 'UCL'},
         'fundus':   {i: f'Domain{i}' for i in range(1, 5)},
         'MNMS':     {1: 'vendorA', 2: 'vendorB', 3: 'vendorC', 4: 'vendorD'},
         'BUSI':     {1: 'benign', 2: 'malignant'}}
SUBDIR = {'prostate': 'ProstateSlice', 'fundus': 'Fundus', 'MNMS': 'mnms',
          'BUSI': 'Dataset_BUSI_with_GT'}
VERSION = 'inventory_s46 v1'


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def list_entries(base: str, ds: str, i: int, phase: str):
    """(image_path, [mask_paths]) in the dataloader's order."""
    if ds == 'BUSI':
        d = os.path.join(base, NAMES[ds][i] + '/')
        imagelist = glob.glob(d + '*.png')
        imagelist.sort()
        L = []
        for image in imagelist:
            if 'mask' not in image:
                L.append([image])
            else:
                if not L:
                    raise RuntimeError(f'BUSI {NAMES[ds][i]}: a mask precedes every image ({image})')
                L[-1].append(image)
        n_test = int(len(L) * 0.2)
        n_train = len(L) - n_test
        L = L[-n_test:] if phase == 'test' else L[:n_train]
        return [(e[0], e[1:]) for e in L]
    if ds == 'fundus':
        d = os.path.join(base, 'Domain' + str(i), phase, 'ROIs/image/')
    else:
        d = os.path.join(base, NAMES[ds][i], phase, 'image/')
    imagelist = glob.glob(d + '*.png')
    imagelist.sort()
    return [(p, [p.replace('image', 'mask')]) for p in imagelist]


def rel(p: str, root: str) -> str:
    return os.path.relpath(p, root).replace(os.sep, '/')


def skeleton(stem: str) -> str:
    return re.sub(r'\d+', '#', stem)


def group_stats(stems, how):
    keys = []
    for s in stems:
        if '_' not in s:
            return None
        keys.append(s.split('_', 1)[0] if how == 'first' else s.rsplit('_', 1)[0])
    c = Counter(keys)
    sizes = sorted(c.values())
    return {'n_groups': len(c), 'min_size': sizes[0], 'max_size': sizes[-1],
            'median_size': sizes[len(sizes) // 2]}


def inventory(data_root: str, datasets, expect=None) -> dict:
    expect = expect or DOMAIN_LEN
    out = {'version': VERSION, 'data_root': data_root,
           'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
           'script_sha256': sha256_file(os.path.abspath(__file__)),
           'datasets': {}, 'checks': {}}
    problems = []
    by_hash = defaultdict(list)
    n_files = 0
    for ds in datasets:
        base = os.path.join(data_root, SUBDIR[ds])
        D = {'base': SUBDIR[ds], 'domains': {}}
        for i in sorted(NAMES[ds]):
            dom = NAMES[ds][i]
            rec = {'index': i}
            for phase in ('train', 'test'):
                ents = list_entries(base, ds, i, phase)
                rows = []
                for k, (img, masks) in enumerate(ents):
                    mrow = []
                    for m in masks:
                        ex = os.path.isfile(m)
                        mrow.append({'path': rel(m, data_root), 'exists': ex,
                                     'sha256': sha256_file(m) if ex else None,
                                     'bytes': os.path.getsize(m) if ex else None})
                        if not ex:
                            problems.append(f'{ds}/{dom}/{phase}: missing mask {rel(m, data_root)}')
                    h = sha256_file(img)
                    by_hash[h].append((ds, dom, phase, k))
                    rows.append({'idx': k, 'path': rel(img, data_root),
                                 'name': os.path.basename(img), 'bytes': os.path.getsize(img),
                                 'sha256': h, 'masks': mrow})
                    n_files += 1 + len(mrow)
                    if not masks:
                        problems.append(f'{ds}/{dom}/{phase}: no mask for {rel(img, data_root)}')
                stems = [os.path.splitext(r['name'])[0] for r in rows]
                sk = Counter(skeleton(s) for s in stems)
                rec[phase] = {
                    'n': len(rows), 'entries': rows,
                    'name_patterns': dict(sk.most_common(10)),
                    'n_name_patterns': len(sk),
                    'first_names': [r['name'] for r in rows[:5]],
                    'last_names': [r['name'] for r in rows[-5:]],
                    'group_prefix_first_underscore': group_stats(stems, 'first') if stems else None,
                    'group_prefix_last_underscore': group_stats(stems, 'last') if stems else None,
                    'masks_per_entry': dict(Counter(len(r['masks']) for r in rows)),
                }
            exp = expect[ds][i - 1]
            rec['train_count_expected'] = exp
            rec['train_count_ok'] = rec['train']['n'] == exp
            if not rec['train_count_ok']:
                problems.append(f'{ds}/{dom}: train count {rec["train"]["n"]} != domain_len {exp}')
            D['domains'][dom] = rec
        out['datasets'][ds] = D
    # byte-identical images
    dup = {'within_train': 0, 'train_test_same_domain': 0, 'across_domains': 0, 'examples': []}
    for h, locs in by_hash.items():
        if len(locs) < 2:
            continue
        doms = {(a, b) for a, b, _, _ in locs}
        phases = defaultdict(set)
        for a, b, ph, _ in locs:
            phases[(a, b)].add(ph)
        if len(doms) > 1:
            dup['across_domains'] += 1
        for key, ph in phases.items():
            if ph == {'train', 'test'}:
                dup['train_test_same_domain'] += 1
            if sum(1 for a, b, p2, _ in locs if (a, b) == key and p2 == 'train') > 1:
                dup['within_train'] += 1
        if len(dup['examples']) < 20:
            dup['examples'].append({'sha256': h[:16], 'locations': [list(x) for x in locs]})
    out['checks'] = {'problems': problems, 'byte_duplicates': dup, 'n_files_hashed': n_files,
                     'n_domains': sum(len(out['datasets'][d]['domains']) for d in datasets),
                     'n_domains_count_ok': sum(1 for d in datasets for r in out['datasets'][d]['domains'].values()
                                               if r['train_count_ok'])}
    return out


def summary_lines(inv: dict):
    L = [f"[inventory_s46] {inv['version']} script {inv['script_sha256'][:16]} root {inv['data_root']}"]
    for ds, D in inv['datasets'].items():
        for dom, r in D['domains'].items():
            for ph in ('train', 'test'):
                g1 = r[ph]['group_prefix_first_underscore']
                g1s = f"groups(first _)={g1['n_groups']}" if g1 else "groups(first _)=n/a"
                L.append(f"  {ds:8s} {dom:10s} {ph:5s} n={r[ph]['n']:5d} patterns={r[ph]['n_name_patterns']:3d} "
                         f"{g1s} e.g. {r[ph]['first_names'][:2]}")
            L.append(f"  {ds:8s} {dom:10s} train count {'OK' if r['train_count_ok'] else 'MISMATCH'} "
                     f"({r['train']['n']} vs {r['train_count_expected']})")
    c = inv['checks']
    d = c['byte_duplicates']
    L.append(f"[inventory_s46] byte duplicates: within train {d['within_train']}, train-test same domain "
             f"{d['train_test_same_domain']}, across domains {d['across_domains']}")
    L.append(f"[inventory_s46] files hashed {c['n_files_hashed']}; problems {len(c['problems'])}")
    for p in c['problems'][:20]:
        L.append(f"  PROBLEM {p}")
    ok = (not c['problems']) and c['n_domains_count_ok'] == c['n_domains']
    L.append(f"[inventory_s46] {'INVENTORY OK' if ok else 'INVENTORY HAS PROBLEMS'}: "
             f"counts {c['n_domains_count_ok']}/{c['n_domains']} domains")
    return L, ok


def _write_png_like(p: str, payload: bytes):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + payload)


def selftest():
    tmp = tempfile.mkdtemp(prefix='inv_s46_')
    try:
        root = os.path.join(tmp, 'data')
        cnt = 0

        def b():
            nonlocal cnt
            cnt += 1
            return f'unique-{cnt}'.encode()
        exp = {'prostate': [], 'fundus': [], 'MNMS': [], 'BUSI': []}
        for i, site in NAMES['prostate'].items():
            n = 3 + i
            for k in range(n):
                nm = f'{k // 2:02d}_{k % 2:02d}.png'
                for kind in ('image', 'mask'):
                    _write_png_like(os.path.join(root, 'ProstateSlice', site, 'train', kind, nm), b())
            for kind in ('image', 'mask'):
                _write_png_like(os.path.join(root, 'ProstateSlice', site, 'test', kind, '00_00.png'), b())
            exp['prostate'].append(n)
        for i in range(1, 5):
            n = 2 + i
            for k in range(n):
                for kind in ('image', 'mask'):
                    _write_png_like(os.path.join(root, 'Fundus', f'Domain{i}', 'train', 'ROIs', kind, f'g{k}.png'), b())
            for kind in ('image', 'mask'):
                _write_png_like(os.path.join(root, 'Fundus', f'Domain{i}', 'test', 'ROIs', kind, 't0.png'), b())
            exp['fundus'].append(n)
        shared = b'shared-bytes'
        for i, v in NAMES['MNMS'].items():
            n = 4
            for k in range(n):
                nm = f'{100 + k // 2:06d}_{k % 2}.png'
                payload = shared if (i == 1 and k == 0) else b()
                for kind in ('image', 'mask'):
                    _write_png_like(os.path.join(root, 'mnms', v, 'train', kind, nm),
                                    payload if kind == 'image' else b())
            for kind in ('image', 'mask'):
                _write_png_like(os.path.join(root, 'mnms', v, 'test', kind, '000900_0.png'),
                                shared if (i == 1 and kind == 'image') else b())
            exp['MNMS'].append(n)
        # BUSI: 'benign (1).png' sorts before 'benign (1)_mask.png'; one entry with two masks
        for i, cls in NAMES['BUSI'].items():
            n_img = 10 if i == 1 else 5
            for k in range(1, n_img + 1):
                d = os.path.join(root, 'Dataset_BUSI_with_GT', cls)
                _write_png_like(os.path.join(d, f'{cls} ({k}).png'), b())
                _write_png_like(os.path.join(d, f'{cls} ({k})_mask.png'), b())
                if k == 2:
                    _write_png_like(os.path.join(d, f'{cls} ({k})_mask_1.png'), b())
            exp['BUSI'].append(n_img - int(n_img * 0.2))
        inv = inventory(root, ['prostate', 'fundus', 'MNMS', 'BUSI'], expect=exp)
        L, ok = summary_lines(inv)
        assert ok, L
        P = inv['datasets']['prostate']['domains']
        assert P['RUNMC']['train']['n'] == 8 and P['RUNMC']['train']['group_prefix_first_underscore']['n_groups'] == 4
        assert P['BIDMC']['train']['entries'][0]['name'] == '00_00.png'
        assert all(m['exists'] for r in P['UCL']['train']['entries'] for m in r['masks'])
        B = inv['datasets']['BUSI']['domains']['benign']
        assert B['train']['n'] == 8 and B['test']['n'] == 2
        assert [r['name'] for r in B['test']['entries']] == ['benign (8).png', 'benign (9).png'], B['test']['first_names']
        e2 = [r for r in B['train']['entries'] if r['name'] == 'benign (2).png'][0]
        assert len(e2['masks']) == 2
        # sorted order puts 'benign (10).png' after 'benign (1)_mask.png' and before 'benign (2).png'
        assert [r['name'] for r in B['train']['entries']][:3] == ['benign (1).png', 'benign (10).png', 'benign (2).png']
        assert inv['checks']['byte_duplicates']['train_test_same_domain'] == 1
        F = inv['datasets']['fundus']['domains']['Domain1']['train']
        assert F['group_prefix_first_underscore'] is None and F['n'] == 3
        # a count mismatch and a missing mask are both caught
        os.remove(os.path.join(root, 'Fundus', 'Domain2', 'train', 'ROIs', 'mask', 'g0.png'))
        bad = dict(exp)
        bad['MNMS'] = [5, 4, 4, 4]
        inv2 = inventory(root, ['fundus', 'MNMS'], expect=bad)
        L2, ok2 = summary_lines(inv2)
        assert not ok2
        probs = inv2['checks']['problems']
        assert any('missing mask' in p and 'Domain2' in p for p in probs), probs
        assert any('MNMS/vendorA: train count 4 != domain_len 5' in p for p in probs), probs
        # a refused overwrite
        o = os.path.join(tmp, 'x.json')
        open(o, 'w').close()
        try:
            main(['--data_root', root, '--out', o, '--datasets', 'fundus'])
            raise AssertionError('overwrite not refused')
        except SystemExit as e:
            assert e.code == 2
        print('[inventory_s46] self-test PASSED')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default='../../data')
    ap.add_argument('--out', default='')
    ap.add_argument('--datasets', default='prostate,fundus,MNMS,BUSI')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return
    if not a.out:
        ap.error('--out is required')
    if os.path.exists(a.out):
        print(f'[inventory_s46] refusing to overwrite {a.out}')
        sys.exit(2)
    ds = [d for d in a.datasets.split(',') if d]
    for d in ds:
        if d not in NAMES:
            ap.error(f'unknown dataset {d}')
    inv = inventory(a.data_root, ds)
    L, ok = summary_lines(inv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(inv, f, indent=1)
    for line in L:
        print(line)
    print(f'[inventory_s46] wrote {a.out}')


if __name__ == '__main__':
    main()
