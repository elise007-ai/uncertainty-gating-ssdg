#!/usr/bin/env python3
"""
build_val_split_s46.py  (S46, D-36)
============================================================================
Builds val_split_s46.json from the Step 0 inventory (inventory_s46.json),
under the rule of D36_PREREGISTRATION_S46.md and its addendum A1:

  subject key   prostate: name prefix before the first '_'
                MNMS:     the first three digits of the six-digit name
                fundus, BUSI: the image (names carry no subject shared by
                two training images; see addendum A1)
  merge         keys of one domain that share a byte-identical training
                image become one group (union-find)
  exclusion     a training image byte-identical to any TEST image of any
                domain leaves both pools of every D-36 run ('test_duplicate')
  selection     groups ordered by sha256("12345:"+dataset+"/"+domain+"/"+key)
                (merged group: its smallest key), ascending; taken until they
                hold >= ceil(0.10 * n) images, n = training images left after
                the exclusion; at least one group.

No image is opened; the inventory is the only input. Output lists, per
domain, the dataloader indices and names of the validation images and of
the excluded images, with their sha256, plus the counts left for drawing.

  python build_val_split_s46.py --inventory inventory_s46.json --out val_split_s46.json
  python build_val_split_s46.py --selftest
============================================================================
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys

SALT = '12345'
FRAC = 0.10
LB_NUM = {'prostate': 20, 'fundus': 20, 'MNMS': 5, 'BUSI': 64}
VERSION = 'build_val_split_s46 v1'


def subject_key(ds: str, name: str) -> str:
    stem = os.path.splitext(name)[0]
    if ds == 'prostate':
        assert '_' in stem, name
        return stem.split('_', 1)[0]
    if ds == 'MNMS':
        assert len(stem) == 6 and stem.isdigit(), name
        return stem[:3]
    return stem


def order_hash(ds: str, dom: str, key: str) -> str:
    return hashlib.sha256(f'{SALT}:{ds}/{dom}/{key}'.encode('utf-8')).hexdigest()


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted([ra, rb])
            self.p[hi] = lo


def build(inv: dict) -> dict:
    test_hashes = {}
    for ds, X in inv['datasets'].items():
        for dom, r in X['domains'].items():
            for e in r['test']['entries']:
                test_hashes.setdefault(e['sha256'], []).append(f'{ds}/{dom}/test/{e["name"]}')
    out = {'version': VERSION, 'rule': {'salt': SALT, 'frac': FRAC, 'subject_key': {
        'prostate': "prefix before first '_'", 'MNMS': 'first three digits',
        'fundus': 'image', 'BUSI': 'image'}, 'merge': 'byte-identical training images within a domain',
        'exclusion': 'training images byte-identical to any test image'},
        'inventory_script_sha256': inv['script_sha256'], 'domains': {}}
    for ds, X in inv['datasets'].items():
        for dom, r in X['domains'].items():
            ents = r['train']['entries']
            assert [e['idx'] for e in ents] == list(range(len(ents)))
            excl = [e for e in ents if e['sha256'] in test_hashes]
            excl_idx = {e['idx'] for e in excl}
            keep = [e for e in ents if e['idx'] not in excl_idx]
            uf = UF()
            by_hash = {}
            for e in keep:
                k = subject_key(ds, e['name'])
                uf.find(k)
                if e['sha256'] in by_hash:
                    uf.union(k, by_hash[e['sha256']])
                else:
                    by_hash[e['sha256']] = k
            groups = {}
            for e in keep:
                groups.setdefault(uf.find(subject_key(ds, e['name'])), []).append(e)
            merged = {g: sorted({subject_key(ds, e['name']) for e in v}) for g, v in groups.items()}
            n = len(keep)
            need = max(1, math.ceil(FRAC * n))
            order = sorted(groups, key=lambda g: order_hash(ds, dom, min(merged[g])))
            val, taken = [], []
            for g in order:
                if len(val) >= need:
                    break
                val.extend(groups[g])
                taken.append(g)
            val.sort(key=lambda e: e['idx'])
            left = n - len(val)
            out['domains'][f'{ds}/{dom}'] = {
                'dataset': ds, 'domain': dom, 'domain_index': r['index'],
                'n_train_listed': len(ents), 'n_excluded_test_duplicate': len(excl),
                'excluded': [{'idx': e['idx'], 'name': e['name'], 'sha256': e['sha256'],
                              'same_as_test': test_hashes[e['sha256']]} for e in excl],
                'n_groups': len(groups), 'n_merged_groups': sum(1 for v in merged.values() if len(v) > 1),
                'merged': [v for v in merged.values() if len(v) > 1],
                'n_val': len(val), 'val_needed': need, 'val_groups': [merged[g] for g in taken],
                'val': [{'idx': e['idx'], 'name': e['name'], 'sha256': e['sha256']} for e in val],
                'n_left_for_pools': left, 'lb_num': LB_NUM[ds], 'lb_fits': left >= LB_NUM[ds],
                'val_share': round(len(val) / n, 4),
            }
    return out


def check(vs: dict, inv: dict):
    """Assertions on the built split (all must hold)."""
    msgs = []
    test_hashes = {e['sha256'] for X in inv['datasets'].values() for r in X['domains'].values()
                   for e in r['test']['entries']}
    for key, d in vs['domains'].items():
        ds, dom = key.split('/')
        ents = inv['datasets'][ds]['domains'][dom]['train']['entries']
        vi = {v['idx'] for v in d['val']}
        xi = {v['idx'] for v in d['excluded']}
        assert not (vi & xi), key
        assert d['n_val'] >= d['val_needed'] >= 1, key
        assert d['lb_fits'], key
        for v in d['val']:
            assert ents[v['idx']]['name'] == v['name'] and ents[v['idx']]['sha256'] == v['sha256'], key
            assert v['sha256'] not in test_hashes, key
        # whole groups only, and no validation image byte-identical to a pool image of the same domain
        vkeys = {subject_key(ds, v['name']) for v in d['val']}
        pool = [e for e in ents if e['idx'] not in vi and e['idx'] not in xi]
        assert not any(subject_key(ds, e['name']) in vkeys for e in pool), key
        vh = {v['sha256'] for v in d['val']}
        assert not any(e['sha256'] in vh for e in pool), key
        msgs.append(f"  {key:20s} n={d['n_train_listed']:5d} excl={d['n_excluded_test_duplicate']} groups={d['n_groups']:4d} "
                    f"merged={d['n_merged_groups']} val={d['n_val']:4d} ({100 * d['val_share']:.1f}%) "
                    f"in {len(d['val_groups'])} group(s); left {d['n_left_for_pools']} (lb {d['lb_num']})")
    return msgs


def selftest():
    def ent(i, name, h):
        return {'idx': i, 'name': name, 'sha256': h}
    inv = {'script_sha256': 'x' * 64, 'datasets': {
        'MNMS': {'domains': {'vendorC': {'index': 3, 'train': {'entries': [
            ent(0, '010241.png', 'h1'), ent(1, '010242.png', 'h2'), ent(2, '011241.png', 'h1'),
            ent(3, '012001.png', 'h3'), ent(4, '013001.png', 'h4'), ent(5, '014001.png', 'h5'),
            ent(6, '015001.png', 'h6'), ent(7, '016001.png', 'h7')]},
            'test': {'entries': [ent(0, '040001.png', 't1')]}}}},
        'BUSI': {'domains': {
            'benign': {'index': 1, 'train': {'entries': [ent(i, f'benign ({i}).png', f'b{i}') for i in range(80)]},
                       'test': {'entries': [ent(0, 'benign (433).png', 'dup')]}},
            'malignant': {'index': 2, 'train': {'entries': [ent(i, f'malignant ({i}).png', 'dup' if i == 5 else f'm{i}') for i in range(80)]},
                          'test': {'entries': [ent(0, 'malignant (90).png', 't2')]}}}}}}
    vs = build(inv)
    msgs = check(vs, inv)
    c = vs['domains']['MNMS/vendorC']
    assert c['n_merged_groups'] == 1 and ['010', '011'] in c['merged'], c['merged']
    m = vs['domains']['BUSI/malignant']
    assert m['n_excluded_test_duplicate'] == 1 and m['excluded'][0]['idx'] == 5
    assert m['n_val'] == 8 and m['n_left_for_pools'] == 71
    assert vs['domains']['BUSI/benign']['n_val'] == 8
    vs2 = build(inv)
    assert json.dumps(vs, sort_keys=True) == json.dumps(vs2, sort_keys=True)
    print('[build_val_split_s46] self-test PASSED')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inventory')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return
    if os.path.exists(a.out):
        print(f'[build_val_split_s46] refusing to overwrite {a.out}')
        sys.exit(2)
    inv = json.load(open(a.inventory, encoding='utf-8'))
    vs = build(inv)
    msgs = check(vs, inv)
    vs['inventory_sha256'] = hashlib.sha256(open(a.inventory, 'rb').read()).hexdigest()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(vs, f, indent=1, sort_keys=True)
    print(f'[build_val_split_s46] {VERSION}; inventory {vs["inventory_sha256"][:16]}')
    for s in msgs:
        print(s)
    print(f'[build_val_split_s46] ALL CHECKS HOLD; wrote {a.out}')


if __name__ == '__main__':
    main()
