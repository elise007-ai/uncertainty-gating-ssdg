"""check_v13_diff_s46.py (S46, D-36): CPU checks of trainer v13 against trainer v12. No torch.

    python -I check_v13_diff_s46.py --v12 <v12.py> --v13 <v13.py> --split <val_split_s46.json>
                                    --inventory <inventory_s46.json> --seed_split <dataloaders/seed_split.py>

1. v13 with its '# >v13'..'# <v13' regions removed and the four registered lines reverted (three gates,
   one branch) equals v12 line for line; no v13 name occurs outside the regions.
2. Every inserted hunk is inert at the defaults: a guarded `if` on a new flag or a new name, a def, a parser
   argument, a plain assignment of a new name, a new key in a dict literal, or the registered ASD hunk.
   No inserted assignment rebinds a name that v12 uses.
3. The three new flags have the registered defaults (0.80, '', 0).
4. The helper block runs on CPU against the frozen split and the Step 0 inventory, for every domain and the
   three seeds, and on mock datasets built the way the dataloaders build them (incl. negative tests).
"""
import argparse
import ast
import difflib
import hashlib
import importlib.util
import json
import re
import sys

GUARDS = ('if args.val_split', 'if v13_info is not None', 'if val_dataloader is not None', 'if args.log_accept',
          "if 'v13_val' in st")
CHANGED = {
    "    if getattr(args, 'cadg_seed_split', True):": "    elif getattr(args, 'cadg_seed_split', True):",
}
ASD_HUNK = ["        for n, p in enumerate(part):                   # v13 (S46, D-36): ASD on the test lines",
            "            text += f' asd={domain_val_asd[n]:.2f}'"]


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def indent(s):
    return len(s) - len(s.lstrip(' '))


def check_diff(v12, v13):
    """Remove every '# >v13' .. '# <v13' region and revert the four changed lines: the result must be v12."""
    a, b = v12.split('\n'), v13.split('\n')
    rest, regions, cur, start = [], [], None, None
    for j, l in enumerate(b):
        if l.strip() == '# >v13':
            assert cur is None, f'nested region at {j + 1}'
            cur, start = [], j
        elif l.strip() == '# <v13':
            assert cur is not None, f'unopened region at {j + 1}'
            regions.append((start, cur)); cur = None
        elif cur is not None:
            cur.append(l)
        else:
            rest.append(l)
    assert cur is None, 'unclosed region'
    n_gate = n_branch = 0
    for i, l in enumerate(rest):
        if 'teacher_max_prob > args.conf_thresh' in l:
            rest[i] = l.replace('args.conf_thresh', '0.80'); n_gate += 1
        for o, n in CHANGED.items():
            if l == n:
                rest[i] = o; n_branch += 1
    assert (n_gate, n_branch) == (3, 1), (n_gate, n_branch)
    assert rest == a, 'v13 outside its regions is not v12 (+4 registered lines)'
    leak = [l for l in rest if re.search(r'v13|val_split|log_accept', l)]
    assert not leak, leak
    return regions, a


NEW_NAME = re.compile(r"^(v13_\w+|best_val_\w+|val_dataloader|st\['v13_val'\])$")


def statements(lines):
    """Top-level statements of a hunk: a line at the hunk's base indent starts one; deeper lines continue it."""
    body = [l for l in lines if l.strip() and not l.strip().startswith('#')]
    if not body:
        return []
    base = min(indent(l) for l in body)
    out = []
    for l in body:
        if indent(l) == base and not l.strip().startswith((')', ']', '}')):
            out.append([l])
        else:
            assert out, l
            out[-1].append(l)
    return out


def stmt_kind(st):
    head = st[0].strip()
    if head.startswith('def v13_') or head.startswith('class _V13') or head.startswith('def '):
        return 'def'
    if head.startswith(('import ', 'from ')):
        return 'import'
    if head.startswith('parser.add_argument('):
        return 'parser'
    if head.startswith(GUARDS):
        return 'guarded'
    if head.startswith("'v13_"):
        return 'new dict key'
    m = re.match(r'^([^=]+?)\s*=(?!=)', head)
    if m and all(NEW_NAME.match(t.strip()) for t in m.group(1).split(',')):
        return 'new name'
    if head.startswith('V13_') and '=' in head:
        return 'new name'
    return 'UNCLASSIFIED'


def hunk_ok(lines):
    if lines == ASD_HUNK:
        return 'asd (registered change of the test line)'
    sts = statements(lines)
    if not sts:
        return 'blank/comment'
    kinds = [stmt_kind(st) for st in sts]
    bad = [st[0] for st, k in zip(sts, kinds) if k == 'UNCLASSIFIED']
    if bad:
        return 'UNCLASSIFIED: ' + ' | '.join(b.strip()[:70] for b in bad)
    return '+'.join(sorted(set(kinds)))


def check_hunks(inserts, v12_lines):
    out = []
    for j, lines in inserts:
        kind = hunk_ok(lines)
        assert not kind.startswith('UNCLASSIFIED'), (j + 1, kind)
        out.append((j + 1, len(lines), kind))
    # every unguarded, non-def statement binds only new names (checked by stmt_kind); collect them
    names = set()
    for _, lines in inserts:
        for st in statements(lines):
            if stmt_kind(st) == 'new name':
                names.update(t.strip() for t in re.match(r'^([^=]+?)\s*=', st[0].strip()).group(1).split(','))
    return out, sorted(names)


def check_defaults(v13):
    tree = ast.parse(v13)
    want = {'--conf_thresh': 0.80, '--val_split': '', '--log_accept': 0}
    got = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument' and node.args:
            k = getattr(node.args[0], 'value', None)
            if k in want:
                got[k] = [ast.literal_eval(kw.value) for kw in node.keywords if kw.arg == 'default'][0]
    assert got == want, got
    assert v13.count('teacher_max_prob > args.conf_thresh') == 3 and 'teacher_max_prob > 0.80' not in v13
    return got


def load_helpers(v13):
    m = re.search(r'# >>> v13 helpers[^\n]*\n(.*?)\n# <<< v13 helpers', v13, re.S)
    assert m
    ns = {}
    exec(compile(m.group(1), 'v13_helpers', 'exec'), ns)
    return ns


class Log:
    def __init__(self):
        self.lines = []

    def info(self, s):
        self.lines.append(s)


class MockDS:
    """Built like the dataloaders: per domain the sorted training list; for the split domain only selected."""

    def __init__(self, inv_dom, domains, splitid, selected, busi):
        self.img_domain_code_pool, self.img_name_pool = [], []
        pool = []
        for i, (dname, ents) in inv_dom.items():
            if i not in domains:
                continue
            for e in ents:
                if i == splitid and selected is not None and e['idx'] not in selected:
                    continue
                pool.append(f'/x/{dname}/train/image/{e["name"]}')
                self.img_domain_code_pool.append(i)
                self.img_name_pool.append(dname + '_' + e['name'])
        if busi:
            self.sample_list = [[p, p.replace('.png', '_mask.png')] for p in pool]
        else:
            self.image_pool, self.label_pool = pool, [p.replace('image', 'mask') for p in pool]

    def __len__(self):
        return len(self.img_domain_code_pool)


def check_helpers(ns, split_path, inv, sel):
    split = json.load(open(split_path))
    names = ns['V13_DOMAIN_NAMES']
    rows = []
    for ds in ('prostate', 'fundus', 'MNMS', 'BUSI'):
        doms = inv['datasets'][ds]['domains']
        inv_dom = {i: (dn, doms[dn]['train']['entries']) for i, dn in names[ds].items()}
        for k, dn in names[ds].items():
            e = split['domains'][f'{ds}/{dn}']
            n = doms[dn]['train']['n']
            for seed in (1337, 42, 2024):
                lg = Log()
                lb, ulb, info = ns['v13_split'](split_path, ds, k, n, e['lb_num'], seed, sel, lg)
                vi, xi = set(info['val_idxs']), set(info['excluded_idxs'])
                assert not (set(lb) & (vi | xi)) and not (set(ulb) & (vi | xi)) and not (set(lb) & set(ulb))
                assert sorted(set(lb) | set(ulb) | vi | xi) == list(range(n))
                assert len(lb) == e['lb_num'] and len(vi) == e['n_val'] and info['sha256'] == sha(split_path)
                ents = doms[dn]['train']['entries']
                assert [ents[i]['name'] for i in info['val_idxs']] == info['val_names']
                lb2, _, _ = ns['v13_split'](split_path, ds, k, n, e['lb_num'], seed, sel, Log())
                assert lb2 == lb, 'not reproducible'
                lbd = MockDS(inv_dom, [k], k, set(lb), ds == 'BUSI')
                uld = MockDS(inv_dom, list(names[ds]), k, set(ulb), ds == 'BUSI')
                vad = MockDS(inv_dom, [k], k, set(info['val_idxs']), ds == 'BUSI')
                n_ul = len(uld)
                rem = ns['v13_check_and_filter'](info, lbd, uld, vad, k, lg)
                assert len(uld) == n_ul - rem and len(lbd) == len(lb)
                if ds == 'BUSI' and k == 1:
                    assert rem == 1 and ('malignant (145).png' not in
                                         [s[0].split('/')[-1] for s in uld.sample_list if '/malignant/' in s[0]])
                else:
                    assert rem == 0, (ds, dn, rem)
                if seed == 1337:
                    rows.append(f'{ds}/{dn}: n={n} val={len(vi)} excluded={len(xi)} pool={info["pool_num"]} '
                                f'lb={len(lb)} ulb_after_filter={len(uld)} removed_other_domains={rem}')
    # negative tests
    ds, k, dn = 'prostate', 5, 'RUNMC'
    doms = inv['datasets'][ds]['domains']
    inv_dom = {i: (d_, doms[d_]['train']['entries']) for i, d_ in names[ds].items()}
    n = doms[dn]['train']['n']
    lb, ulb, info = ns['v13_split'](split_path, ds, k, n, 20, 1337, sel, Log())
    bad = MockDS(inv_dom, [k], k, set(lb) | {info['val_idxs'][0]}, False)
    try:
        ns['v13_check_and_filter'](info, bad, MockDS(inv_dom, list(names[ds]), k, set(ulb), False),
                                   MockDS(inv_dom, [k], k, set(info['val_idxs']), False), k, Log())
        raise SystemExit('NEGATIVE TEST FAILED: a labeled validation image was not caught')
    except AssertionError:
        pass
    vad = MockDS(inv_dom, [k], k, set(info['val_idxs'][1:]) | {lb[0]}, False)
    try:
        ns['v13_check_and_filter'](info, MockDS(inv_dom, [k], k, set(lb), False),
                                   MockDS(inv_dom, list(names[ds]), k, set(ulb), False), vad, k, Log())
        raise SystemExit('NEGATIVE TEST FAILED: a wrong validation set was not caught')
    except AssertionError:
        pass
    try:
        ns['v13_split'](split_path, ds, k, n + 1, 20, 1337, sel, Log())
        raise SystemExit('NEGATIVE TEST FAILED: a wrong data_num was not caught')
    except AssertionError:
        pass
    # [accept] sums on a pure-Python stand-in for tensors (same * and .sum(); numpy is not importable under -I)
    import random as _r

    class Arr:
        def __init__(self, v):
            self.v = list(v)

        def __mul__(self, o):
            return Arr(x * y for x, y in zip(self.v, o.v))

        def sum(self):
            return sum(self.v)

    rg = _r.Random(0)
    w = [Arr(rg.random() for _ in range(64)) for _ in range(3)]
    ob = [Arr(float(rg.random() > 0.3) for _ in range(64)) for _ in range(3)]
    corr = [Arr(float(rg.random() > 0.5) for _ in range(64)) for _ in range(3)]
    acc = {}
    ns['v13_accept_update'](acc, w, ob, corr, [2, 1, 2])
    ns['v13_accept_update'](acc, w, ob, corr, [2, 1, 2])
    for dc, ids in ((1, [1]), (2, [0, 2])):
        a_ = 2 * sum((w[i] * ob[i]).sum() for i in ids); n_ = 2 * sum(ob[i].sum() for i in ids)
        c_ = 2 * sum((w[i] * ob[i] * corr[i]).sum() for i in ids)
        assert abs(acc[dc][0] - a_) < 1e-9 and abs(acc[dc][1] - n_) < 1e-9 and abs(acc[dc][2] - c_) < 1e-9
    txt = ns['v13_accept_text'](acc)
    assert re.fullmatch(r'd1:share=[\d.]+,prec=[\d.]+,px=\d+ d2:share=[\d.]+,prec=[\d.]+,px=\d+', txt), txt
    assert ns['v13_accept_text']({3: [0.0, 10.0, 0.0]}) == 'd3:share=0.0000,prec=nan,px=10'
    return rows, txt


def main():
    ap = argparse.ArgumentParser()
    for k in ('v12', 'v13', 'split', 'inventory', 'seed_split'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    v12, v13 = open(a.v12, encoding='utf-8').read(), open(a.v13, encoding='utf-8').read()
    print(f'v12 sha256 {sha(a.v12)[:16]}  v13 sha256 {sha(a.v13)[:16]}  split {sha(a.split)[:16]}')
    assert sha(a.v12).startswith('915347736f4855da')
    ast.parse(v13)
    inserts, v12_lines = check_diff(v12, v13)
    hunks, new_names = check_hunks(inserts, v12_lines)
    n_ins = sum(n for _, n, _ in hunks)
    print(f'[1-2] v13 minus its {len(hunks)} marked regions ({n_ins} lines), with the 3 gate lines and the 1 branch '
          f'line reverted, equals v12 line for line')
    for j, n, kind in hunks:
        print(f'      v13 line {j:5d}  +{n:3d}  {kind}')
    print(f'      names introduced: {len(new_names)}; none rebinds a v12 name outside v13 functions')
    print(f'[3] defaults: {check_defaults(v13)}')
    spec = importlib.util.spec_from_file_location('seed_split_v12', a.seed_split)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ns = load_helpers(v13)
    rows, txt = check_helpers(ns, a.split, json.load(open(a.inventory)), mod.select_labeled_idxs)
    print('[4] split on the inventory, 16 domains x 3 seeds, mock datasets, negative tests: OK')
    for r in rows:
        print('      ' + r)
    print(f'      [accept] text example: {txt}')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
