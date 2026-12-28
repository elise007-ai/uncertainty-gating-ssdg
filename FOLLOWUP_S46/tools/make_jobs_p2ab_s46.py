"""Phase 2 in two batches (prereg addendum A6, 2026-12-20).
Writes jobs_D36p2a.txt (Stages A and B, seeds 42 and 2024, 24 runs) and jobs_D36p2b.txt (Stage D1, 48 runs).
Every line is copied unchanged from the registered jobs_D36p2.txt, in its order; nothing is generated anew.
Also estimates the run-hours of each batch from the measured Phase 1 hours of the same arm (seed 1337).
usage: python -I make_jobs_p2ab_s46.py <jobs_D36p1.txt> <jobs_D36p2.txt> <status_jobs_D36p1.csv> <out_dir>
"""
import csv, datetime, hashlib, os, re, sys

P1_SHA, P2_SHA = 'fc0c419496d83058', '3c493bd037c0c13d'
p1f, p2f, stf, out = sys.argv[1:5]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
assert sha(p1f)[:16] == P1_SHA, 'jobs_D36p1.txt is not the registered list'
assert sha(p2f)[:16] == P2_SHA, 'jobs_D36p2.txt is not the registered list'
rd = lambda p: [l.rstrip('\n') for l in open(p, encoding='utf-8') if l.strip() and not l.startswith('#')]
p1, p2 = rd(p1f), rd(p2f)
assert len(p1) == 54 and len(p2) == 108
NAME = re.compile(r'^v19(A|B|C|D1|D2|D3)_(\w+?)_(.+)_s(1337|42|2024)$')
def key(line):
    m = NAME.match(line.split('\t')[0]); assert m, line[:80]
    return m.group(1), m.group(2) + '_' + m.group(3), m.group(4)
by1 = {key(l)[1]: l for l in p1}
for l in p2:                                  # each Phase 2 line is its Phase 1 line with only seed and name changed
    st, arm, s = key(l)
    assert s in ('42', '2024')
    assert l == by1[arm].replace('_s1337', f'_s{s}').replace('--seed 1337', f'--seed {s}'), arm
batches = {'jobs_D36p2a.txt': ('A', 'B'), 'jobs_D36p2b.txt': ('D1',)}
want = {'jobs_D36p2a.txt': 24, 'jobs_D36p2b.txt': 48}
hours = {}
for r in csv.DictReader(open(stf, encoding='utf-8')):
    f = lambda t: datetime.datetime.strptime(t, '%Y-%m-%d %H:%M:%S')
    assert r['postflight'] == 'PASS', r['job']
    hours[key(r['job'])[1]] = (f(r['end']) - f(r['start'])).total_seconds() / 3600
assert len(hours) == 54
os.makedirs(out, exist_ok=True)
for fn, stages in batches.items():
    L = [l for l in p2 if key(l)[0] in stages]          # file order kept: seed 42 block, then seed 2024 block
    assert len(L) == want[fn], (fn, len(L))
    arms = {key(l)[1] for l in L}
    assert arms == {key(l)[1] for l in p1 if key(l)[0] in stages}, 'arms differ from Phase 1'
    assert all(sum(key(l)[1] == a for l in L) == 2 for a in arms), 'each arm needs seeds 42 and 2024 once'
    with open(os.path.join(out, fn), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    cnt = {}
    for l in L:
        cnt[l.split('\t')[1]] = cnt.get(l.split('\t')[1], 0) + 1
    rh = sum(hours[key(l)[1]] for l in L)
    print(f'[p2ab] wrote {fn}: {len(L)} lines {cnt}, sha256 {sha(os.path.join(out, fn))[:16]}; '
          f'{rh:.1f} run-hours at the Phase 1 hours of the same arms')
rest = [l for l in p2 if key(l)[0] in ('D2', 'C', 'D3')]
print(f'[p2ab] not launched at seeds 42 and 2024 (A6): {len(rest)} lines, stages D2, C, D3')
assert len(rest) == 108 - 24 - 48
print('[p2ab] ALL ASSERTIONS PASSED')
