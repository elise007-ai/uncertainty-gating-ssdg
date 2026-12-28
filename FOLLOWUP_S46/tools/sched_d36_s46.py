#!/usr/bin/env python3
"""
sched_d36_s46.py (S46e): runs a jobs_*.txt list on GPUs that another user shares. It replaces job_runner.py
for D-36 Phase 1 (pre-registration addendum A5). Stdlib only.

  python sched_d36_s46.py --selftest
  python sched_d36_s46.py --jobs jobs/jobs_D36p1.txt --session S46e --dry
  nohup python sched_d36_s46.py --jobs jobs/jobs_D36p1.txt --session S46e > console_logs/S46e/sched_nohup.txt 2>&1 &

Rules
* At most max_per_gpu (2) of our jobs on one GPU.
* Admission, checked every poll_s (300 s) and after every job end. A job of benchmark d starts on GPU g only if
      total - used - sum over our running jobs on g of max(0, peak[their benchmark] - their memory now)  >=  peak[d] + margin
  `used` comes from nvidia-smi, so it includes the other user's processes and every driver context. Our running
  jobs are held at their peak before they reach it. peak = the S46d probe peaks (MiB); margin = 2048 MiB.
* Order: the list order, but a job of the hold benchmark (MNMS) is not given to GPU 0 while a job of another
  benchmark is still waiting (MNMS is the only benchmark that fits GPU 1 beside the other user's job).
* Peaks only go up: if one of our jobs uses more than peak[d], peak[d] becomes that value (WARNING line).
* A failed job is recorded FAIL and is never retried or resumed (prereg rule 0.3; R-96); the others continue.
  Three jobs that fail within 2 minutes of launch stop all further launches (CASCADE).
* It never stops a process. Free memory below 1 GiB on a GPU is logged LOW; the admission rule then blocks it.
Writes console_logs/<session>/: sched_<list>.log, status_<list>.csv, mem_<list>.csv (memory of every GPU
process, every sample_s), peaks_<list>.csv (each finished job's own peak), <job>.console.log.
"""
import argparse, csv, hashlib, json, os, re, shlex, shutil, subprocess, sys, tempfile, threading, time

TRAIN = 'train_fourierfuse_v18_revision.py'
V13 = '12170d835b687166'
DATA_ROOT = {'prostate': '../../data/ProstateSlice', 'fundus': '../../data/Fundus',
             'MNMS': '../../data/mnms', 'BUSI': '../../data/Dataset_BUSI_with_GT'}
PEAK = {'prostate': 8828, 'fundus': 4750, 'MNMS': 3511, 'BUSI': 4649}   # S46d probes (INTAKE_S46d.md), MiB
LOCK = os.path.join('console_logs', 'job_runner.lock')                  # shared with job_runner.py (E-23)
CFG = dict(max_per_gpu=2, margin=2048, low=1024, poll_s=300.0, sample_s=30.0, stagger_s=60.0, fast_fail_s=120.0,
           hold_ds='MNMS', hold_gpu=0)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def num(x):
    try:
        return float(x)
    except ValueError:
        return -1.0


class Smi:
    """nvidia-smi, or a fake GPU directory in the self-test."""
    def __init__(self, fake=None):
        self.fake = fake

    def query(self):
        """({gpu: (used, total)}, [(gpu, pid, mib)])"""
        if self.fake:
            st = json.load(open(os.path.join(self.fake, 'state.json')))
            procs = [(int(g), pid, mib) for g, lst in st['other'].items() for pid, mib in lst]
            for f in os.listdir(self.fake):
                if f.startswith('mem_') and not f.endswith('.tmp'):
                    try:
                        g, mib = open(os.path.join(self.fake, f)).read().split()
                        procs.append((int(g), int(f[4:]), int(mib)))
                    except (ValueError, OSError):
                        pass
            return {g: (sum(m for gg, _, m in procs if gg == g), st['total']) for g in (0, 1)}, procs
        q = lambda arg: subprocess.run(['nvidia-smi', arg, '--format=csv,noheader,nounits'],
                                       capture_output=True, text=True, timeout=60).stdout
        gpus, uuid = {}, {}
        for l in q('--query-gpu=index,uuid,memory.used,memory.total').splitlines():
            p = [x.strip() for x in l.split(',')]
            if len(p) == 4:
                gpus[int(p[0])] = (int(num(p[2])), int(num(p[3])))
                uuid[p[1]] = int(p[0])
        procs = []
        for l in q('--query-compute-apps=gpu_uuid,pid,used_memory').splitlines():
            p = [x.strip() for x in l.split(',')]
            if len(p) == 3 and p[0] in uuid:
                procs.append((uuid[p[0]], int(p[1]), int(num(p[2]))))
        return gpus, procs

    def trainer_running(self):
        if self.fake:
            return ['fake trainer'] if os.path.exists(os.path.join(self.fake, 'trainer_running')) else []
        out = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout
        return [l.strip()[:120] for l in out.splitlines() if 'train_fourierfuse_v18' in l and 'ps -eo' not in l]


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, OSError):
        return False


def acquire_lock(lock):
    if os.path.exists(lock):
        try:
            opid = int(open(lock).read().split()[0])
        except Exception:
            opid = -1
        if opid > 0 and pid_alive(opid):
            print(f'[sched] STOP: another runner holds {lock} (pid {opid}). Not starting a second one.')
            sys.exit(3)
        print(f'[sched] stale lock from pid {opid} (not alive) -> replaced')
    os.makedirs(os.path.dirname(lock) or '.', exist_ok=True)
    with open(lock, 'w') as f:
        f.write(f'{os.getpid()} {now()} {os.getcwd()} sched_d36_s46\n')
    import atexit
    atexit.register(lambda: os.path.exists(lock) and open(lock).read().split()[0] == str(os.getpid())
                    and os.remove(lock))


def postflight(model, ds, name):
    d = os.path.join(model, ds, 'train_fourierfuse_v16', name)
    log = os.path.join(d, 'log.txt')
    if not os.path.exists(log):
        return False, 'no log.txt'
    txt = open(log, errors='replace').read()
    if 'TRAINING COMPLETE' not in txt:
        return False, 'no TRAINING COMPLETE'
    m = re.findall(r'best_avg=([\d.]+)', txt)
    if not m or float(m[-1]) <= 0:
        return False, 'best_avg missing or zero'
    pth = os.path.join(d, 'best_student.pth')
    if not (os.path.exists(pth) and os.path.getsize(pth) > 1 << 20):
        return False, 'best_student.pth missing/small'
    if not os.path.exists(os.path.join(d, 'run_config.json')):
        return False, 'run_config.json missing'
    warn = f' WARNING: {txt.count("non-finite")} non-finite-loss skips' if 'non-finite' in txt else ''
    return True, f'ok best_avg={m[-1]}{warn}'


def preflight(jobs, smi):
    p = []
    for ds in sorted({j['ds'] for j in jobs}):
        if not os.path.isdir(DATA_ROOT[ds]):
            p.append(f'data root missing for {ds}: {DATA_ROOT[ds]}')
    for f in (TRAIN, 'revision_modules.py', 'fourierfuse_v16_modules.py', 'val_split_s46.json'):
        if not os.path.exists(f):
            p.append(f'missing {f} in {os.getcwd()}')
    if os.path.exists(TRAIN) and hashlib.sha256(open(TRAIN, 'rb').read()).hexdigest()[:16] != V13:
        p.append(f'{TRAIN} is not v13 {V13}')
    if shutil.disk_usage('.').free / 1e9 < 20:
        p.append('less than 20 GB free on disk')
    tr = smi.trainer_running()
    if tr:
        p.append(f'a training process is already running: {tr[:2]}')
    try:
        gpus, _ = smi.query()
        if not gpus:
            p.append('nvidia-smi lists no GPU')
    except Exception as e:
        p.append(f'nvidia-smi failed: {e!r}')
    r = subprocess.run([sys.executable, 'revision_modules.py', '--selftest'], capture_output=True, text=True)
    if 'PASSED' not in r.stdout:
        p.append('revision_modules selftest failed')
    return p
class Tee:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1); self.out = sys.stdout

    def write(self, x):
        self.out.write(x); self.f.write(x)

    def flush(self):
        self.out.flush(); self.f.flush()


def append_csv(path, hdr, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(hdr)
        w.writerow(row)


class Sched:
    def __init__(self, jobs, smi, train, model, logdir, listname, cfg):
        self.q, self.run, self.res = list(jobs), {}, {}
        self.smi, self.train, self.model, self.logdir, self.cfg = smi, train, model, logdir, cfg
        self.peak, self.fast, self.abort, self.low, self.waitmsg = dict(PEAK), 0, False, set(), {}
        os.makedirs(logdir, exist_ok=True)
        self.status = os.path.join(logdir, f'status_{listname}.csv')
        self.peaks = os.path.join(logdir, f'peaks_{listname}.csv')
        mp = os.path.join(logdir, f'mem_{listname}.csv')
        new = not os.path.exists(mp)
        self.mf = open(mp, 'a', newline=''); self.mw = csv.writer(self.mf)
        if new:
            self.mw.writerow(['t', 'gpu', 'pid', 'mib', 'who'])

    def say(self, s):
        print(f'[sched {now()}] {s}', flush=True)

    def snapshot(self):
        gpus, procs = self.smi.query()
        t = f'{time.time():.1f}'
        for r in self.run.values():
            r['cur'] = 0                                   # a pid not listed yet is held at its full peak
        for g, pid, mib in procs:
            r = self.run.get(pid)
            self.mw.writerow([t, g, pid, mib, r['name'] if r else 'other'])
            if r:
                r['cur'] = mib; r['peak'] = max(r['peak'], mib)
                if mib > self.peak[r['ds']]:
                    self.say(f'WARNING: {r["name"]} uses {mib} MiB, above the {r["ds"]} peak '
                             f'{self.peak[r["ds"]]} -> the {r["ds"]} peak is raised to {mib}')
                    self.peak[r['ds']] = mib
        self.mf.flush()
        for g, (u, tot) in gpus.items():
            if tot - u < self.cfg['low'] and g not in self.low:
                self.say(f'LOW: GPU {g} has {tot - u} MiB free (< {self.cfg["low"]}); no launch there until it recovers')
                self.low.add(g)
            elif tot - u >= self.cfg['low']:
                self.low.discard(g)
        return gpus

    def est_free(self, g, gpus):
        used, tot = gpus[g]
        head = sum(max(0, self.peak[r['ds']] - r['cur']) for r in self.run.values() if r['gpu'] == g)
        return tot - used - head

    def pick(self, g, free):
        if sum(r['gpu'] == g for r in self.run.values()) >= self.cfg['max_per_gpu']:
            return None
        others = any(j['ds'] != self.cfg['hold_ds'] for j in self.q)
        for j in self.q:
            if g == self.cfg['hold_gpu'] and j['ds'] == self.cfg['hold_ds'] and others:
                continue
            if self.peak[j['ds']] + self.cfg['margin'] <= free:
                return j
        return None

    def admit(self, gpu_ids):
        gpus = self.snapshot()
        for g in gpu_ids:
            while g in gpus and not self.abort:
                free = self.est_free(g, gpus)
                j = self.pick(g, free)
                if j is None:
                    n = sum(r['gpu'] == g for r in self.run.values())
                    why = 'at the maximum' if n >= self.cfg['max_per_gpu'] else 'no waiting job fits'
                    if self.waitmsg.get(g) != (n, why):
                        self.say(f'GPU {g}: {n} of ours, {free} MiB free after reserves; {why}')
                        self.waitmsg[g] = (n, why)
                    break
                self.waitmsg.pop(g, None)
                self.q.remove(j); self.launch(j, g, free)
                time.sleep(self.cfg['stagger_s'])
                gpus = self.snapshot()

    def launch(self, j, g, free):
        argv = [sys.executable] + self.train + shlex.split(j['cmd']) + ['--gpu', str(g)]
        con = open(os.path.join(self.logdir, f'{j["name"]}.console.log'), 'w')
        con.write(f'# {now()}\n# {" ".join(argv)}\n'); con.flush()
        p = subprocess.Popen(argv, stdout=con, stderr=subprocess.STDOUT)
        self.run[p.pid] = dict(name=j['name'], ds=j['ds'], gpu=g, start=now(), t0=time.time(), p=p, con=con, cur=0, peak=0)
        self.say(f'START {j["name"]} on GPU {g} (pid {p.pid}); {free} MiB free after reserves, '
                 f'needs {self.peak[j["ds"]]} + {self.cfg["margin"]}')

    def reap(self):
        ended = 0
        for pid, r in list(self.run.items()):
            rc = r['p'].poll()
            if rc is None:
                continue
            r['con'].close(); del self.run[pid]; ended += 1
            ok, why = postflight(self.model, r['ds'], r['name'])
            v = 'PASS' if rc == 0 and ok else 'FAIL'
            self.res[r['name']] = v
            append_csv(self.status, ['job', 'dataset', 'gpu', 'start', 'end', 'exit_code', 'postflight', 'detail', 'peak_mib'],
                       [r['name'], r['ds'], r['gpu'], r['start'], now(), rc, v, why, r['peak']])
            append_csv(self.peaks, ['job', 'dataset', 'gpu', 'peak_mib', 'probe_peak_mib'],
                       [r['name'], r['ds'], r['gpu'], r['peak'], PEAK[r['ds']]])
            self.say(f'{v} {r["name"]} GPU {r["gpu"]} rc={rc} peak {r["peak"]} MiB: {why}')
            if v == 'FAIL' and time.time() - r['t0'] < self.cfg['fast_fail_s']:
                self.fast += 1
                if self.fast >= 3 and not self.abort:
                    self.abort = True
                    self.say(f'CASCADE: 3 jobs failed within {self.cfg["fast_fail_s"]:.0f} s of launch -> no further '
                             f'launches; the running jobs go on. Read {r["name"]}.console.log before anything else.')
            elif v == 'PASS':
                self.fast = 0
        return ended

    def loop(self, gpu_ids):
        last = 0.0
        while (self.q and not self.abort) or self.run:
            try:
                ended = self.reap()
                if self.q and not self.abort and (ended or time.time() - last >= self.cfg['poll_s']):
                    self.admit(gpu_ids); last = time.time()
                else:
                    self.snapshot()
            except Exception as e:                         # a failed nvidia-smi call must not kill the scheduler
                self.say(f'nvidia-smi or bookkeeping error, retried at the next sample: {e!r}')
            time.sleep(self.cfg['sample_s'])
        for j in self.q:
            self.res[j['name']] = 'NOT STARTED'
        self.mf.close()
        return self.res
def split_todo(jobs, model):
    """(to run, held, complete). A run folder that exists but is not complete is held: never wiped or resumed."""
    todo, held, done = [], [], []
    for j in jobs:
        ok, why = postflight(model, j['ds'], j['name'])
        if ok:
            done.append((j['name'], why))
        elif os.path.exists(os.path.join(model, j['ds'], 'train_fourierfuse_v16', j['name'])):
            held.append(j['name'])
        else:
            todo.append(j)
    return todo, held, done


FAKE = r'''
import json, os, sys, time
a = sys.argv[1:]
g = lambda f: a[a.index(f) + 1]
fake, model = os.environ['SCHED_FAKE'], os.environ['SCHED_MODEL']
st = json.load(open(os.path.join(fake, 'state.json')))
ds, name, gpu = g('--dataset'), g('--save_name'), g('--gpu')
mf = os.path.join(fake, 'mem_%d' % os.getpid())
def mem(m):
    open(mf + '.tmp', 'w').write('%s %d' % (gpu, m)); os.replace(mf + '.tmp', mf)
if name in st['fail']:
    sys.exit(1)
mem(300); time.sleep(st['ramp']); mem(st['mib'][ds]); time.sleep(st['hold'])
d = os.path.join(model, ds, 'train_fourierfuse_v16', name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, 'log.txt'), 'w').write('[t] [epoch 1] best_avg=0.5000 @ iter 10\n[t] TRAINING COMPLETE\n')
open(os.path.join(d, 'best_student.pth'), 'wb').write(b'0' * (2 << 20))
open(os.path.join(d, 'run_config.json'), 'w').write('{}')
os.remove(mf)
'''


def mkjob(name, ds):
    return dict(name=name, ds=ds, cmd=f'--dataset {ds} --save_name {name}')


def scenario(tag, jobs, mib, other, cfg_over=None, fail=(), during=None):
    """Runs the scheduler on fake GPUs. Returns (sched, results, launch events, status rows)."""
    root = tempfile.mkdtemp(prefix=f'sched_{tag}_')
    fake, model, logdir = (os.path.join(root, x) for x in ('fake', 'model', 'logs'))
    os.makedirs(fake)
    st = dict(mib=mib, other={str(g): v for g, v in other.items()}, total=24576, ramp=0.4, hold=1.2, fail=list(fail))
    json.dump(st, open(os.path.join(fake, 'state.json'), 'w'))
    open(os.path.join(root, 'fake_train.py'), 'w').write(FAKE)
    os.environ.update(SCHED_FAKE=fake, SCHED_MODEL=model)
    cfg = dict(CFG, poll_s=0.5, sample_s=0.05, stagger_s=0.1, fast_fail_s=60.0)
    cfg.update(cfg_over or {})
    ev = []

    class T(Sched):
        def launch(self, j, g, free):
            ev.append(dict(t=time.time(), name=j['name'], ds=j['ds'], gpu=g,
                           n_before=sum(r['gpu'] == g for r in self.run.values()), waiting=[x['ds'] for x in self.q], free=free,
                           running=[r['ds'] for r in self.run.values() if r['gpu'] == g]))
            super().launch(j, g, free)
    s = T(jobs, Smi(fake), [os.path.join(root, 'fake_train.py')], model, logdir, 'jobs_t', cfg)
    if during:
        threading.Thread(target=during, args=(fake, st), daemon=True).start()
    out = sys.stdout; sys.stdout = open(os.devnull, 'w')
    try:
        res = s.loop([0, 1])
    finally:
        sys.stdout.close(); sys.stdout = out
    status = list(csv.DictReader(open(s.status))) if os.path.exists(s.status) else []
    shutil.rmtree(root, ignore_errors=True)
    return s, res, ev, status


def selftest():
    ok = True

    def check(c, msg):
        nonlocal ok
        print(('  ok   ' if c else '  FAIL ') + msg)
        ok &= bool(c)
    M, O1 = dict(PEAK), {1: [[2675650, 18046]]}
    J = lambda spec: [mkjob(f'{ds}_{i}', ds) for i, ds in enumerate(spec)]
    allpass = lambda res, n: len(res) == n and all(v == 'PASS' for v in res.values())
    print('[selftest] A: GPU 0 empty; the other user holds 18,046 MiB on GPU 1')
    s, res, ev, st = scenario('A', J(['prostate'] * 3 + ['fundus', 'BUSI', 'MNMS', 'MNMS']), M, O1)
    check(allpass(res, 7), f'all 7 jobs PASS: {res}')
    check(all(e['n_before'] < 2 for e in ev), 'never more than 2 of ours on one GPU')
    check(all(e['ds'] == 'MNMS' and e['n_before'] == 0 for e in ev if e['gpu'] == 1),
          'GPU 1 takes only M&Ms, one at a time (BUSI would need 6,697 of 6,530 MiB)')
    check(not any(e['gpu'] == 0 and e['ds'] == 'MNMS' and set(e['waiting']) - {'MNMS'} for e in ev),
          'GPU 0 takes no M&Ms job while another benchmark waits')
    check(any(e['gpu'] == 0 and e['ds'] == 'prostate' and e['running'] == ['prostate'] for e in ev),
          'GPU 0 runs two Prostate jobs together')
    check(all(e['free'] >= M[e['ds']] + CFG['margin'] for e in ev), 'every launch had its peak + 2,048 MiB free')
    check(len(st) == 7 and all(int(r['peak_mib']) == M[r['dataset']] for r in st), 'each status row carries its own peak')
    print('[selftest] B: the other user holds 8,000 MiB on GPU 0 (room for one Prostate job)')
    s, res, ev, st = scenario('B', J(['prostate', 'prostate', 'fundus', 'BUSI']), M, {0: [[11, 8000]], 1: [[12, 18046]]})
    check(allpass(res, 4), f'all 4 jobs PASS: {res}')
    check(not any(e['gpu'] == 0 and e['ds'] == 'prostate' and 'prostate' in e['running'] for e in ev),
          'never two Prostate jobs together on GPU 0')
    check(any(e['gpu'] == 0 and e['running'] == ['prostate'] for e in ev), 'the slot beside the Prostate job goes to a smaller job')

    def leave(fake, st):
        time.sleep(1.0)
        for _ in range(100):
            try:
                with open(os.path.join(fake, 'new.json'), 'w') as f:
                    json.dump(dict(st, other={}), f)
                os.replace(os.path.join(fake, 'new.json'), os.path.join(fake, 'state.json'))
                return
            except OSError:
                time.sleep(0.05)
    print('[selftest] C: the GPU 1 job of the other user ends during the run')
    s, res, ev, st = scenario('C', J(['prostate'] * 4 + ['fundus'] * 2), M, O1, during=leave)
    check(allpass(res, 6), f'all 6 jobs PASS: {res}')
    check(any(e['gpu'] == 1 and e['ds'] != 'MNMS' for e in ev), 'GPU 1 takes other benchmarks once its memory frees')
    print('[selftest] D: one job fails')
    s, res, ev, st = scenario('D', J(['fundus'] * 4), M, O1, fail=('fundus_1',))
    check(res.get('fundus_1') == 'FAIL' and sum(e['name'] == 'fundus_1' for e in ev) == 1,
          'the failed job is FAIL and is not retried')
    check(sum(v == 'PASS' for v in res.values()) == 3, 'the other three PASS')
    print('[selftest] E: four jobs fail at launch')
    s, res, ev, st = scenario('E', J(['fundus'] * 6), M, O1, fail=tuple(f'fundus_{i}' for i in range(4)))
    check(s.abort and res.get('fundus_4') == res.get('fundus_5') == 'NOT STARTED',
          'three fast failures stop further launches (CASCADE)')
    print('[selftest] F: a job uses more than its probe peak')
    s, res, ev, st = scenario('F', J(['prostate', 'prostate']), dict(M, prostate=9500), O1)
    check(s.peak['prostate'] == 9500 and PEAK['prostate'] == 8828 and allpass(res, 2),
          'the Prostate peak is raised to 9,500 MiB for later admissions')
    print('[selftest] G: only M&Ms jobs left')
    s, res, ev, st = scenario('G', J(['MNMS'] * 3), M, O1)
    check(allpass(res, 3) and any(e['gpu'] == 0 for e in ev), 'GPU 0 takes M&Ms jobs when nothing else waits')
    print('[selftest] H: complete, half-done and new run folders')
    root = tempfile.mkdtemp(prefix='sched_H_')
    d = os.path.join(root, 'BUSI', 'train_fourierfuse_v16')
    for n in ('done', 'half'):
        os.makedirs(os.path.join(d, n))
    open(os.path.join(d, 'done', 'log.txt'), 'w').write('best_avg=0.5 TRAINING COMPLETE')
    open(os.path.join(d, 'done', 'best_student.pth'), 'wb').write(b'0' * (2 << 20))
    open(os.path.join(d, 'done', 'run_config.json'), 'w').write('{}')
    open(os.path.join(d, 'half', 'log.txt'), 'w').write('iter 500')
    todo, held, done = split_todo([mkjob(n, 'BUSI') for n in ('done', 'half', 'new')], root)
    check([j['name'] for j in todo] == ['new'] and held == ['half'] and [n for n, _ in done] == ['done'],
          'complete run skipped, half-done folder held (never wiped or resumed), new run queued')
    shutil.rmtree(root, ignore_errors=True)
    print('[sched_d36] self-test ' + ('PASSED' if ok else 'FAILED'))
    return ok


def load_jobs(path):
    jobs = []
    for line in open(path):
        if line.strip() and not line.startswith('#'):
            name, ds, cmd = line.rstrip('\n').split('\t')
            assert ds in PEAK, ds
            jobs.append(dict(name=name, ds=ds, cmd=cmd))
    assert len({j['name'] for j in jobs}) == len(jobs), 'repeated job name'
    return jobs


def main():
    if '--selftest' in sys.argv:
        sys.exit(0 if selftest() else 1)
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True); ap.add_argument('--session', required=True)
    ap.add_argument('--gpus', default='0,1'); ap.add_argument('--model', default='../model')
    ap.add_argument('--dry', action='store_true', help='preflight and the first placement only; launches nothing')
    a = ap.parse_args()
    gpu_ids = [int(g) for g in a.gpus.split(',')]
    listname = os.path.splitext(os.path.basename(a.jobs))[0]
    logdir = os.path.join('console_logs', a.session); os.makedirs(logdir, exist_ok=True)
    smi = Smi()
    todo, held, done = split_todo(load_jobs(a.jobs), a.model)   # a half-done folder is held, never wiped or resumed
    for n, why in done:
        print(f'[sched] skip {n}: already complete ({why})')
    if not a.dry:
        acquire_lock(LOCK)
        sys.stdout = sys.stderr = Tee(os.path.join(logdir, f'sched_{listname}.log'))
    print(f'[sched] {now()} cwd={os.getcwd()} list={a.jobs} gpus={gpu_ids} peaks={PEAK} cfg={CFG}')
    print(f'[sched] {len(todo)} to run; {len(held)} have a run folder but are not complete and are NOT '
          f'relaunched: {held}')
    probs = preflight(todo, smi)
    if probs:
        print('[sched] PREFLIGHT FAILED:\n  - ' + '\n  - '.join(probs)); sys.exit(2)
    print('[sched] preflight GREEN')
    s = Sched(todo, smi, [TRAIN], a.model, logdir, listname, CFG)
    if a.dry:
        gpus = s.snapshot()
        for g in gpu_ids:
            f = s.est_free(g, gpus) if g in gpus else None
            j = s.pick(g, f) if f is not None else None
            print(f'[dry] GPU {g}: {f} MiB free; first job now: {j["name"] if j else "none fits"}')
        print(f'[dry] {len(todo)} jobs queued, first {todo[0]["name"] if todo else "-"}; nothing launched')
        return
    res = s.loop(gpu_ids)
    n = sum(v == 'PASS' for v in res.values())
    print(f'[sched] DONE: {n}/{len(res)} PASS. status: {s.status}')
    bad = [k for k, v in res.items() if v != 'PASS']
    if bad:
        print('[sched] not PASS: ' + ', '.join(f'{k} {res[k]}' for k in bad)); sys.exit(1)


if __name__ == '__main__':
    main()
