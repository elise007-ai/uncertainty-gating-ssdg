# collect_d36_s46.py (S46e): collect_sendback_rev.py (31999eaff3578c83) plus split_v13.json and code/*.json of each run.
#!/usr/bin/env python3
"""
collect_sendback_rev.py v2 (S08) — bundles every small artefact of the revision runs into zip parts
with a MANIFEST.txt (path, bytes, sha256). No checkpoints.

  python collect_sendback_rev.py --session S08 --out ../BSPC_sendback_S08_$(date +%F).zip --exclude_held HELD_MANIFEST_S08.txt

Contents: console_logs/** (all sessions), jobs/, diag_out/, spectral_out/, and for every run dir under
../model/*/train_fourierfuse_v16/ that matches --runs_regex: log.txt, run_config.json, split.json, code/*.py.

v2 (S08):
  --exclude_held <manifest>   a "path<TAB>bytes<TAB>sha256" list of files the analyst already holds
                              (shipped in the tools zip). A file whose path AND sha256 match is NOT packed;
                              a changed file (e.g. a log that grew) or a new file IS packed. The skipped
                              files are listed in SKIPPED_HELD.txt (path, sha256) so the zip still asserts
                              the full state of the tree. Nothing is ever skipped by name alone.
  --split_mb 24               the output is written as parts <stem>_pNofM.zip, each below this size
                              (protocol R-19 as amended S08: every zip < 25 MB). A single part gets no suffix.
Every part carries MANIFEST.txt (its own files) and PARTS_MANIFEST.txt (what is in which part).
"""
import argparse, glob, hashlib, os, re, zipfile


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def read_held(path):
    held = {}
    if not path:
        return held
    for line in open(path, errors='replace'):
        parts = line.rstrip('\n').split('\t')
        if len(parts) == 3 and len(parts[2]) == 64:
            held[parts[0]] = parts[2]
    return held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='S01'); ap.add_argument('--out', required=True)
    ap.add_argument('--runs_regex', default='v18|adaptive_cmp|fixmatch_s|daep_s|v16_.*_s1337')
    ap.add_argument('--exclude_held', default='', help='manifest of files already held by the analyst (path, bytes, sha256)')
    ap.add_argument('--split_mb', type=float, default=24.0, help='max size of one output part in MB (0 = never split)')
    a = ap.parse_args()
    files = []
    for d in ('console_logs', 'jobs', 'diag_out', 'spectral_out'):   # all sessions' consoles (small)
        for f in glob.glob(os.path.join(d, '**', '*'), recursive=True):
            if os.path.isfile(f) and not f.endswith(('.npz.tmp',)):
                files.append((f, f))
    rx = re.compile(a.runs_regex)
    for run in sorted(glob.glob('../model/*/train_fourierfuse_v16/*/')):
        run = run.replace(os.sep, '/')   # no-op on Linux; lets the CPU test run on Windows
        name = os.path.basename(run.rstrip('/'))
        if not rx.search(name):
            continue
        ds = run.split('/')[2]
        for fn in ('log.txt', 'run_config.json', 'split.json', 'split_v13.json'):   # D-36: split_v13.json (A3)
            p = os.path.join(run, fn)
            if os.path.exists(p):
                files.append((p, f'runs/{ds}/{name}/{fn}'))
        for p in sorted(glob.glob(os.path.join(run, 'code', '*.py')) + glob.glob(os.path.join(run, 'code', '*.json'))):   # D-36: code/val_split_s46.json
            files.append((p, f'runs/{ds}/{name}/code/{os.path.basename(p)}'))
    held = read_held(a.exclude_held)
    pack, skipped = [], []
    for src, arc in files:
        h = sha(src)
        if arc in held and held[arc] == h:
            skipped.append(f"{arc}\t{h}")
        else:
            pack.append((src, arc, h, os.path.getsize(src)))
    print(f"[collect] {len(files)} files in tree; {len(skipped)} unchanged and already held (skipped); {len(pack)} to pack")
    stem = a.out[:-4] if a.out.endswith('.zip') else a.out
    limit = a.split_mb * 1e6 if a.split_mb > 0 else float('inf')
    parts, cur, cur_bytes = [], [], 0
    for item in pack:                                  # greedy split on UNCOMPRESSED size (conservative)
        if cur and cur_bytes + item[3] > limit:
            parts.append(cur); cur, cur_bytes = [], 0
        cur.append(item); cur_bytes += item[3]
    if cur or not parts:
        parts.append(cur)
    names = [f"{stem}.zip"] if len(parts) == 1 else [f"{stem}_p{i + 1}of{len(parts)}.zip" for i in range(len(parts))]
    parts_manifest = [f"BSPC sendback session {a.session}: {len(parts)} part(s); extract every part into one folder."]
    for n, items in zip(names, parts):
        parts_manifest.append(f"{os.path.basename(n)}: {len(items)} files, first {items[0][1] if items else '-'}")
    for n, items in zip(names, parts):
        lines = [f"{arc}\t{size}\t{h}" for _, arc, h, size in items]
        with zipfile.ZipFile(n, 'w', zipfile.ZIP_DEFLATED) as z:
            for src, arc, _, _ in items:
                z.write(src, arc)
            z.writestr('MANIFEST.txt', '\n'.join(lines) + '\n')
            z.writestr('PARTS_MANIFEST.txt', '\n'.join(parts_manifest) + '\n')
            z.writestr('SKIPPED_HELD.txt', (f"# {len(skipped)} files identical to the analyst's held copies; not packed\n"
                                            + '\n'.join(skipped) + '\n'))
        mb = os.path.getsize(n) / 1e6
        print(f"[collect] {len(items)} files -> {n} ({mb:.1f} MB){'  ** OVER 25 MB, split by hand **' if mb > 25 else ''}")
    print("[collect] send every part listed above")


if __name__ == '__main__':
    main()
