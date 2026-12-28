"""Read run_config.json of every run in the two follow-up archives and tabulate settings that matter for the
teacher BN mode, EMA, scoring and evaluation. Reads only JSON; decodes no image; runs no archived code."""
import io, json, sys, zipfile, collections
counts = collections.defaultdict(collections.Counter)
n = 0
for arc in sys.argv[1:]:
    z = zipfile.ZipFile(arc)
    for name in z.namelist():
        if not name.endswith('.zip'):
            continue
        part = zipfile.ZipFile(io.BytesIO(z.read(name)))
        for m in part.namelist():
            if m.endswith('run_config.json') and '/v19' in m:
                c = json.loads(part.read(m))
                c = c.get('args', c)
                n += 1
                for k in ('num_eval_iter', 'resume', 'mc_dropout_p', 'test_bs', 'ema_decay', 'img_size',
                          'swad_bn_recalib_batches', 'deterministic', 'amp', 'method', 'dataset'):
                    counts[k][str(c.get(k))] += 1
print('runs', n)
for k, v in counts.items():
    print(k, dict(v))
