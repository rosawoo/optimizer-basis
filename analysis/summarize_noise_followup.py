"""Regenerate results/noise_followup/runs.csv (exploratory follow-up).
Final logged values per run; At is recomputed from the saved final W with the exact Haar null."""
import csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'audit'))
from geometry import at_exact

D = sys.argv[1] if len(sys.argv) > 1 else 'results/noise_followup'
rows = []
for fn in sorted(glob.glob(f'{D}/*.jsonl')):
    z = np.load(fn.replace('.jsonl', '__W.npz'))
    for k, line in enumerate(open(fn)):
        r = json.loads(line)
        assert int(z['seed'][k]) == r['seed'] and str(z['arm'][k]) == r['arm'] and float(z['lr'][k]) == r['lr']
        L = r['logs'][-1]
        rows.append(dict(cid=r['cid'], lr=r['lr'], arm=r['arm'], seed=r['seed'], At=float(at_exact(z['W'][k])), test_loss=L['test_loss'],
                         train_loss=L['train_loss'], nfunc=int(L['nfunc']),
                         upd_mean=float(np.mean([l['upd_mean'] for l in r['logs'] if l['t'] > 0]))))
rows.sort(key=lambda r: (r['cid'], r['lr'], r['seed'], r['arm']))
out = sys.argv[2] if len(sys.argv) > 2 else f'{D}/runs.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows ->', out)
