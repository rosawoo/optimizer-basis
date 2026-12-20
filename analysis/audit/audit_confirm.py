"""AUDIT (2026-12-20/21, post hoc, not preregistered) of the confirmatory study's saved data.

Inputs (unchanged originals): results/confirm/*.jsonl and results/confirm/*__W.npz.
Output: results/audit/confirm_runs.csv  (one row per L-TMS run, every seed, no exclusions)
        results/audit/confirm_audit.json (cell summaries, contrasts, sensitivity analyses)

New quantities relative to the original analysis:
- loss on a COMMON independent probe set (65,536 samples per configuration, Generator seed
  777000+config index, shared by every model of that configuration). The original per-run
  probe loss used a different probe batch for each slot.
- functional feature coverage, neuron selectivity, antipodal pairs (analysis/audit/geometry.py).
"""
import glob, json, os, sys, csv
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.audit.geometry import all_metrics, ltms_loss, sample

D = 'results/confirm'
OUT = 'results/audit'
CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C3': (80, 20, 0.99, 0.97),
           'C4': (40, 10, 0.95, 0.97), 'C5': (40, 10, 0.99, 1.0), 'C6': (40, 20, 0.95, 1.0)}


def main(nrot=128):
    os.makedirs(OUT, exist_ok=True)
    probes = {}
    for i, (c, (n, m, S, imp)) in enumerate(CONFIGS.items()):
        probes[c] = sample(n, S, 65536, np.random.default_rng(777000 + i))
    rows = []
    for p in sorted(glob.glob(f'{D}/C*.jsonl')):
        name = os.path.basename(p)[:-6]
        recs = [json.loads(l) for l in open(p)]
        Z = np.load(f'{D}/{name}__W.npz')
        c = recs[0]['cid']
        n, m, S, imp = CONFIGS[c]
        iw = imp ** np.arange(n)
        for k, r in enumerate(recs):
            assert abs(Z['lr'][k] - r['lr']) < 1e-12 and Z['seed'][k] == r['seed']
            W, b = Z['W'][k].astype(np.float64), Z['b'][k].astype(np.float64)
            fin = np.isfinite(W).all()
            row = dict(job=name, cid=c, arm=r['arm'] + ('_rotH' if r['rot'] else '') + ('_fixed' if r['fixed'] else ''),
                       lr=r['lr'], T=r['cfg']['T'], B=r['cfg']['B'], seed=r['seed'],
                       At_logged=r['logs'][-1]['At'], loss_logged=r['logs'][-1]['loss'],
                       nrep_logged=r['logs'][-1]['nrep'], z_phi=r.get('z_phi', np.nan))
            if fin:
                rng = np.random.default_rng(91000 + k)
                g = all_metrics(W, b, rng, nrot)
                g.pop('per_axis')
                row.update(g)
                row['loss_common'] = ltms_loss(W, b, probes[c], iw)
            rows.append(row)
        print('done', name, flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(f'{OUT}/confirm_runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
