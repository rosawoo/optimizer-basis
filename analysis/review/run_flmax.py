"""Geometry ceiling FL_max (31 restarts; numerical lower bound) for Study 2 (all 720 L-TMS runs) and
Study W final weights. Output: results/review/flmax_study2.csv, results/review/flmax_width.csv.
Columns: At (normalized alignment, exact null), At_max (normalized ceiling), rel = At / At_max
(fraction of the available alignment realized; NaN when At_max < 0.05)."""
import glob, json, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.review.flmax import fl_max
from analysis.audit.geometry import at_exact, f_exact, rep_norm, pair_stats


def one(args):
    torch.set_num_threads(1)
    meta, W = args
    W = W.astype(np.float64)
    if not np.isfinite(W).all():
        return dict(meta, At=np.nan, At_max=np.nan)
    f0 = f_exact(W.shape[0])
    v, _ = fl_max(W, restarts=31, seed=int(meta.get('seed', 0)))
    am = (v - f0) / (1 - f0)
    a = at_exact(W)
    return dict(meta, At=a, At_max=am, rel=a / am if am >= 0.05 else np.nan,
                antipodal_pairs=pair_stats(W)['antipodal_pairs'], nrep=int(rep_norm(W).sum()))


def jobs_study2():
    for p in sorted(glob.glob('results/confirm/C*__W.npz')):
        name = os.path.basename(p)[:-len('__W.npz')]
        recs = [json.loads(l) for l in open(f'results/confirm/{name}.jsonl')]
        Z = np.load(p)
        for k, r in enumerate(recs):
            arm = r['arm'] + ('_rotH' if r['rot'] else '') + ('_fixed' if r['fixed'] else '')
            yield dict(cid=r['cid'], arm=arm, lr=r['lr'], T=r['cfg']['T'], B=r['cfg']['B'], seed=r['seed']), Z['W'][k]


def jobs_width():
    for p in sorted(glob.glob('results/width/*__W.npz')):
        recs = [json.loads(l) for l in open(p.replace('__W.npz', '.jsonl'))]
        Z = np.load(p)
        for k, r in enumerate(recs):
            meta = {kk: r[kk] for kk in r if kk not in ('logs',) and not isinstance(r[kk], (list, dict))}
            if 'seed' in Z:
                assert int(Z['seed'][k]) == r['seed']
            yield meta, Z['W'][k]


if __name__ == '__main__':
    import multiprocessing as mp
    which = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    os.makedirs('results/review', exist_ok=True)
    J = list(jobs_study2() if which == 'study2' else jobs_width())
    with mp.get_context('fork').Pool(w) as pool:
        rows = pool.map(one, J, chunksize=4)
    pd.DataFrame(rows).to_csv(f'results/review/flmax_{which}.csv', index=False)
    print('done', which, len(rows))
