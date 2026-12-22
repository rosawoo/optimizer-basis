"""Fixed-conjugation replay control (exploratory). Usage: python scripts/run_conj_replay.py [workers]
Checkpoints 7600-7607 (new), C2, C6, C1 -> results/rev6_conj/{cid}__s{seed}.json; then summary.json."""
import json, os, sys, glob, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, torch
CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}


def run(job):
    from src.tms import Cfg
    from src.conj_replay import run_conj
    torch.set_num_threads(1)
    if os.path.exists(job['out']): return
    n, m, S, imp = CONFIGS[job['cid']]; t0 = time.time()
    rows = run_conj(Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512), job['seed'])
    json.dump(dict(rows=rows, wall=time.time() - t0), open(job['out'], 'w'))
    print('done', job['out'], f'{time.time() - t0:.0f}s', flush=True)


def summarize():
    from analysis.audit.geometry import f_exact
    out = {}; g = np.random.default_rng(0)
    for cid, (n, m, S, imp) in CONFIGS.items():
        f = f_exact(m); rows = []
        for p in sorted(glob.glob(f'results/rev6_conj/{cid}__s*.json')):
            rows += json.load(open(p))['rows']
        if not rows: continue
        seeds = sorted(set(r['seed'] for r in rows))
        A = lambda x: (x - f) / (1 - f)
        def per(key):
            return np.array([np.mean([A(r[key]) - A(r['FL0']) for r in rows if r['seed'] == s]) for s in seeds])
        res = {}
        for k in ('adam', 'orig', 'conj', 'fresh'):
            v = per(f'FL_{k}'); b = v[g.integers(0, len(v), (10000, len(v)))].mean(1)
            res[f'dA_{k}'] = dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
        for k in ('orig', 'conj', 'fresh'):
            res[f'wlen_{k}'] = float(np.mean([r[f'wlen_{k}'] for r in rows]))
        res['gen_len'] = float(np.mean([r['gen_len'] for r in rows]))
        out[cid] = res
    json.dump(out, open('results/rev6_conj/summary.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    import multiprocessing as mp
    if sys.argv[1:2] == ['summary']:
        summarize(); sys.exit()
    os.makedirs('results/rev6_conj', exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    J = [dict(cid=c, seed=s, out=f'results/rev6_conj/{c}__s{s}.json') for c in ['C2', 'C6', 'C1'] for s in range(7600, 7608)]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    summarize()
