"""Transfer test in a second exactly symmetric model (exploratory; plans/PROTOCOL_v4.md Part C).
Usage: python scripts/run_untied.py {run|analyze}
run:     seeds 9800-9815 (C2 shape: n=40, m=20, S=0.99, imp 0.97), 2 seeds per job -> results/untied/*.npz
analyze: results/untied/copies.csv, summary.json
Metrics per copy (reference = the same copy at continuation step 0):
  A_enc  normalised localisation of encoder columns E[:, i] (exact f(m); represented: column-norm rule)
  A_dec  same for decoder rows D[i, :]
  nE, nD Frobenius norms; prod  ||D_t E_t - D_0 E_0||_F / ||D_0 E_0||_F; pred relative prediction drift on
  16,384 probe samples (Generator(424242)); loss; nfunc (xhat_i(e_i) >= 0.5)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

SEEDS = list(range(9800, 9816))
SNAPS = (0, 1000, 3000, 6000, 12000)


def run(job):
    from src.tms import Cfg
    from src.untied import train_base, continue_untied
    torch.set_num_threads(1)
    cfg = Cfg(n=40, m=20, S=0.99, imp=0.97, B=512)
    base = train_base(cfg, job['seeds'])
    r = continue_untied(cfg, job['seeds'], base, snap_t=SNAPS)
    out = f"results/untied/s{job['seeds'][0]}.npz"
    np.savez_compressed(out, t=np.array([s[0] for s in r['snaps']]), E=np.stack([s[1][0].numpy() for s in r['snaps']]),
                        D=np.stack([s[1][1].numpy() for s in r['snaps']]), b=np.stack([s[1][2].numpy() for s in r['snaps']]),
                        arm=np.array(r['arm']), rot=np.array(r['rot']), seed=np.array(r['seed']))
    print('done', out, flush=True)


def analyze():
    import pandas as pd
    from analysis.audit.geometry import f_exact
    f = f_exact(20)

    def A(X):   # columns = features
        nr = np.linalg.norm(X, axis=0)
        rep = nr > 0.5 * nr.max()
        X2 = X ** 2
        return ((X2.max(0) / X2.sum(0))[rep].mean() - f) / (1 - f)
    g = np.random.default_rng(424242)
    x = g.random((40, 16384)) * (g.random((40, 16384)) > 0.99)
    iw = 0.97 ** np.arange(40)
    rows = []
    for p in sorted(glob.glob('results/untied/s*.npz')):
        Z = np.load(p)
        for k in range(len(Z['arm'])):
            E0, D0, b0 = [Z[q][0, k].astype(np.float64) for q in 'EDb']
            y0 = np.maximum(D0 @ (E0 @ x) + b0, 0)
            P0 = D0 @ E0
            for i, t in enumerate(Z['t']):
                E, D, b = [Z[q][i, k].astype(np.float64) for q in 'EDb']
                y = np.maximum(D @ (E @ x) + b, 0)
                P = D @ E
                rows.append(dict(seed=int(Z['seed'][k]), arm=str(Z['arm'][k]), copy=int(Z['rot'][k]), t=int(t),
                                 A_enc=A(E), A_dec=A(D.T), nE=float(np.linalg.norm(E)), nD=float(np.linalg.norm(D)),
                                 prod=float(np.linalg.norm(P - P0) / np.linalg.norm(P0)),
                                 pred=float(np.linalg.norm(y - y0) / np.linalg.norm(y0)),
                                 loss=float((iw * ((y - x) ** 2).mean(1)).sum()),
                                 nfunc=int((np.maximum(np.diag(P) + b.ravel(), 0) >= 0.5).sum())))
    d = pd.DataFrame(rows)
    d.to_csv('results/untied/slots.csv', index=False)
    T = d.t.max()
    e = d[d.t == T].merge(d[d.t == 0][['seed', 'arm', 'copy', 'A_enc', 'A_dec', 'nE', 'nD']], on=['seed', 'arm', 'copy'], suffixes=('', '0'))
    e['dA_enc'] = e.A_enc - e.A_enc0
    e['dA_dec'] = e.A_dec - e.A_dec0
    e.to_csv('results/untied/copies.csv', index=False)
    rng = np.random.default_rng(5)
    H = e[e['copy'] > 0]
    s = H.groupby(['arm', 'seed'])[['dA_enc', 'dA_dec', 'pred', 'prod', 'loss', 'nfunc', 'nE', 'nD', 'A_enc0', 'A_dec0']].mean().reset_index()
    out = {}

    def ci(v):
        b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    for a, g2 in s.groupby('arm'):
        out[a] = {k: dict(mean=float(g2[k].mean()), ci95=ci(g2[k].values)) for k in ['dA_enc', 'dA_dec', 'pred', 'prod', 'loss', 'nfunc', 'nE', 'nD', 'A_enc0', 'A_dec0']}
    pv = H.pivot_table(index=['seed', 'copy'], columns='arm', values=['dA_enc', 'dA_dec'])
    for q in ['dA_enc', 'dA_dec']:
        for b_ in ['scalv', 'sgdm']:
            dd = (pv[q]['adam'] - pv[q][b_]).groupby('seed').mean().values
            out[f'{q}_adam_minus_{b_}'] = dict(mean=float(dd.mean()), ci95=ci(dd), n_pos=int((dd > 0).sum()), n=len(dd))
    out['unrotated'] = {a: dict(dA_enc=float(x.dA_enc.mean()), dA_dec=float(x.dA_dec.mean())) for a, x in e[e['copy'] == 0].groupby('arm')}
    json.dump(out, open('results/untied/summary.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        import multiprocessing as mp
        os.makedirs('results/untied', exist_ok=True)
        J = [dict(seeds=SEEDS[i:i + 2]) for i in range(0, len(SEEDS), 2)]
        with mp.get_context('fork').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4, maxtasksperchild=1) as p:
            p.map(run, J, chunksize=1)
        print('UNTIED DONE', flush=True)
    else:
        analyze()
