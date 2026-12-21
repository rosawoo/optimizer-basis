"""Exploratory test of an adaptive-sharpness account of late alignment (external review, 2026-12-21).
Proxy (after Li, Wen & Lyu 2025): Phi(W) = sum_{ij} sqrt(H_{(ij),(ij)}), H = Hessian of the probe loss in W.
The loss is O(m)-invariant, so tr(H) is the same for every rotation QW, but Phi is not.
Questions: (1) Across rotations of one fitted checkpoint (identical function), is Phi lower where A~ is higher?
(2) Along the late-direction runs (results/direction/late__*.npz), does coordinatewise Adam lower Phi while
scalar-second-moment Adam does not? Writes results/sharpness/{starts,traj}.csv and summary.json."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
import torch
from analysis.audit.geometry import f_exact

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
torch.set_num_threads(int(os.environ.get('NT', 1)))


def make_loss(cid, b):
    n, m, S, imp = CONF[cid]
    g = np.random.default_rng(31337)
    x = torch.tensor(g.random((n, 4096)) * (g.random((n, 4096)) > S), dtype=torch.float64)
    I = torch.tensor(imp ** np.arange(n), dtype=torch.float64).view(-1, 1)
    bt = torch.tensor(b, dtype=torch.float64).view(-1, 1)

    def L(w):
        W = w.view(m, n)
        y = torch.relu(W.T @ (W @ x) + bt)
        return (I * (y - x) ** 2).sum(0).mean()
    return L


def phi(cid, W, b):
    L = make_loss(cid, b)
    w = torch.tensor(W, dtype=torch.float64).reshape(-1)
    H = torch.autograd.functional.hessian(L, w)
    d = torch.diagonal(H).clamp_min(0)
    return float(d.sqrt().sum()), float(torch.diagonal(H).sum()), float((torch.diagonal(H) < 0).float().mean())


def A_of(W, m):
    nr = np.linalg.norm(W, axis=0); rep = nr > 0.5 * nr.max(); W2 = W ** 2; f = f_exact(m)
    return ((W2.max(0) / W2.sum(0))[rep].mean() - f) / (1 - f)


def main():
    starts, traj = [], []
    for p in sorted(glob.glob('results/direction/late__*.npz')):
        Z = np.load(p); cid = os.path.basename(p).split('__')[1]; m = CONF[cid][1]
        t = list(Z['t']); W, B = Z['W'].astype(np.float64), Z['b'].astype(np.float64)
        for k in range(len(Z['arm'])):
            arm = str(Z['arm'][k])
            idx = [0, t.index(200), len(t) - 1]
            for i in idx:
                ph, tr, neg = phi(cid, W[i, k], B[i, k].ravel())
                r = dict(cid=cid, seed=int(Z['seed'][k]), arm=arm, start=int(Z['rot'][k]), t=int(t[i]), A=A_of(W[i, k], m),
                         phi=ph, trH=tr, negdiag=neg)
                (starts if i == 0 else traj).append(r)
        print('done', p, flush=True)
    s = pd.DataFrame(starts).drop_duplicates(['cid', 'seed', 'start'])
    s.to_csv('results/sharpness/starts.csv', index=False)
    tr = pd.DataFrame(traj); tr.to_csv('results/sharpness/traj.csv', index=False)
    out = {}
    for cid, g in s.groupby('cid'):
        rs = [np.corrcoef(gg.A, gg.phi)[0, 1] for _, gg in g.groupby('seed')]
        trv = [gg.trH.std() / gg.trH.mean() for _, gg in g.groupby('seed')]
        out[f'{cid}|starts'] = dict(corr_A_phi_per_seed=[float(x) for x in rs], trH_cv_per_seed=[float(x) for x in trv],
                                   n_starts=int(len(g)))
    w = tr.pivot_table(index=['cid', 'seed', 'arm', 'start'], columns='t', values=['A', 'phi']).reset_index()
    for (cid, arm), g in w.groupby(['cid', 'arm']):
        tl = sorted({c[1] for c in g.columns if c[0] == 'phi'})
        dphi = (g[('phi', tl[-1])] - g[('phi', tl[0])]) / g[('phi', tl[0])]
        dA = g[('A', tl[-1])] - g[('A', tl[0])]
        out[f'{cid}|{arm}|post_warmup'] = dict(mean_rel_dphi=float(dphi.mean()), frac_phi_down=float((dphi < 0).mean()),
                                               mean_dA=float(dA.mean()), corr_dA_dphi=float(np.corrcoef(dA, dphi)[0, 1]), n=int(len(g)))
    json.dump(out, open('results/sharpness/summary.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, {a: (np.round(b, 3).tolist() if isinstance(b, list) else round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == '__main__':
    main()
