"""Offline analysis of the Haar-rotated checkpoint intervention (plans/PROTOCOL_v3.md).
For every slot and snapshot, computes (relative to the slot's own t=0 snapshot):
  At (256-rotation Haar null, analysis/audit/geometry.py), test loss on a common test set,
  functional feature count, rel. Gram change ||G_t-G_0||_F/||G_0||_F, rel. bias change,
  rel. prediction change ||yhat_t-yhat_0||/||yhat_0|| on the common test set,
  raw rel. weight change ||W_t-W_0||/||W_0||, Procrustes residual min_Q ||W_t-QW_0||/||W_0||.
Cross-copy (same seed, same t): rel. prediction difference and Gram difference of reset_Hk vs reset_I.
Usage: python analysis/analyze_intervene.py {pilot|final}"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import fl, null_mean, norm_score, functional_rep, sample

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}


def procrustes_res(W0, Wt):
    U, _, Vt = np.linalg.svd(Wt @ W0.T)
    Q = U @ Vt
    return np.linalg.norm(Wt - Q @ W0) / np.linalg.norm(W0)


def pred(W, b, x):
    return np.maximum(W.T @ (W @ x) + b, 0)


def main(phase, nrot=256, every=2):
    D = f'results/intervene_{phase}'
    rows = []
    for p in sorted(glob.glob(f'{D}/*__snaps.npz')):
        cid = os.path.basename(p).split('__')[0]
        eta = float(os.path.basename(p).split('__eta')[1].split('__')[0])
        n, m, S, imp = CONFIGS[cid]
        iw = imp ** np.arange(n)
        x = sample(n, S, 16384, np.random.default_rng(31337))
        Z = np.load(p)
        Ws, bs, ts, arms, seeds = Z['W'].astype(np.float64), Z['b'].astype(np.float64), Z['t'], Z['arm'], Z['seed']
        K = Ws.shape[1]
        tidx = list(range(0, len(ts), every))
        if tidx[-1] != len(ts) - 1:
            tidx.append(len(ts) - 1)
        ref = {}  # reset_I slot per seed for cross-copy comparisons
        for k in range(K):
            if arms[k] == 'reset_I':
                ref[seeds[k]] = k
        for k in range(K):
            W0, b0 = Ws[0, k], bs[0, k]
            y0 = pred(W0, b0, x)
            G0 = W0.T @ W0
            rng = np.random.default_rng(5000 + k)
            for i in tidx:
                W, b = Ws[i, k], bs[i, k]
                y = pred(W, b, x)
                G = W.T @ W
                kr = ref[seeds[k]]
                Wr, br = Ws[i, kr], bs[i, kr]
                yr = pred(Wr, br, x)
                FL = fl(W)
                rows.append(dict(cid=cid, eta_c=eta, arm=str(arms[k]), seed=int(seeds[k]), t=int(ts[i]),
                                 At=float(norm_score(FL, null_mean(fl, W, rng, nrot))),
                                 test_loss=float((iw[:, None] * (y - x) ** 2).sum(0).mean()),
                                 nfunc=int(functional_rep(W, b).sum()),
                                 gram_rel=float(np.linalg.norm(G - G0) / np.linalg.norm(G0)),
                                 bias_rel=float(np.linalg.norm(b - b0) / max(np.linalg.norm(b0), 1e-12)),
                                 pred_rel=float(np.linalg.norm(y - y0) / np.linalg.norm(y0)),
                                 W_raw_rel=float(np.linalg.norm(W - W0) / np.linalg.norm(W0)),
                                 procrustes_rel=float(procrustes_res(W0, W)),
                                 cross_pred_rel=float(np.linalg.norm(y - yr) / np.linalg.norm(yr)),
                                 cross_gram_rel=float(np.linalg.norm(G - Wr.T @ Wr) / np.linalg.norm(Wr.T @ Wr))))
        print('done', p, flush=True)
    os.makedirs('results/audit', exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(f'results/intervene_{phase}/geometry.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1])
