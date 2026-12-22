"""Fit the conditional lemma's block form B_i ~ a_i I + (b_i - a_i) e_k e_k^T to real trained checkpoints.
Exploratory (not part of protocol v5's inference). Checkpoints: base Adam(0.064, 6000 steps) on seeds 7280-7287,
disjoint from every other study. The frame is set from the antipodal pairs alone: for each pair (cos < -0.9) the
pair direction (w_i - w_j)/||.|| is mapped to an axis by orthogonal Procrustes; blocks are GN blocks on the v5 probe
at frozen bias. Held-out check: for 32 random rotations R (seeded), compare the orientation dependence
Phi(R) - Phi(I) predicted by the fitted blocks with that of the actual blocks.
Usage: python analysis/review/block_fit_v5.py  -> results/v5_blockfit/summary.json"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.tms import Cfg
from src.intervene import adam_train
from src.direction_v5 import probe, blocks, phi, expm_skew

CONFIGS = {'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
SEEDS = list(range(7280, 7288))


def pairs_of(W, thr=-0.9):
    nrm = np.linalg.norm(W, axis=0)
    rep = nrm > 0.5 * nrm.max()
    idx = np.where(rep)[0]
    U = W[:, idx] / nrm[idx]
    C = U.T @ U
    used, P = set(), []
    for a in np.argsort(C.min(1)):                 # greedy matching on most negative cosine
        if a in used: continue
        cand = [(C[a, c], c) for c in range(len(idx)) if c != a and c not in used]
        if not cand: continue
        v, c = min(cand)
        if v < thr:
            P.append((idx[a], idx[c])); used |= {a, c}
    return P, rep


def frame(W, P):
    m = W.shape[0]
    D = np.stack([(W[:, i] - W[:, j]) / np.linalg.norm(W[:, i] - W[:, j]) for i, j in P], 1)   # (m, p)
    T = np.eye(m)[:, :D.shape[1]]
    U, _, Vt = np.linalg.svd(T @ D.T)             # R minimising ||R D - T||
    return U @ Vt


def main():
    out = {}
    os.makedirs('results/v5_blockfit', exist_ok=True)
    for cid, (n, m, S, imp) in CONFIGS.items():
        cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512)
        X = probe(n, S)
        Xh = probe(n, S, seed=616161)                 # held-out probe for the fit's prediction check
        recs = []
        for s in SEEDS:
            torch.manual_seed(0)
            W, b = adam_train(cfg, [s], 0.064, 6000)[:2]
            W, b = W[0].double().numpy(), b[0].double().numpy().ravel()
            P, rep = pairs_of(W)
            if len(P) < 2:
                recs.append(dict(seed=s, npairs=len(P))); continue
            R0 = frame(W, P)
            Wr = R0 @ W
            _, B, minp = blocks(Wr, b, X, imp)
            _, Bh, _ = blocks(Wr, b, Xh, imp)
            res, aniso, Bfit = [], [], B.copy()
            for k, (i, j) in enumerate(P):
                for c in (i, j):
                    d = np.diag(B[c]); a = np.delete(d, k).mean(); bb = d[k]
                    F = a * np.eye(m); F[k, k] = bb
                    res.append(np.linalg.norm(B[c] - F) / np.linalg.norm(B[c])); aniso.append(bb / a)
                    Bfit[c] = F
            g = np.random.default_rng(s)
            err, base, err_in, base_in = [], [], [], []
            for _ in range(32):
                A = g.standard_normal((m, m)); A = 0.5 * (A - A.T)
                R = expm_skew(0.3 * A / np.linalg.norm(A) * np.sqrt(m))
                act = phi(Bh, R)[0] - phi(Bh)[0]           # held-out probe, actual blocks
                pre = phi(Bfit, R)[0] - phi(Bfit)[0]       # fitted blocks (paired columns), training probe
                ain = phi(B, R)[0] - phi(B)[0]             # same probe as the fit
                err.append(abs(pre - act)); base.append(abs(act)); err_in.append(abs(pre - ain)); base_in.append(abs(ain))
            paired = sorted({c for pr in P for c in pr})
            recs.append(dict(seed=s, npairs=len(P), nrep=int(rep.sum()), pair_axis_cos_mean=float(np.mean([abs(Wr[k, i] - Wr[k, j]) / np.linalg.norm(Wr[:, i] - Wr[:, j])
                for k, (i, j) in enumerate(P)])), antipodal_cos_mean=float(np.mean([Wr[:, i] @ Wr[:, j] / np.linalg.norm(Wr[:, i])
                / np.linalg.norm(Wr[:, j]) for i, j in P])), min_abs_preact=minp,
                block_relres_median=float(np.median(res)), block_relres_max=float(np.max(res)),
                anisotropy_median=float(np.median(aniso)), anisotropy_min=float(np.min(aniso)),
                dphi_pred_relerr_heldout=float(np.mean(err) / np.mean(base)),
                dphi_pred_relerr_insample=float(np.mean(err_in) / np.mean(base_in)),
                n_unpaired_rep=int(rep.sum()) - len(paired)))
            print(cid, recs[-1], flush=True)
        out[cid] = recs
    json.dump(out, open('results/v5_blockfit/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
