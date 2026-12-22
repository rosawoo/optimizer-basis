"""Revision-6 recording run for the directional analysis (exploratory reanalysis of protocol v5's design).

Reproduces run_v5's trajectory exactly (same base training, Haar starts, batches, update rule, float32 state) and stores,
for every Adam slot and snapshot t in SNAPS, the raw quantities needed to compute any orbit predictor offline:
  W0, b0        state at the snapshot (before update t)
  Om_sum        sum of the per-step orbit generators Omega_t over the next WIN updates (v5's statistic)
  R_prod        time-ordered product expm(Omega_last) ... expm(Omega_first) over the same updates
  R_proc        composition of per-step Procrustes rotations Q_t = argmin_Q ||Q W_t - W_{t+1}||_F (det checked)
  W_end         state after the WIN updates
  Om_past       sum of Omega_t over the WIN updates *before* the snapshot (recent rotational velocity)
The scalar-second-moment slot (first Haar copy) records ||Om_sum W0|| only (zero-tangent check).
Offline predictors: analysis/review/direction_rev6.py."""
import numpy as np
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve
from .direction_v5 import SNAPS, T_SCHED, WIN


def run_rev6(cfg, seed, snaps=SNAPS, nrot=2):
    torch.set_default_dtype(torch.float32)
    base = adam_train(cfg, [seed], 0.064, 6000)
    Wb, bb = base[0], base[1]
    Q = haar(4, cfg.m, torch.Generator().manual_seed(int(seed) + 666_666))[:nrot]
    slots = [('adam', k) for k in range(nrot)] + [('scalv', 0)]
    K = len(slots)
    W = torch.stack([Q[k] @ Wb[0] for _, k in slots]).clone()
    b = bb[0].unsqueeze(0).repeat(K, 1, 1).clone()
    is_scal = torch.tensor([a == 'scalv' for a, _ in slots]).view(-1, 1, 1)
    MW, VW, Mb, Vb = torch.zeros_like(W), torch.zeros_like(W), torch.zeros_like(b), torch.zeros_like(b)
    vs = torch.zeros(K, 1, 1)
    gen = torch.Generator().manual_seed(int(seed) + 444_444)
    m = cfg.m
    hist = []                       # per-step Omega (K,m,m) float64, last WIN steps
    pend = {}
    out = {}
    neg_det = 0
    for t in range(1, max(snaps) + WIN + 1):
        x = sample(cfg, 1, cfg.B, gen)[0].unsqueeze(0).expand(K, -1, -1)
        Wg, bg = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        fac = lr_factor(t, T_SCHED, cosine=True)
        with torch.no_grad():
            MW = 0.9 * MW + 0.1 * gW; Mb = 0.9 * Mb + 0.1 * gb
            VW = 0.999 * VW + 0.001 * gW * gW; Vb = 0.999 * Vb + 0.001 * gb * gb
            vs = 0.999 * vs + 0.001 * (gW * gW).mean((1, 2), keepdim=True)
            bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            mh = MW / bc1
            D = torch.where(is_scal, -0.016 * fac * mh / ((vs / bc2).sqrt() + 1e-8),
                            -0.016 * fac * mh / ((VW / bc2).sqrt() + 1e-8))
            Db = -0.016 * fac * (Mb / bc1) / ((Vb / bc2).sqrt() + 1e-8)
            if t >= min(snaps) - WIN:
                Wd, Dd = W.double(), D.double()
                s_, U_ = eig_S(Wd)
                OmD = skew_solve(Wd, Dd, s_, U_)
                Wn1 = (W + D).double()
                U, _, Vh = torch.linalg.svd(Wn1 @ Wd.transpose(1, 2))
                Qp = U @ Vh
                neg_det += int((torch.linalg.det(Qp) < 0).sum())
                E = torch.linalg.matrix_exp(OmD)
                if t in snaps:
                    pend[t] = dict(W0=Wd.numpy().copy(), b0=b.double().numpy().copy(),
                                   Om_past=(np.sum(hist[-WIN:], 0) if len(hist) >= WIN else np.full((K, m, m), np.nan)),
                                   Om_sum=np.zeros((K, m, m)), R_prod=np.eye(m)[None].repeat(K, 0),
                                   R_proc=np.eye(m)[None].repeat(K, 0))
                for s0, P in list(pend.items()):
                    P['Om_sum'] += OmD.numpy()
                    P['R_prod'] = E.numpy() @ P['R_prod']
                    P['R_proc'] = Qp.numpy() @ P['R_proc']
                    if t == s0 + WIN - 1:
                        P['W_end'] = Wn1.numpy().copy()
                        out[s0] = pend.pop(s0)
                hist.append(OmD.numpy().copy())
                if len(hist) > WIN:
                    hist.pop(0)
            W = W + D; b = b + Db
    keys = ['W0', 'b0', 'Om_past', 'Om_sum', 'R_prod', 'R_proc', 'W_end']
    res = {k: np.stack([out[s][k] for s in snaps]) for k in keys}     # (nsnap, K, ...)
    res['snaps'] = np.array(snaps); res['slots'] = np.array([a for a, _ in slots]); res['neg_det'] = np.array(neg_det)
    return res
