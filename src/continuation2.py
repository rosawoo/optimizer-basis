"""Protocol v4.1 (plans/PROTOCOL_v4.1.md): fresh-checkpoint replication of the tangent-removal study, with
direct between-arm functional comparisons, directional-specificity controls and an exact function-preserving
replay of the ordinary Adam trajectory.

Setting identical to src/continuation.py (protocol v4): base Adam(0.064) 6000 steps from Generator(s), fresh
B=512 batches from Generator(s+333_333), bias rate = eta; continuation 12000 steps, warmup 200, cosine to 0.1,
eta_c = 0.016, optimizer state reset, starts Q_k W* with Q_1..4 = haar(4, m, Generator(s+666_666)).

Arms (each updates its moments from its own gradients in the fixed frame; bias follows ordinary Adam, or
SGD-m in the sgdm arm). D = proposed Adam increment for W, T = Omega W its orbit-tangent part, H = D - T.
  adam       ordinary Adam on batches from Generator(s+444_444)                       (the reference arm)
  adam_alt   ordinary Adam on an independent batch stream Generator(s+555_555)        (resampling reference)
  tanrm_n    apply H * ||D||/||H||                                                    (tangent removed, as v4)
  tanrev_n   apply (H - T) * ||D||/||H - T||                                          (tangent reversed)
  tanrand_n  apply (H + T') * ||D||/||H + T'||, T' = Omega' W, Omega' a random skew matrix
             (Generator(s+777_777), fresh each step) scaled so ||T'|| = ||T||        (tangent randomized)
  sgdm       heavy-ball SGD 0.9, lr 1.6
All arms except adam_alt use the adam arm's batches.

Exact replay of the adam arm (not fed back into the optimizer): Z_0 = W_0,
R_t = argmin_{R in O(m)} ||R W_t - Z_{t-1}||_F, Z_t = R_t W_t. Z_t^T Z_t = W_t^T W_t at every step, so with the
adam arm's bias the replay computes exactly the adam arm's function at every step.
"""
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve, procrustes_R, SNAP_T

ARMS2 = ['adam', 'adam_alt', 'tanrm_n', 'tanrev_n', 'tanrand_n', 'sgdm']


def run_v41(cfg, seeds, eta_c=0.016, T=12000, eta_b=0.064, T_b=6000, lr_sgd=1.6, nrot=4, snap_t=None, base=None):
    snap_t = SNAP_T if snap_t is None else snap_t
    slots = [(a, k) for a in ARMS2 for k in range(1, nrot + 1)]
    A = len(slots)
    if base is None:
        base = adam_train(cfg, seeds, eta_b, T_b)
    Wb, bb = base[0], base[1]
    S = len(seeds)
    K = S * A
    sidx = torch.arange(K) // A
    arm = [slots[k % A][0] for k in range(K)]
    rk = [slots[k % A][1] for k in range(K)]
    Q = torch.stack([torch.stack([torch.eye(cfg.m)] + list(haar(nrot, cfg.m, torch.Generator().manual_seed(int(s) + 666_666))))
                     for s in seeds])
    R0 = torch.stack([Q[sidx[k], rk[k]] for k in range(K)])
    W = (R0 @ Wb[sidx]).clone()
    b = bb[sidx].clone()
    msk = lambda names: torch.tensor([a in names for a in arm]).view(-1, 1, 1)
    is_sgd, is_alt = msk({'sgdm'}), msk({'adam_alt'})
    is_rm, is_rev, is_rand = msk({'tanrm_n'}), msk({'tanrev_n'}), msk({'tanrand_n'})
    is_adam = msk({'adam'}).view(-1)
    lrW = torch.where(is_sgd.view(-1), torch.tensor(lr_sgd), torch.tensor(eta_c)).view(-1, 1, 1)
    MW, VW, Mb, Vb = torch.zeros_like(W), torch.zeros_like(W), torch.zeros_like(b), torch.zeros_like(b)
    gens = [torch.Generator().manual_seed(int(s) + 444_444) for s in seeds]
    gens_alt = [torch.Generator().manual_seed(int(s) + 555_555) for s in seeds]
    grand = torch.Generator().manual_seed(int(seeds[0]) + 777_777)
    Z = W.double().clone()          # replay state (used for adam slots only)
    acc = {k: torch.zeros(K, dtype=torch.float64) for k in ['len', 'lensq', 'tsq', 'tsq_prop', 'sq_prop', 'rot']}
    snaps_W, snaps_b, snaps_Z, logs = [], [], [], []

    def snap(t):
        snaps_W.append(W.clone()); snaps_b.append(b.clone()); snaps_Z.append(Z.float().clone())
        logs.append(dict(t=t, **{k: v.clone() for k, v in acc.items()}))

    snap(0)
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        xa = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens_alt])
        x = torch.where(is_alt.view(-1, 1, 1), xa[sidx], xs[sidx])
        Wg = W.clone().requires_grad_(True)
        bg = b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        fac = lr_factor(t, T, cosine=True)
        with torch.no_grad():
            MW = torch.where(is_sgd, 0.9 * MW + gW, 0.9 * MW + 0.1 * gW)
            Mb = torch.where(is_sgd.view(-1, 1, 1), 0.9 * Mb + gb, 0.9 * Mb + 0.1 * gb)
            VW = 0.999 * VW + 0.001 * gW * gW
            Vb = 0.999 * Vb + 0.001 * gb * gb
            bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            D_coord = -lrW * fac * (MW / bc1) / ((VW / bc2).sqrt() + 1e-8)
            D = torch.where(is_sgd, -lrW * fac * MW, D_coord)
            Db = torch.where(is_sgd.view(-1, 1, 1), -lrW * fac * Mb,
                             -lrW * fac * (Mb / bc1) / ((Vb / bc2).sqrt() + 1e-8))
            Wd, Dd = W.double(), D.double()
            s, U = eig_S(Wd)
            TD = skew_solve(Wd, Dd, s, U) @ Wd
            H = Dd - TD
            nD = Dd.flatten(1).norm(dim=1)
            nT = TD.flatten(1).norm(dim=1)
            Gr = torch.randn(K, cfg.m, cfg.m, generator=grand, dtype=torch.float64)
            Tr = (0.5 * (Gr - Gr.transpose(1, 2))) @ Wd
            Tr = Tr * (nT / Tr.flatten(1).norm(dim=1).clamp_min(1e-300)).view(-1, 1, 1)

            def renorm(X):
                nX = X.flatten(1).norm(dim=1)
                return X * torch.where(nX > 1e-8 * nD, nD / nX.clamp_min(1e-300), torch.ones_like(nX)).view(-1, 1, 1)

            step = torch.where(is_rm, renorm(H), torch.where(is_rev, renorm(H - TD),
                               torch.where(is_rand, renorm(H + Tr), Dd)))
            W_new = Wd + step
            Om = skew_solve(Wd, step, s, U)
            acc['tsq'] += (Om @ Wd).flatten(1).norm(dim=1) ** 2
            acc['tsq_prop'] += nT ** 2
            acc['sq_prop'] += nD ** 2
            nd = step.flatten(1).norm(dim=1)
            acc['len'] += nd; acc['lensq'] += nd ** 2
            # exact replay of the adam slots
            W = W_new.float()
            Wn = W.double()                          # the stored iterate
            Rz = procrustes_R(Z, Wn)                 # argmin_R ||R W_t - Z_{t-1}||
            Z = torch.where(is_adam.view(-1, 1, 1), Rz @ Wn, Z)
            b = b + Db
        if t in snap_t:
            snap(t)
    return dict(arm=arm, rot=rk, seed=[int(seeds[i]) for i in sidx], R0=R0, W=torch.stack(snaps_W),
                b=torch.stack(snaps_b), Z=torch.stack(snaps_Z), t=[l['t'] for l in logs], acc=logs,
                base_W=Wb, base_b=bb)
