"""Paired continuation intervention with tangent removal (protocol plans/PROTOCOL_v4.md).

Setting = Section 4 checkpoint intervention (src/intervene.py): base Adam(0.064) for 6000 steps from
init Generator(s) on fresh B=512 batches from Generator(s+333_333); bias learning rate = full eta (as in
src/intervene.py, NOT the 0.3*eta of the eta-T sweep and mechanism runs). Continuation: 12000 steps,
warmup 200, cosine to 0.1, peak eta_c, optimizer state reset to zero, batches from Generator(s+444_444)
shared by every slot of a checkpoint, start W0 = Q_k W*, Q_0 = I, Q_1..4 = haar(4, m, Generator(s+666_666)).

Arms (all apply the same bias rule as their base optimizer; every arm's moments are updated from its own
gradients in the fixed laboratory frame):
  adam     ordinary Adam (beta 0.9, 0.999, eps 1e-8); proposed W increment D
  sgdm     SGD with heavy-ball momentum 0.9, lr 1.6 (as in Section 4), bias also SGD-m
  tanrm    apply H = D - Omega W, Omega = skew minimiser of ||D - Omega W||_F (Sylvester solve)
  tanrm_n  apply H * ||D||/||H||  (if ||H|| <= 1e-8 ||D||: apply H unscaled)
  proc     Y = W + D; apply R Y with R = argmin_{R in O(m)} ||R Y - W||_F (finite-step rotation removed);
           moments untouched (lab-frame convention)
  proc_m   as proc, and the first moment of W is also rotated, M <- R M (state-convention sensitivity)
  scalv    Adam with the second moment of W replaced by one scalar, the running mean of g^2 over all
           entries of W (rotation-equivariant); first moment unchanged; bias still coordinatewise Adam
  scalv_n  scalv direction rescaled to the norm of the coordinatewise Adam step built from the same first
           moment and a shadow coordinatewise second moment of this arm's own gradients
  b1zero   Adam with beta1 = 0 on W and b
Per step and slot (float64) the applied W step dW is split at the pre-step W by the same Sylvester solve and
its effect on FL is attributed in two orders:
  forward : rot = FL(e^{Om} W) - FL(W),          geom = FL(W + dW) - FL(e^{Om} W)
  reverse : rot'= FL(W + dW) - FL(e^{-Om}(W+dW)), geom'= FL(e^{-Om}(W + dW)) - FL(W)
Both telescope to FL(W_T) - FL(W_0). Steps on which the represented set or any represented feature's
maximising neuron changes are counted.
"""
import math
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor

ARMS = ['adam', 'sgdm', 'tanrm', 'tanrm_n', 'proc', 'proc_m', 'scalv', 'scalv_n', 'b1zero']
UNROT = {'adam', 'sgdm', 'tanrm_n'}          # arms that also get the unrotated (Q_0 = I) copy
SNAP_T = sorted({0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000,
                 10000, 12000})
WINDOWS = [(1, 200), (201, 2000), (2001, 12000)]


def eig_S(W):
    S = W @ W.transpose(1, 2)
    s, U = torch.linalg.eigh(S)
    return s, U


def skew_solve(W, dW, s, U, rel_tol=1e-12):
    """Omega (K,m,m) skew minimising ||dW - Omega W||_F, via Omega S + S Omega = dW W^T - W dW^T."""
    C = dW @ W.transpose(1, 2) - W @ dW.transpose(1, 2)
    Ct = U.transpose(1, 2) @ C @ U
    den = (s.unsqueeze(2) + s.unsqueeze(1))
    floor = rel_tol * s.abs().amax(1, keepdim=True).unsqueeze(2).clamp_min(1e-300)
    Om = U @ (Ct / torch.maximum(den, floor)) @ U.transpose(1, 2)
    return 0.5 * (Om - Om.transpose(1, 2))


def procrustes_R(W, Y):
    """R in O(m) minimising ||R Y - W||_F (R = U V^T from the SVD of W Y^T)."""
    U, _, Vh = torch.linalg.svd(W @ Y.transpose(1, 2))
    return U @ Vh


def fl_parts(W):
    """FL over represented columns, represented mask, argmax neuron per column. W (K,m,n)."""
    nrm = W.norm(dim=1)
    rep = nrm > 0.5 * nrm.max(1, keepdim=True).values
    W2 = W ** 2
    FL = W2.max(1).values / W2.sum(1).clamp_min(1e-300)
    return (FL * rep).sum(1) / rep.sum(1).clamp_min(1), rep, W2.argmax(1)


def build_slots(nrot=4):
    slots = []
    for a in ARMS:
        for k in range(0 if a in UNROT else 1, nrot + 1):
            slots.append((a, k))
    return slots


def run_continuation(cfg, seeds, eta_c, T=12000, eta_b=0.064, T_b=6000, lr_sgd=1.6, nrot=4, snap_t=None,
                     base=None, arms=None, Qs=None, cosine=True, lr_bias_mult=1.0):
    """Qs: optional (S, 1+nrot, m, m) starting rotations (default: I and haar(nrot) from Generator(s+666_666)).
    cosine=False: constant learning rate after the 200-step warmup. lr_bias_mult scales the Adam bias rate."""
    snap_t = SNAP_T if snap_t is None else snap_t
    slots = [s for s in build_slots(nrot) if arms is None or s[0] in arms]
    A = len(slots)
    if base is None:
        base = adam_train(cfg, seeds, eta_b, T_b)
    Wb, bb = base[0], base[1]
    S = len(seeds)
    K = S * A
    sidx = torch.arange(K) // A
    arm = [slots[k % A][0] for k in range(K)]
    rk = [slots[k % A][1] for k in range(K)]
    Q = Qs if Qs is not None else torch.stack([torch.stack([torch.eye(cfg.m)] + list(haar(nrot, cfg.m, torch.Generator().manual_seed(int(s) + 666_666))))
                     for s in seeds])
    R0 = torch.stack([Q[sidx[k], rk[k]] for k in range(K)])
    W = (R0 @ Wb[sidx]).clone()
    b = bb[sidx].clone()
    msk = lambda names: torch.tensor([a in names for a in arm]).view(-1, 1, 1)
    is_sgd, is_b1z = msk({'sgdm'}), msk({'b1zero'})
    is_tan, is_tann = msk({'tanrm', 'tanrm_n'}), msk({'tanrm_n'})
    is_proc, is_procm = msk({'proc', 'proc_m'}), msk({'proc_m'})
    is_scal, is_scaln = msk({'scalv', 'scalv_n'}), msk({'scalv_n'})
    lrW = torch.where(is_sgd.view(-1), torch.tensor(lr_sgd), torch.tensor(eta_c)).view(-1, 1, 1)
    MW, VW, Mb, Vb = (torch.zeros_like(W), torch.zeros_like(W), torch.zeros_like(b), torch.zeros_like(b))
    vs = torch.zeros(K, 1, 1)
    gens = [torch.Generator().manual_seed(int(s) + 444_444) for s in seeds]
    acc = {k: torch.zeros(K, dtype=torch.float64) for k in
           ['rot', 'geom', 'rot_r', 'geom_r', 'absdis', 'nrepchg', 'nargchg', 'len', 'lensq', 'tsq', 'tsq_prop',
            'sq_prop']}
    wins = [{k: torch.zeros(K, dtype=torch.float64) for k in ['rot', 'geom', 'tsq', 'sq']} for _ in WINDOWS]
    snaps_W, snaps_b, logs = [], [], []
    first = []  # per step diagnostics for t <= 50

    def snap(t):
        snaps_W.append(W.clone()); snaps_b.append(b.clone())
        logs.append(dict(t=t, **{k: v.clone() for k, v in acc.items()}))

    snap(0)
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        x = xs[sidx]
        Wg = W.clone().requires_grad_(True)
        bg = b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        fac = lr_factor(t, T, cosine=cosine)
        with torch.no_grad():
            b1 = torch.where(is_b1z, torch.tensor(0.0), torch.tensor(0.9))
            # first moments: Adam-style EMA, SGD-m heavy ball
            MW = torch.where(is_sgd, 0.9 * MW + gW, b1 * MW + (1 - b1) * gW)
            Mb = torch.where(is_sgd.view(-1, 1, 1), 0.9 * Mb + gb, b1 * Mb + (1 - b1) * gb)
            VW = 0.999 * VW + 0.001 * gW * gW
            Vb = 0.999 * Vb + 0.001 * gb * gb
            vs = 0.999 * vs + 0.001 * (gW * gW).mean((1, 2), keepdim=True)
            bc1 = 1 - b1 ** t
            bc2 = 1 - 0.999 ** t
            mhat = MW / bc1
            D_coord = -lrW * fac * mhat / ((VW / bc2).sqrt() + 1e-8)
            D_scal = -lrW * fac * mhat / ((vs / bc2).sqrt() + 1e-8)
            D_scal_n = D_scal * (D_coord.flatten(1).norm(dim=1) / D_scal.flatten(1).norm(dim=1).clamp_min(1e-300)).view(-1, 1, 1)
            D_sgd = -lrW * fac * MW
            D = torch.where(is_sgd, D_sgd, torch.where(is_scaln, D_scal_n, torch.where(is_scal, D_scal, D_coord)))
            Db = torch.where(is_sgd.view(-1, 1, 1), -lrW * fac * Mb,
                             -lr_bias_mult * lrW * fac * (Mb / bc1) / ((Vb / bc2).sqrt() + 1e-8))
            Wd, Dd = W.double(), D.double()
            s, U = eig_S(Wd)
            OmD = skew_solve(Wd, Dd, s, U)
            TD = OmD @ Wd
            H = Dd - TD
            nD, nH = Dd.flatten(1).norm(dim=1), H.flatten(1).norm(dim=1)
            scale = torch.where(nH > 1e-8 * nD, nD / nH.clamp_min(1e-300), torch.ones_like(nH)).view(-1, 1, 1)
            Hn = H * scale
            Y = Wd + Dd
            Rp = procrustes_R(Wd, Y)
            W_new = torch.where(is_tann, Wd + Hn, torch.where(is_tan, Wd + H, torch.where(is_proc, Rp @ Y, Y)))
            dW = W_new - Wd
            # decomposition of the applied step
            Om = skew_solve(Wd, dW, s, U)
            E, Ei = torch.linalg.matrix_exp(Om), torch.linalg.matrix_exp(-Om)
            f0, rep0, am0 = fl_parts(Wd)
            fr, _, _ = fl_parts(E @ Wd)
            f1, rep1, am1 = fl_parts(W_new)
            fri, _, _ = fl_parts(Ei @ W_new)
            r, gm = fr - f0, f1 - fr
            rr, gr = f1 - fri, fri - f0
            acc['rot'] += r; acc['geom'] += gm; acc['rot_r'] += rr; acc['geom_r'] += gr
            acc['absdis'] += (r - rr).abs()
            acc['nrepchg'] += (rep0 != rep1).any(1).double()
            acc['nargchg'] += ((am0 != am1) & rep0 & rep1).any(1).double()
            nd = dW.flatten(1).norm(dim=1)
            acc['len'] += nd; acc['lensq'] += nd ** 2
            tsq = (Om @ Wd).flatten(1).norm(dim=1) ** 2
            acc['tsq'] += tsq; acc['tsq_prop'] += TD.flatten(1).norm(dim=1) ** 2; acc['sq_prop'] += nD ** 2
            for (lo, hi), w in zip(WINDOWS, wins):
                if lo <= t <= hi:
                    w['rot'] += r; w['geom'] += gm; w['tsq'] += tsq; w['sq'] += nd ** 2
            if t <= 50:
                first.append(dict(t=t, rot=r.clone(), geom=gm.clone(), tfrac=(tsq / (nd ** 2).clamp_min(1e-300)).clone()))
            W = W_new.float()
            b = b + Db
            MW = torch.where(is_procm, (Rp.float() @ MW), MW)
        if t in snap_t:
            snap(t)
    return dict(arm=arm, rot=rk, seed=[int(seeds[i]) for i in sidx], R0=R0, W=torch.stack(snaps_W),
                b=torch.stack(snaps_b), t=[l['t'] for l in logs], acc=logs, wins=wins, first=first,
                base_W=Wb, base_b=bb)
