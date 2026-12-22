"""Joint orbit-tangent removal in the untied model (rev6; exploratory pilot, then plans/PROTOCOL_v6b.md).

Model (src/untied.py): h = E x, xhat = ReLU(D h + b), E: m x n, D: n x m. Exact symmetry (E, D) -> (Q E, D Q^T),
Q in O(m) (the loss also admits (A E, D A^{-1}), A in GL(m); only the orthogonal part is removed here).
Stack Z = [E, D^T] (m x 2n); the joint action is Z -> Q Z. For a proposed increment dZ = [dE, dD^T] the orbit tangent
is Omega Z with Omega skew solving Omega S + S Omega = dZ Z^T - Z dZ^T, S = Z Z^T: the Frobenius-closest tangent in the
joint metric ||dE||_F^2 + ||dD||_F^2. In (E, D) coordinates the tangent is (Omega E, -D Omega); to first order it leaves
D E unchanged. Arms (all share the Haar start, the reset state and, except adam_alt, the batch stream):
  adam       ordinary Adam (coordinatewise second moment on E, D, b)
  tanrm_n    Adam's proposal minus its joint tangent, rescaled to the proposal's joint norm (bias step unchanged)
  tanrm      same, not rescaled
  tanrev_n   proposal minus twice its tangent (tangent reversed), rescaled to the proposal's joint norm
  adam_alt   ordinary Adam on a second batch stream (generator seed + 1)
  scalv      scalar second moment per factor on E and D (rotation-equivariant), coordinatewise on b
Each arm's moments are updated from its own gradients; every rescaling uses the arm's own current proposal.
Passive exact replay of the adam arm: Zr_t = R_t Z_t, R_t = argmin_R ||R Z_t - Zr_{t-1}||_F, never fed back."""
import math
import torch
from .tms import sample, haar
from .optimizers import lr_factor
from .untied import fwd, loss, train_base

ARMS = ['adam', 'tanrm_n', 'tanrm', 'tanrev_n', 'adam_alt', 'scalv']


def joint_tangent(E, D, dE, dD, rel=1e-12):
    Z = torch.cat([E, D.transpose(1, 2)], 2)
    dZ = torch.cat([dE, dD.transpose(1, 2)], 2)
    S = Z @ Z.transpose(1, 2)
    s, U = torch.linalg.eigh(S)
    C = dZ @ Z.transpose(1, 2) - Z @ dZ.transpose(1, 2)
    Ct = U.transpose(1, 2) @ C @ U
    den = s.unsqueeze(2) + s.unsqueeze(1)
    fl = rel * s.abs().amax(1, keepdim=True).unsqueeze(2).clamp_min(1e-300)
    Om = U @ (Ct / torch.maximum(den, fl)) @ U.transpose(1, 2)
    Om = 0.5 * (Om - Om.transpose(1, 2))
    return Om, Om @ E, -D @ Om


def procrustes(Zprev, Z):
    U, _, Vh = torch.linalg.svd(Zprev @ Z.transpose(1, 2))
    return U @ Vh


def continue_removal(cfg, seeds, base, eta_c=0.016, T=12000, nrot=4, snap_t=(0, 1000, 3000, 6000, 12000), arms=ARMS):
    E0, D0, b0 = base
    S_ = len(seeds)
    slots = [(a, k) for a in arms for k in range(1, nrot + 1)]
    A = len(slots); K = S_ * A
    sidx = torch.arange(K) // A
    arm = [slots[k % A][0] for k in range(K)]; rk = [slots[k % A][1] for k in range(K)]
    Q = torch.stack([torch.stack([torch.eye(cfg.m)] + list(haar(nrot, cfg.m, torch.Generator().manual_seed(int(s) + 666_666))))
                     for s in seeds])
    R = torch.stack([Q[sidx[k], rk[k]] for k in range(K)]).double()
    E = R @ E0[sidx].double(); D = D0[sidx].double() @ R.transpose(1, 2); b = b0[sidx].double().clone()
    P = [E, D, b]
    M = [torch.zeros_like(p) for p in P]; V = [torch.zeros_like(p) for p in P]; vs = [torch.zeros(K, 1, 1, dtype=torch.float64) for _ in P]
    is_ = lambda name: torch.tensor([a == name for a in arm]).view(-1, 1, 1)
    sc, rm_n, rm, rev_n, alt = is_('scalv'), is_('tanrm_n'), is_('tanrm'), is_('tanrev_n'), is_('adam_alt')
    gens = [torch.Generator().manual_seed(int(s) + 444_444) for s in seeds]
    gens_alt = [torch.Generator().manual_seed(int(s) + 444_445) for s in seeds]
    adam_slots = [k for k in range(K) if arm[k] == 'adam']
    Zr = torch.cat([E, D.transpose(1, 2)], 2)[adam_slots].clone()
    lenE = torch.zeros(K, dtype=torch.float64); lenD = torch.zeros(K, dtype=torch.float64)
    tan2 = torch.zeros(K, dtype=torch.float64); tot2 = torch.zeros(K, dtype=torch.float64)
    resc = [[] for _ in range(K)]
    snaps = []
    if 0 in snap_t:
        snaps.append((0, [p.clone() for p in P], Zr.clone()))
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens]).double()
        xa = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens_alt]).double()
        x = torch.where(alt, xa[sidx], xs[sidx])
        Pg = [p.clone().requires_grad_(True) for p in P]
        G = torch.autograd.grad(loss(cfg, fwd(*Pg, x), x).sum(), Pg)
        fac = lr_factor(t, T)
        with torch.no_grad():
            up = []
            for i in range(3):
                g = G[i]
                M[i] = 0.9 * M[i] + 0.1 * g
                V[i] = 0.999 * V[i] + 0.001 * g * g
                vs[i] = 0.999 * vs[i] + 0.001 * (g * g).mean((1, 2), keepdim=True)
                mh = M[i] / (1 - 0.9 ** t)
                ad = mh / ((V[i] / (1 - 0.999 ** t)).sqrt() + 1e-8)
                scv = mh / ((vs[i] / (1 - 0.999 ** t)).sqrt() + 1e-8) if i < 2 else ad
                up.append(-eta_c * fac * torch.where(sc, scv, ad))
            dE, dD, db = up
            Om, TE, TD = joint_tangent(P[0], P[1], dE, dD)
            nprop = (dE.pow(2).sum((1, 2)) + dD.pow(2).sum((1, 2))).sqrt()
            ntan2 = TE.pow(2).sum((1, 2)) + TD.pow(2).sum((1, 2))
            HE, HD = dE - TE, dD - TD
            VE, VD = dE - 2 * TE, dD - 2 * TD
            nH = (HE.pow(2).sum((1, 2)) + HD.pow(2).sum((1, 2))).sqrt()
            nV = (VE.pow(2).sum((1, 2)) + VD.pow(2).sum((1, 2))).sqrt()
            fH = torch.where(nH > 1e-8 * nprop, nprop / nH.clamp_min(1e-300), torch.ones_like(nH)).view(-1, 1, 1)
            fV = torch.where(nV > 1e-8 * nprop, nprop / nV.clamp_min(1e-300), torch.ones_like(nV)).view(-1, 1, 1)
            dE2 = torch.where(rm_n, HE * fH, torch.where(rm, HE, torch.where(rev_n, VE * fV, dE)))
            dD2 = torch.where(rm_n, HD * fH, torch.where(rm, HD, torch.where(rev_n, VD * fV, dD)))
            for k in range(K):
                if arm[k] in ('tanrm_n', 'tanrev_n') and t % 50 == 0:
                    resc[k].append(float((fH if arm[k] == 'tanrm_n' else fV)[k]))
            tan2 += ntan2; tot2 += nprop ** 2
            lenE += dE2.pow(2).sum((1, 2)).sqrt(); lenD += dD2.pow(2).sum((1, 2)).sqrt()
            P[0] = P[0] + dE2; P[1] = P[1] + dD2; P[2] = P[2] + db
            Zn = torch.cat([P[0], P[1].transpose(1, 2)], 2)[adam_slots]
            Zr = procrustes(Zr, Zn) @ Zn
        if t in snap_t:
            snaps.append((t, [p.clone() for p in P], Zr.clone()))
    return dict(arm=arm, rot=rk, seed=[int(seeds[i]) for i in sidx], snaps=snaps, adam_slots=adam_slots,
                lenE=lenE.numpy(), lenD=lenD.numpy(), tan_share=(tan2 / tot2).numpy(),
                resc=[(min(r), sum(r) / len(r), max(r)) if r else (float('nan'),) * 3 for r in resc])
