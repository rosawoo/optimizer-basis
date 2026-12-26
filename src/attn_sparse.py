"""Positive control in an attention head (revision 9; plans/PROTOCOL_v9.md).

Stage A of revision 8 found no localization effect in the value space of attention heads trained on key-value
retrieval, where value codes were dense. This engine asks whether the effect appears in an attention head whose
value space must hold *sparse features in superposition*.

Task (superposed retrieval). A sequence has L positions. Position l carries a key token k_l (distinct within a
sequence, from K_tok tokens) and a sparse feature vector x_l in R^n (feature i active with probability 1 - S,
amplitude U[0,1]). A query token equal to one of the keys selects position j; the target is x_j.

Model (one attention head, value bottleneck m < n):
    q = E[k_q] W_Q,  c_l = E[k_l] W_K,  a = softmax(q c^T / sqrt(d)),  z = sum_l a_l W_V x_l,  y = ReLU(W_O z + b)
loss = mean over the batch of sum_i I_i (y_i - x_{j,i})^2, I_i = imp^i.
Exact symmetry: (W_V, W_O) -> (Q W_V, W_O Q^T), Q in O(m); the attention pattern does not involve W_V or W_O.
The joint block is Z = [W_V, W_O^T] (m x 2n) and Q acts as Z -> Q Z, so the orbit tangent of a proposed increment dZ
is Omega Z with Omega S + S Omega = dZ Z^T - Z dZ^T, S = Z Z^T (Frobenius metric on Z), as in the untied model.

Arms (all slots of a job start from the same state and, except adam_alt, see the same batches):
  adam      ordinary Adam on all parameters
  adam_alt  ordinary Adam on an independent batch stream
  rm        Adam's proposal for Z minus its orbit tangent, rescaled to the proposal's norm
  rev       proposal minus twice its tangent, rescaled
  proc      finite edit: B = Z + dZ, apply R B with R = argmin_{R in O(m)} ||R B - Z||_F (exactly B's function)
All other parameters (E, W_Q, W_K, b) follow ordinary Adam in every arm. Moments are each arm's own.
The adam arm also carries an offline rotation-removed replay Zr_t = R_t Z_t with R_t = argmin ||R Z_t - Zr_{t-1}||.
"""
import math
import torch
from .optimizers import lr_factor
from .continuation import skew_solve, procrustes_R

F_M = {10: 0.37998, 20: 0.24582}   # Monte Carlo E max_j u_j^2 for u uniform on S^{m-1} (paper, Section 2)


class Cfg:
    def __init__(self, n=40, m=20, S=0.99, imp=0.97, L=4, ktok=16, d=16, B=512, lr=0.016):
        self.n, self.m, self.S, self.imp, self.L, self.ktok, self.d, self.B, self.lr = n, m, S, imp, L, ktok, d, B, lr

    def dict(self):
        return dict(n=self.n, m=self.m, S=self.S, imp=self.imp, L=self.L, ktok=self.ktok, d=self.d, B=self.B,
                    lr=self.lr)


def batch(cfg, B, gen, dtype=torch.float64):
    keys = torch.argsort(torch.rand(B, cfg.ktok, generator=gen), 1)[:, :cfg.L]           # distinct keys
    j = torch.randint(0, cfg.L, (B,), generator=gen)
    X = torch.rand(B, cfg.L, cfg.n, generator=gen, dtype=dtype)
    X = X * (torch.rand(B, cfg.L, cfg.n, generator=gen, dtype=dtype) > cfg.S)
    return keys, j, X


def init(cfg, gen, dtype=torch.float64):
    n, m, d = cfg.n, cfg.m, cfg.d
    return dict(E=torch.randn(cfg.ktok, d, generator=gen, dtype=dtype),
                WQ=torch.randn(d, d, generator=gen, dtype=dtype) / math.sqrt(d),
                WK=torch.randn(d, d, generator=gen, dtype=dtype) / math.sqrt(d),
                WV=torch.randn(m, n, generator=gen, dtype=dtype) / math.sqrt(n),
                WO=torch.randn(n, m, generator=gen, dtype=dtype) / math.sqrt(m),
                b=torch.zeros(n, dtype=dtype))


NAMES = ['E', 'WQ', 'WK', 'WV', 'WO', 'b']


def forward(P, keys, j, X, d):
    """P: dict of (K, ...) tensors; data (K, B, ...). Returns y (K,B,n), target (K,B,n), attention on j (K,B)."""
    K, B, L = keys.shape
    Ek = torch.gather(P['E'].unsqueeze(1).expand(K, B, -1, -1), 2,
                      keys.unsqueeze(-1).expand(K, B, L, P['E'].shape[-1]))                  # K,B,L,d
    kq = torch.gather(keys, 2, j.unsqueeze(-1)).squeeze(-1)                                 # K,B
    Eq = torch.gather(P['E'].unsqueeze(1).expand(K, B, -1, -1), 2,
                      kq.view(K, B, 1, 1).expand(K, B, 1, P['E'].shape[-1])).squeeze(2)      # K,B,d
    q = Eq @ P['WQ']                                                                        # K,B,d
    c = Ek @ P['WK'].unsqueeze(1)                                                           # K,B,L,d
    a = torch.softmax((c @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(d), -1)                 # K,B,L
    V = X @ P['WV'].transpose(1, 2).unsqueeze(1)                                            # K,B,L,m
    z = (a.unsqueeze(-1) * V).sum(2)                                                        # K,B,m
    y = torch.relu(z @ P['WO'].transpose(1, 2) + P['b'].unsqueeze(1))                       # K,B,n
    tgt = torch.gather(X, 2, j.view(K, B, 1, 1).expand(K, B, 1, X.shape[-1])).squeeze(2)
    aj = torch.gather(a, 2, j.view(K, B, 1)).squeeze(-1)
    return y, tgt, aj


def loss_k(cfg, y, tgt):
    I = cfg.imp ** torch.arange(cfg.n, dtype=y.dtype)
    return (I * (y - tgt) ** 2).sum(-1).mean(-1)                                            # K


def joint(P):
    return torch.cat([P['WV'], P['WO'].transpose(1, 2)], 2)                                 # K,m,2n


def split(Z, n):
    return Z[:, :, :n], Z[:, :, n:].transpose(1, 2)


def atilde_cols(W, m):
    """Normalized localization of the columns of W (K, m, n) over represented columns (norm > 0.5 max)."""
    nrm = W.norm(dim=1)
    rep = nrm > 0.5 * nrm.max(1, keepdim=True).values
    W2 = W ** 2
    fl = W2.max(1).values / W2.sum(1).clamp_min(1e-300)
    FL = (fl * rep).sum(1) / rep.sum(1)
    return (FL - F_M[m]) / (1 - F_M[m]), rep.sum(1)


def fourth(W):
    nrm = W.norm(dim=1)
    rep = nrm > 0.5 * nrm.max(1, keepdim=True).values
    u4 = ((W / nrm.unsqueeze(1).clamp_min(1e-300)) ** 4).sum(1)
    return (u4 * rep).sum(1) / rep.sum(1)


def mass_k90(W):
    """Weight-based patching count: fewest coordinates holding 90% of a represented column's squared norm."""
    nrm = W.norm(dim=1)
    rep = nrm > 0.5 * nrm.max(1, keepdim=True).values
    s = (W ** 2).sort(1, descending=True).values
    c = s.cumsum(1) / s.sum(1, keepdim=True).clamp_min(1e-300)
    k = (c < 0.9 - 1e-12).sum(1) + 1
    return (k * rep).sum(1) / rep.sum(1)


def metrics(cfg, P):
    Av, nv = atilde_cols(P['WV'], cfg.m)
    Ao, _ = atilde_cols(P['WO'].transpose(1, 2), cfg.m)
    return dict(A_V=Av, A_O=Ao, nrep=nv.double(), s4_V=fourth(P['WV']), k90_V=mass_k90(P['WV']).double())


def run(cfg, seeds, arms, start, T_from, T_to, T_sched, eval_data, snap_every=1000, replay=False, rel_tol=1e-12):
    """Run all (seed, arm) slots from `start` (dict name -> (S, ...) tensor, plus 'M','V' moment dicts and 't').
    Returns a dict of per-slot traces and end states."""
    S_ = len(seeds); A = len(arms); K = S_ * A
    sidx = torch.arange(K) // A
    arm = [arms[k % A] for k in range(K)]
    P = {nm: start[nm][sidx].clone() for nm in NAMES}
    M = {nm: start['M'][nm][sidx].clone() for nm in NAMES}
    V = {nm: start['V'][nm][sidx].clone() for nm in NAMES}
    t0 = int(start['t'])
    msk = lambda name: torch.tensor([a == name for a in arm]).view(-1, 1, 1)
    is_rm, is_rev, is_proc, is_alt = msk('rm'), msk('rev'), msk('proc'), msk('adam_alt')
    edit = (is_rm | is_rev | is_proc).view(-1)
    gm = [torch.Generator().manual_seed(int(s) * 7 + 11 + T_from) for s in seeds]
    ga = [torch.Generator().manual_seed(int(s) * 7 + 5_555_555 + T_from) for s in seeds]
    Zr = joint(P).clone() if replay else None
    Zprev = joint(P).clone() if replay else None
    acc = dict(tan2=torch.zeros(K, dtype=torch.float64), step2=torch.zeros(K, dtype=torch.float64),
               path=torch.zeros(K, dtype=torch.float64), proc_out=torch.zeros(K, dtype=torch.float64))
    trace = []

    def snap(t):
        with torch.no_grad():
            m_ = metrics(cfg, P)
            rec = {k: v.clone() for k, v in m_.items()}
            if replay:
                Pr = dict(P); Pr['WV'], Pr['WO'] = split(Zr, cfg.n)
                mr = metrics(cfg, Pr)
                rec.update({k + '_rep': v.clone() for k, v in mr.items()})
            rec['t'] = t
            trace.append(rec)

    snap(T_from)
    for t in range(T_from + 1, T_to + 1):
        dm = [batch(cfg, cfg.B, g) for g in gm]
        da = [batch(cfg, cfg.B, g) for g in ga]
        keys = torch.stack([dm[s][0] for s in range(S_)])[sidx]
        jj = torch.stack([dm[s][1] for s in range(S_)])[sidx]
        X = torch.stack([dm[s][2] for s in range(S_)])[sidx]
        if is_alt.any():
            ka = torch.stack([da[s][0] for s in range(S_)])[sidx]
            ja = torch.stack([da[s][1] for s in range(S_)])[sidx]
            Xa = torch.stack([da[s][2] for s in range(S_)])[sidx]
            al = is_alt.view(-1)
            keys = torch.where(al.view(-1, 1, 1), ka, keys); jj = torch.where(al.view(-1, 1), ja, jj)
            X = torch.where(al.view(-1, 1, 1, 1), Xa, X)
        for nm in NAMES:
            P[nm].requires_grad_(True)
        y, tgt, _ = forward(P, keys, jj, X, cfg.d)
        Lk = loss_k(cfg, y, tgt)
        G = torch.autograd.grad(Lk.sum(), [P[nm] for nm in NAMES])
        lr = cfg.lr * lr_factor(t, T_sched)
        tt = t0 + (t - T_from)
        with torch.no_grad():
            Dd = {}
            for nm, g in zip(NAMES, G):
                P[nm] = P[nm].detach()
                M[nm] = 0.9 * M[nm] + 0.1 * g
                V[nm] = 0.999 * V[nm] + 0.001 * g * g
                Dd[nm] = -lr * (M[nm] / (1 - 0.9 ** tt)) / ((V[nm] / (1 - 0.999 ** tt)).sqrt() + 1e-8)
            Z = joint(P)
            dZ = torch.cat([Dd['WV'], Dd['WO'].transpose(1, 2)], 2)
            s, U = torch.linalg.eigh(Z @ Z.transpose(1, 2))
            Om = skew_solve(Z, dZ, s, U, rel_tol)
            Tn = Om @ Z
            H = dZ - Tn
            nD = dZ.flatten(1).norm(dim=1).view(-1, 1, 1)
            acc['tan2'] += Tn.flatten(1).pow(2).sum(1)
            acc['step2'] += dZ.flatten(1).pow(2).sum(1)
            c = torch.where(is_rev, torch.tensor(-1.0, dtype=Z.dtype), torch.tensor(0.0, dtype=Z.dtype))
            E_ = H + c * Tn
            E_ = E_ * nD / E_.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-300)
            step = torch.where((is_rm | is_rev), E_, dZ)
            if is_proc.any():
                Bp = Z + dZ
                Rp = procrustes_R(Z, Bp)
                Zp = Rp @ Bp
                Pb = Zp.transpose(1, 2) @ Zp; Pa = Bp.transpose(1, 2) @ Bp
                acc['proc_out'] = torch.maximum(acc['proc_out'], (Pb - Pa).flatten(1).norm(dim=1) /
                                                Pa.flatten(1).norm(dim=1))
                step = torch.where(is_proc, Zp - Z, step)
            acc['path'] += step.flatten(1).norm(dim=1)
            Znew = Z + step
            P['WV'], P['WO'] = split(Znew, cfg.n)
            for nm in ['E', 'WQ', 'WK', 'b']:
                P[nm] = P[nm] + Dd[nm]
            if replay:
                Rr = procrustes_R(Zr, Znew)
                Zr = Rr @ Znew
        if (t - T_from) % snap_every == 0 or t == T_to:
            snap(t)
    with torch.no_grad():
        ke, je, Xe = eval_data
        y, tgt, aj = forward(P, ke[sidx], je[sidx], Xe[sidx], cfg.d)
        Lev = loss_k(cfg, y, tgt)
    end = dict(P={k: v.detach() for k, v in P.items()}, M=M, V=V, t=t0 + (T_to - T_from))
    return dict(arm=arm, sidx=sidx, trace=trace, acc=acc, Yeval=y, loss_eval=Lev, attn_j=aj.mean(1), end=end,
                Zr=Zr)
