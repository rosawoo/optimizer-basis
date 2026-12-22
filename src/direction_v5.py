"""Directional test of the adaptive-sharpness hypothesis for Adam's orbit tangent (protocol v5, plans/PROTOCOL_v5.md).

Model and recipe as protocol v4.1 (src/continuation2.py): tied x_hat = ReLU(W^T W x + b); base Adam(0.064) for 6000
steps from W ~ N(0, 1/n) with Generator(s), fresh B=512 batches from Generator(s+333_333), bias rate eta;
continuation from Q_k W* (Q_1, Q_2 = the first two of haar(4, m, Generator(s+666_666)), as in v4.1), reset state,
eta_c = 0.016, warmup 200, cosine to 0.1 over a 12k schedule, batches from Generator(s+444_444). Continuation is run
to step 6000 of that schedule (the snapshots end there).

At each snapshot t (state after t-1 updates; Adam's proposal D_t for update t on that update's batch), with the bias
frozen and on an independent probe (4096 inputs, numpy default_rng(515151)):
  B_i      per-column Hessian block d^2 L / dW_{:,i}^2 (m x m), exact and Gauss-Newton (closed form below)
  Phi(W)   sum_i sum_j sqrt(max(B_i,jj, 0))  (Gauss-Newton blocks: primary; exact blocks: sensitivity)
  Phi(RW)  = sum_i sum_j sqrt((R B_i R^T)_jj) by O(m)-invariance of the loss at fixed bias
  T        Adam's orbit tangent Omega_D W (skew minimiser of ||D - Omega W||_F)
  P        steepest-descent tangent of Phi on the orbit in the Frobenius metric on W
  L        steepest-ascent tangent of FL (fixed represented set; hard max); L4 same for s4 = mean_i sum_j u_ji^4
  r        component of P orthogonal to L (incremental information)
  T_win    (sum over the next WIN updates of Omega_t) W_snap: the net orbit motion over a window, expressed at the
           snapshot state (single-step T is dominated by minibatch noise). dFL_win = FL change over the window.
Closed form (L = (1/N) sum_s sum_o I_o (relu(p_so) - x_so)^2, p_s = W^T W x_s + b, h_s = W x_s, a_so = I_o 1[p_so > 0]):
  dp_so/dW_{:,i} = delta_oi h_s + x_si w_o
  B^GN_i = (2/N) sum_s [ a_si (h_s h_s^T + x_si (h_s w_i^T + w_i h_s^T)) + x_si^2 sum_o a_so w_o w_o^T ]
  B^ex_i = B^GN_i + (4/N) sum_s a_si r_si x_si I,  r = relu(p) - x   (ReLU second derivative is zero off kinks)
"""
import math
import numpy as np
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve

SNAPS = [500, 1000, 2000, 4000, 6000]
T_SCHED = 12000
N_RAND = 8
WIN = 250   # window after each snapshot over which Adam's per-step Omega_t are summed (net orbit motion)


# ------------------------------------------------------------------ blocks and proxy (numpy, float64)
def probe(n, S, N=4096, seed=515151):
    g = np.random.default_rng(seed)
    return g.random((n, N)) * (g.random((n, N)) > S)


def blocks(W, b, X, imp):
    """Exact and Gauss-Newton per-column Hessian blocks, shape (n, m, m) each, and min |preactivation|."""
    m, n = W.shape
    N = X.shape[1]
    Iw = imp ** np.arange(n)
    Hs = W @ X                                   # (m, N)
    P = W.T @ Hs + b.reshape(-1, 1)              # (n, N)
    A = Iw[:, None] * (P > 0)                    # (n, N)
    Rr = np.maximum(P, 0) - X
    t1 = np.einsum('is,js,ks->ijk', A, Hs, Hs)
    v = np.einsum('is,is,js->ij', A, X, Hs)      # (n, m)
    t2 = np.einsum('ij,ki->ijk', v, W) + np.einsum('ji,ik->ijk', W, v)
    C = (X ** 2) @ A.T                           # C_io = sum_s x_si^2 a_so
    t3 = np.einsum('io,jo,ko->ijk', C, W, W)
    Bgn = 2.0 / N * (t1 + t2 + t3)
    corr = 4.0 / N * (A * Rr * X).sum(1)
    Bex = Bgn + corr[:, None, None] * np.eye(m)[None]
    return Bex, Bgn, float(np.abs(P).min())


def phi(Bs, R=None):
    d = np.einsum('ijj->ij', Bs if R is None else np.einsum('jk,ikl,ml->ijm', R, Bs, R))
    return float(np.sqrt(np.clip(d, 0, None)).sum()), int((d < 0).sum()), float(-d[d < 0].sum())


EXTRA_Q = ()     # exploratory (post hoc, not in protocol v5): other diagonal functionals sum_ij f(d_ij), see grad_phi_q


def grad_phi_q(Bs, q, floor_rel=1e-12):
    """Orbit gradient of sum_ij d_ij^q (q > 0) or of sum_ij log d_ij (q == 'log'); d = diag of rotated blocks."""
    d = np.einsum('ijj->ij', Bs)
    fl = floor_rel * max(d.max(), 1e-300)
    dd = np.maximum(d, fl)
    w = (1.0 / dd) if q == 'log' else q * dd ** (q - 1)
    w = np.where(d > fl, w, 0.0)
    G = 2 * np.einsum('ij,ilj->jl', w, Bs)
    return 0.5 * (G - G.T)


def grad_phi(Bs, floor_rel=1e-12):
    """Skew G with dPhi = <G, Omega> for W -> (I + Omega) W."""
    d = np.einsum('ijj->ij', Bs)
    fl = floor_rel * max(d.max(), 1e-300)
    s = np.where(d > fl, 1.0 / np.sqrt(np.maximum(d, fl)), 0.0)          # (n, m)
    G = np.einsum('ij,ilj->jl', s, Bs)                                   # G[j,l] = sum_i B_i[l,j] / sqrt(B_i[j,j])
    return 0.5 * (G - G.T)


def rep_of(W):
    nr = np.linalg.norm(W, axis=0)
    return nr > 0.5 * nr.max()


def fl(W, rep):
    W2 = W[:, rep] ** 2
    return float((W2.max(0) / W2.sum(0)).mean())


def s4(W, rep):
    U = W[:, rep] / np.linalg.norm(W[:, rep], axis=0)
    return float((U ** 4).sum(0).mean())


def grad_fl(W, rep):
    Wr = W[:, rep]
    k = np.argmax(Wr ** 2, 0)
    nr2 = (Wr ** 2).sum(0)
    G = np.zeros((W.shape[0], W.shape[0]))
    for c in range(Wr.shape[1]):
        G[k[c]] += 2 * Wr[k[c], c] * Wr[:, c] / nr2[c]
    G /= Wr.shape[1]
    return 0.5 * (G - G.T)


def grad_s4(W, rep):
    U = W[:, rep] / np.linalg.norm(W[:, rep], axis=0)
    G = 4 * (U ** 3) @ U.T / U.shape[1]
    return 0.5 * (G - G.T)


def tangent_of(W, G):
    """Steepest-ascent orbit tangent Omega* W for a skew gradient G, Frobenius metric on W:
    <Omega W, Omega* W> = <Omega, G> for all skew Omega  <=>  Omega* S + S Omega* = 2 G, S = W W^T."""
    S = W @ W.T
    s, U = np.linalg.eigh(S)
    Ct = U.T @ (2 * G) @ U
    den = s[:, None] + s[None, :]
    Om = U @ (Ct / np.maximum(den, 1e-12 * s.max())) @ U.T
    Om = 0.5 * (Om - Om.T)
    return Om @ W, Om


def expm_skew(Om):
    return torch.linalg.matrix_exp(torch.tensor(Om)).numpy()


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a * b).sum() / (na * nb)) if na > 1e-12 and nb > 1e-12 else float('nan')


# ------------------------------------------------------------------ the run
def run_v5(cfg, seed, snaps=SNAPS, nrot=2, fd_check=True, n_rand=N_RAND):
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
    grand = np.random.default_rng(int(seed) + 999_999)
    X = probe(cfg.n, cfg.S)
    rows, checks = [], []
    pend = {}    # snapshot -> (rows, per-slot data, accumulated Omega)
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
            need = t in snaps or len(pend) > 0
            if need:
                Wd, Dd = W.double(), D.double()
                s_, U_ = eig_S(Wd)
                OmD = skew_solve(Wd, Dd, s_, U_)
                for s0 in list(pend):
                    if t == s0 + WIN:                     # state now = after the WIN updates s0 .. s0+WIN-1
                        close_window(pend.pop(s0), W.double().numpy())
                    else:
                        pend[s0]['Om'] += OmD.numpy()
            if t in snaps:
                pend[t] = dict(Om=OmD.numpy().copy(), W0=Wd.numpy().copy(), slots={}, rows={})
                for k, (arm, rk) in enumerate(slots):
                    Wn, bn = Wd[k].numpy(), b[k].double().numpy().ravel()
                    Tn, Om = (OmD[k] @ Wd[k]).numpy(), OmD[k].numpy()
                    rep = rep_of(Wn)
                    row = dict(seed=int(seed), arm=arm, start=int(rk), t=int(t), nD=float(Dd[k].norm()),
                               nT=float(np.linalg.norm(Tn)), FL=fl(Wn, rep), S4=s4(Wn, rep), nrep=int(rep.sum()))
                    pend[t]['rows'][k] = row
                    if arm == 'scalv':
                        rows.append(row); continue
                    Bex, Bgn, minp = blocks(Wn, bn, X, cfg.imp)
                    row['min_abs_preact'] = minp
                    Lf, _ = tangent_of(Wn, grad_fl(Wn, rep))
                    L4, _ = tangent_of(Wn, grad_s4(Wn, rep))
                    row.update(cos_T_L=cos(Tn, Lf), cos_T_L4=cos(Tn, L4), nL=float(np.linalg.norm(Lf)))
                    for tag, Bs in [('gn', Bgn), ('ex', Bex)]:
                        ph, nneg, negmass = phi(Bs)
                        Pt, _ = tangent_of(Wn, grad_phi(Bs))
                        Pd = -Pt                                    # steepest DEcrease of Phi
                        rr = Pd - (Pd * Lf).sum() / max((Lf * Lf).sum(), 1e-300) * Lf
                        r4 = Pd - (Pd * L4).sum() / max((L4 * L4).sum(), 1e-300) * L4
                        # finite orbit steps at fixed bias: Adam's tangent, reversed, norm-matched random (mean of n_rand)
                        E, Ei = expm_skew(Om), expm_skew(-Om)
                        dphi_T = phi(Bs, E)[0] - ph
                        dphi_rev = phi(Bs, Ei)[0] - ph
                        dr = []
                        for _ in range(n_rand):
                            A = grand.standard_normal((cfg.m, cfg.m)); A = 0.5 * (A - A.T)
                            A *= np.linalg.norm(Tn) / max(np.linalg.norm(A @ Wn), 1e-300)
                            dr.append(phi(Bs, expm_skew(A))[0] - ph)
                        row.update({f'phi_{tag}': ph, f'nneg_{tag}': nneg, f'negmass_{tag}': negmass,
                                    f'cos_T_P_{tag}': cos(Tn, Pd), f'cos_P_L_{tag}': cos(Pd, Lf),
                                    f'cos_P_L4_{tag}': cos(Pd, L4),
                                    f'cos_T_r_{tag}': cos(Tn, rr), f'nr_over_nP_{tag}': float(np.linalg.norm(rr) / max(np.linalg.norm(Pd), 1e-300)),
                                    f'cos_T_r4_{tag}': cos(Tn, r4),
                                    f'dphi_T_{tag}': dphi_T, f'dphi_rev_{tag}': dphi_rev, f'dphi_rand_{tag}': float(np.mean(dr)),
                                    f'nP_{tag}': float(np.linalg.norm(Pd))})
                        pend[t]['slots'].setdefault(k, {})[tag] = (Pd, rr, Bs, ph, r4)
                        if tag == 'gn':
                            for q in EXTRA_Q:
                                pend[t]['slots'][k][f'q{q}'] = -tangent_of(Wn, grad_phi_q(Bs, q))[0]
                    pend[t]['slots'][k]['L'] = (Lf, L4, rep)
                    rows.append(row)
                    if fd_check and t == snaps[0]:
                        checks.append(verify(Wn, bn, X, cfg.imp, rep, Bex, Bgn, grand, seed, rk))
            W = W + D; b = b + Db
    return rows, checks


def close_window(P, W_end):
    """Window metrics: net orbit motion T_win = (sum Omega_t) W_snap against the snapshot's candidate directions,
    the realised FL change over the window, and the proxy change under exp(sum Omega_t) at frozen bias."""
    for k, row in P['rows'].items():
        W0 = P['W0'][k]
        Om = P['Om'][k]
        Tw = Om @ W0
        row['nTwin'] = float(np.linalg.norm(Tw))
        if row['arm'] == 'scalv':
            continue
        Lf, L4, rep = P['slots'][k]['L']
        row['dFL_win'] = fl(W_end[k], rep) - row['FL']
        row['dS4_win'] = s4(W_end[k], rep) - row['S4']
        row.update(cosw_T_L=cos(Tw, Lf), cosw_T_L4=cos(Tw, L4))
        for q in EXTRA_Q:
            row[f'cosw_T_q{q}'] = cos(Tw, P['slots'][k][f'q{q}'])
        E = expm_skew(Om)
        row['dFL_win_rot'] = fl(E @ W0, rep) - row['FL']
        for tag in ('gn', 'ex'):
            Pd, rr, Bs, ph, r4 = P['slots'][k][tag]
            row.update({f'cosw_T_P_{tag}': cos(Tw, Pd), f'cosw_T_r_{tag}': cos(Tw, rr), f'cosw_T_r4_{tag}': cos(Tw, r4),
                        f'dphiw_T_{tag}': phi(Bs, E)[0] - ph, f'dphiw_rev_{tag}': phi(Bs, E.T)[0] - ph})


def verify(W, b, X, imp, rep, Bex, Bgn, rng, seed, rk, h=1e-5):
    """Finite-difference checks of every analytic orbit derivative (small positive and negative plane rotations)
    and of the block transform Phi(RW) = Phi(R B R^T) against blocks recomputed at RW."""
    m = W.shape[0]
    out = dict(seed=int(seed), start=int(rk))
    errs = {'phi_gn': [], 'phi_ex': [], 's4': [], 'fl': []}
    for _ in range(3):
        i, j = rng.choice(m, 2, replace=False)
        E = np.zeros((m, m)); E[i, j], E[j, i] = 1, -1
        Rp, Rm = expm_skew(h * E), expm_skew(-h * E)
        for tag, Bs in [('phi_gn', Bgn), ('phi_ex', Bex)]:
            fd = (phi(Bs, Rp)[0] - phi(Bs, Rm)[0]) / (2 * h)
            an = float((grad_phi(Bs) * E).sum())
            errs[tag].append(abs(fd - an) / max(abs(an), 1e-8))
        fd = (s4(Rp @ W, rep) - s4(Rm @ W, rep)) / (2 * h)
        errs['s4'].append(abs(fd - float((grad_s4(W, rep) * E).sum())) / max(abs(fd), 1e-8))
        fd = (fl(Rp @ W, rep) - fl(Rm @ W, rep)) / (2 * h)
        errs['fl'].append(abs(fd - float((grad_fl(W, rep) * E).sum())) / max(abs(fd), 1e-8))
    out.update({f'fd_relerr_{k}': float(max(v)) for k, v in errs.items()})
    tg, te = [], []
    for _ in range(3):                      # three random rotations: transformed blocks vs blocks recomputed at RW
        A = rng.standard_normal((m, m)); A = A - A.T
        R = expm_skew(A / np.linalg.norm(A))
        Bex2, Bgn2, _ = blocks(R @ W, b, X, imp)
        tg.append(abs(phi(Bgn, R)[0] - phi(Bgn2)[0]) / phi(Bgn2)[0])
        te.append(abs(phi(Bex, R)[0] - phi(Bex2)[0]) / phi(Bex2)[0])
    out['transform_relerr_gn'], out['transform_relerr_ex'] = float(max(tg)), float(max(te))
    return out
