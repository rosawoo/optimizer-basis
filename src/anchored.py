"""Anchored-curvature intervention (rev6). Changes the local curvature at fixed weights, predictions, optimizer state
and first gradient, and asks whether Adam's orbit motion turns the way the curvature proxy predicts.

Start: base Adam(0.064, 6k) checkpoint, Haar copy (Generator(seed+666_666)), continuation as protocol v5 (eta 0.016,
warmup 200, cosine over a 12k schedule, batches Generator(seed+444_444)) up to update t0; the full state (W, b, both
moments, step index) is cloned into every arm, which then share the next H batches.
Penalty added to every minibatch objective in arm A:  (lam / 2) <A, W^T W - G0>_F^2,  G0 = W0^T W0, A symmetric n x n.
It depends on W only through W^T W (exact hidden-rotation symmetry); it and its gradient vanish at W0; its Hessian at W0
is 4 lam vec(W0 A) vec(W0 A)^T, which adds 4 lam v_i v_i^T to column i's block (v = W0 A) and the same to Gauss-Newton.
Bank: NB Gaussian symmetric A normalized to ||W0 A||_F = 1, so every bank member adds the same Hessian trace 4 lam;
lam = kappa * tr(H_GN) / 4. Selection uses the start only: the pair (A1, A2) with the most separated predicted proxy-descent
directions u_A (unit), and a random other member Ar as a matched-trace control.
Outcome: realized net orbit motion T = (sum_t Omega_t) W0 over H updates in each arm; differential motion T_A1 - T_A2
against delta = (u_A1 - u_A2)/||u_A1 - u_A2||."""
import numpy as np
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve
from .direction_v5 import blocks, probe, grad_phi, grad_phi_q, tangent_of, T_SCHED
QS = ('log', 0.25, 2.0)          # secondary: other diagonal functionals (descent directions); 0.5 is the proxy


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a * b).sum() / (na * nb)) if na > 1e-14 and nb > 1e-14 else float('nan')


def adam_step(W, b, MW, VW, Mb, Vb, vs, gW, gb, t, scalar):
    MW = 0.9 * MW + 0.1 * gW; Mb = 0.9 * Mb + 0.1 * gb
    VW = 0.999 * VW + 0.001 * gW * gW; Vb = 0.999 * Vb + 0.001 * gb * gb
    vs = 0.999 * vs + 0.001 * (gW * gW).mean((1, 2), keepdim=True)
    bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    fac = lr_factor(t, T_SCHED, cosine=True)
    den = torch.where(scalar, (vs / bc2).sqrt(), (VW / bc2).sqrt()) + 1e-8
    D = -0.016 * fac * (MW / bc1) / den
    Db = -0.016 * fac * (Mb / bc1) / ((Vb / bc2).sqrt() + 1e-8)
    return D, Db, MW, VW, Mb, Vb, vs


def prepare(cfg, seed, t0s, copy=0):
    """Runs the v5 continuation once and returns the cloned states at each t0 (state before update t0)."""
    Wb, bb = adam_train(cfg, [seed], 0.064, 6000)[:2]
    Q = haar(4, cfg.m, torch.Generator().manual_seed(int(seed) + 666_666))[copy]
    W = (Q @ Wb[0]).double().unsqueeze(0); b = bb[0].double().unsqueeze(0)
    MW, VW, Mb, Vb = torch.zeros_like(W), torch.zeros_like(W), torch.zeros_like(b), torch.zeros_like(b)
    vs = torch.zeros(1, 1, 1, dtype=torch.float64)
    gen = torch.Generator().manual_seed(int(seed) + 444_444)
    states = {}
    for t in range(1, max(t0s) + 1):
        if t in t0s:
            states[t] = dict(W=W.clone(), b=b.clone(), MW=MW.clone(), VW=VW.clone(), Mb=Mb.clone(), Vb=Vb.clone(),
                             vs=vs.clone(), gen_state=gen.get_state().clone())
        x = sample(cfg, 1, cfg.B, gen)[0].unsqueeze(0).double()
        Wg, bg = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        with torch.no_grad():
            D, Db, MW, VW, Mb, Vb, vs = adam_step(W, b, MW, VW, Mb, Vb, vs, gW, gb, t, torch.tensor(False))
            W = W + D; b = b + Db
    return states


def choose(W0, b0, cfg, NB, kappa, rng, X):
    _, Bgn, _ = blocks(W0, b0, X, cfg.imp)
    trH = float(np.einsum('ijj->', Bgn))
    lam = kappa * trH / 4.0
    n = W0.shape[1]
    bank = []
    for _ in range(NB):
        A = rng.standard_normal((n, n)); A = 0.5 * (A + A.T); A /= np.linalg.norm(W0 @ A)
        V = W0 @ A                                                  # column i of V is v_i
        Badd = Bgn + 4 * lam * np.einsum('ji,ki->ijk', V, V)
        u = -tangent_of(W0, grad_phi(Badd))[0]
        uq = {q: -tangent_of(W0, grad_phi_q(Badd, q))[0] for q in QS}
        bank.append((A, u / np.linalg.norm(u), {q: v / np.linalg.norm(v) for q, v in uq.items()}))
    u0 = -tangent_of(W0, grad_phi(Bgn))[0]; u0 /= np.linalg.norm(u0)
    C = np.array([[float((x[1] * y[1]).sum()) for y in bank] for x in bank])
    i, j = np.unravel_index(np.argmin(C + 2 * np.eye(NB)), C.shape)
    r = rng.choice([k for k in range(NB) if k not in (i, j)])
    return dict(lam=lam, trH=trH, A1=bank[i][0], A2=bank[j][0], Ar=bank[r][0], u1=bank[i][1], u2=bank[j][1], ur=bank[r][1], u0=u0,
                uq1=bank[i][2], uq2=bank[j][2],
                sep_cos=float(C[i, j]), bank_cos_median=float(np.median(C[np.triu_indices(NB, 1)])),
                cos_u1_u0=float((bank[i][1] * u0).sum()), cos_u2_u0=float((bank[j][1] * u0).sum()))


def run_arms(cfg, st, sel, H, X):
    """Arms: (none, A1, A2, Ar) with coordinatewise Adam, (none, A1, A2) with scalar second moment (transported:
    vs = mean of the coordinatewise VW at the clone). Same batches for all arms."""
    names = [('none', False), ('A1', False), ('A2', False), ('Ar', False), ('none', True), ('A1', True), ('A2', True)]
    K = len(names)
    W = st['W'].repeat(K, 1, 1); b = st['b'].repeat(K, 1, 1)
    MW, VW, Mb, Vb = [st[k].repeat(K, 1, 1) for k in ('MW', 'VW', 'Mb', 'Vb')]
    vs = st['VW'].mean((1, 2), keepdim=True).repeat(K, 1, 1)
    scalar = torch.tensor([s for _, s in names]).view(-1, 1, 1)
    Amat = torch.stack([torch.zeros(cfg.n, cfg.n, dtype=torch.float64) if a == 'none' else torch.from_numpy(sel[a])
                        for a, _ in names])
    lam = sel['lam']
    W0 = st['W'][0].clone(); G0 = W0.T @ W0
    gen = torch.Generator(); gen.set_state(st['gen_state'])
    t0 = st['t0']
    Om_sum = torch.zeros(K, cfg.m, cfg.m, dtype=torch.float64)
    first = None; lens = torch.zeros(K, dtype=torch.float64)
    for t in range(t0, t0 + H):
        x = sample(cfg, 1, cfg.B, gen)[0].unsqueeze(0).expand(K, -1, -1).double()
        Wg, bg = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        dG = Wg.transpose(1, 2) @ Wg - G0
        pen = 0.5 * lam * (Amat * dG).sum((1, 2)) ** 2
        gW, gb = torch.autograd.grad((loss_per_model(cfg, y, x) + pen).sum(), [Wg, bg])
        with torch.no_grad():
            D, Db, MW, VW, Mb, Vb, vs = adam_step(W, b, MW, VW, Mb, Vb, vs, gW, gb, t, scalar)
            if first is None:
                first = D.clone()
            s_, U_ = eig_S(W)
            Om_sum += skew_solve(W, D, s_, U_)
            lens += D.pow(2).sum((1, 2)).sqrt()
            W = W + D; b = b + Db
    Wn, bn = W.numpy(), b.numpy()
    T = (Om_sum @ st['W'][0]).numpy()
    # stability: unpenalized loss on an independent probe, predictions, Gram drift
    Xp = X
    Iw = cfg.imp ** np.arange(cfg.n)
    Y = [np.maximum(Wn[k].T @ (Wn[k] @ Xp) + bn[k], 0) for k in range(K)]
    W0n, b0n = st['W'][0].numpy(), st['b'][0].numpy()
    Y0 = np.maximum(W0n.T @ (W0n @ Xp) + b0n, 0)
    Gr = [Wn[k].T @ Wn[k] for k in range(K)]
    res = dict(names=[f"{a}{'_scal' if s else ''}" for a, s in names],
               first_update_maxdiff=float((first - first[0:1]).abs().amax((1, 2))[:4].max()),
               loss=[float((Iw[:, None] * (Y[k] - Xp) ** 2).sum(0).mean()) for k in range(K)],
               pred_vs_none=[float(np.linalg.norm(Y[k] - Y[0]) / np.linalg.norm(Y0)) for k in range(K)],
               gram_drift=[float(np.linalg.norm(Gr[k] - G0.numpy()) / np.linalg.norm(G0.numpy())) for k in range(K)],
               step_len=lens.numpy().tolist(), nT=[float(np.linalg.norm(T[k])) for k in range(K)],
               var_aniso=[float(VW[k].std() / VW[k].mean()) for k in range(K)])
    d = sel['u1'] - sel['u2']; d /= np.linalg.norm(d)
    dT = T[1] - T[2]
    res.update(cos_dT_delta=_cos(dT, d), proj_dT_delta=float((dT * d).sum()), n_dT=float(np.linalg.norm(dT)),
               n_T_none=float(np.linalg.norm(T[0])),
               cos_T1_u1=_cos(T[1], sel['u1']), cos_T2_u2=_cos(T[2], sel['u2']), cos_T0_u0=_cos(T[0], sel['u0']),
               cos_T1mT0_u1mu0=_cos(T[1] - T[0], sel['u1'] - sel['u0']), cos_T2mT0_u2mu0=_cos(T[2] - T[0], sel['u2'] - sel['u0']),
               cos_TrmT0_urmu0=_cos(T[3] - T[0], sel['ur'] - sel['u0']),
               n_dT_scal=float(np.linalg.norm(T[5] - T[6])), nT_scal=float(np.linalg.norm(T[4])),
               cos_dT_scal_delta=_cos(T[5] - T[6], d))
    for q in sel['uq1']:
        dq = sel['uq1'][q] - sel['uq2'][q]
        res[f'cos_dT_delta_q{q}'] = _cos(dT, dq)
    return res


def run_anchor(cfg, seed, t0s=(1000, 4000), copies=(0, 1), H=250, NB=32, kappas=(1.0,)):
    rng = np.random.default_rng(int(seed) + 888_888)
    X = probe(cfg.n, cfg.S)
    out = []
    for c in copies:
        sts = prepare(cfg, seed, t0s, copy=c)
        for t0, st in sts.items():
            st['t0'] = t0
            W0, b0 = st['W'][0].numpy(), st['b'][0].numpy().ravel()
            for kappa in kappas:
                sel = choose(W0, b0, cfg, NB, kappa, rng, X)
                r = run_arms(cfg, st, sel, H, X)
                r.update(seed=int(seed), copy=int(c), t0=int(t0), kappa=float(kappa), lam=sel['lam'], trH=sel['trH'],
                         sep_cos=sel['sep_cos'], bank_cos_median=sel['bank_cos_median'], cos_u1_u0=sel['cos_u1_u0'],
                         cos_u2_u0=sel['cos_u2_u0'])
                out.append(r)
    return out
