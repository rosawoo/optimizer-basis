"""Orientation-only replays of Adam's rotation sequence (rev6, exploratory).

Ordinary Adam continuation as v4.1 (base Adam 0.064 for 6k steps; Haar copy; reset state; eta 0.016, warmup 200,
cosine to 0.1 over 12k steps; batches Generator(s+444_444)). At each update t the orbit generator Omega_t of Adam's
proposal is computed (Frobenius projection). Three rotations are accumulated and applied to the *frozen* start W0:
  orig   R <- expm(Omega_t) R                   (Adam's own sequence)
  conj   R <- expm(U Omega_t U^T) R             (one fixed Haar U per copy: same temporal structure, other orientation)
  fresh  R <- expm(V_t Omega_t V_t^T) R         (a new Haar V_t every update: no temporal coherence)
Conjugation preserves ||Omega_t||_F; the weight-space lengths ||Omega_t W0|| differ and are logged."""
import numpy as np
import torch
from .tms import sample, forward, loss_per_model, haar
from .intervene import adam_train
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve


def fl_np(W):
    nr = np.linalg.norm(W, axis=0); rep = nr > 0.5 * nr.max(); W2 = W ** 2
    return float((W2.max(0) / W2.sum(0))[rep].mean())


def run_conj(cfg, seed, nrot=4, T=12000, eta_c=0.016):
    torch.set_default_dtype(torch.float32)
    Wb, bb = adam_train(cfg, [seed], 0.064, 6000)[:2]
    Q = haar(nrot, cfg.m, torch.Generator().manual_seed(int(seed) + 666_666))
    W = torch.stack([Q[k] @ Wb[0] for k in range(nrot)]).clone(); b = bb[0].unsqueeze(0).repeat(nrot, 1, 1).clone()
    W0 = W.double().numpy().copy()
    MW, VW, Mb, Vb = [torch.zeros_like(x) for x in (W, W, b, b)]
    gen = torch.Generator().manual_seed(int(seed) + 444_444)
    rng = np.random.default_rng(int(seed) + 121_212)
    m = cfg.m
    U = np.stack([np.linalg.qr(rng.standard_normal((m, m)))[0] for _ in range(nrot)])
    R = {k: np.eye(m)[None].repeat(nrot, 0) for k in ('orig', 'conj', 'fresh')}
    L = {k: np.zeros(nrot) for k in ('orig', 'conj', 'fresh')}
    gen_len = np.zeros(nrot)
    for t in range(1, T + 1):
        x = sample(cfg, 1, cfg.B, gen)[0].unsqueeze(0).expand(nrot, -1, -1)
        Wg, bg = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        fac = lr_factor(t, T)
        with torch.no_grad():
            MW = 0.9 * MW + 0.1 * gW; Mb = 0.9 * Mb + 0.1 * gb
            VW = 0.999 * VW + 0.001 * gW * gW; Vb = 0.999 * Vb + 0.001 * gb * gb
            bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            D = -eta_c * fac * (MW / bc1) / ((VW / bc2).sqrt() + 1e-8)
            Db = -eta_c * fac * (Mb / bc1) / ((Vb / bc2).sqrt() + 1e-8)
            Wd = W.double(); s_, U_ = eig_S(Wd)
            Om = skew_solve(Wd, D.double(), s_, U_).numpy()
            Vt = np.stack([np.linalg.qr(rng.standard_normal((m, m)))[0] for _ in range(nrot)])
            for k, G in (('orig', Om), ('conj', U @ Om @ U.transpose(0, 2, 1)), ('fresh', Vt @ Om @ Vt.transpose(0, 2, 1))):
                E = torch.linalg.matrix_exp(torch.from_numpy(G)).numpy()
                Wc = R[k] @ W0
                L[k] += np.linalg.norm(G @ Wc, axis=(1, 2))
                R[k] = E @ R[k]
            gen_len += np.linalg.norm(Om, axis=(1, 2))
            W = W + D; b = b + Db
    rows = []
    for c in range(nrot):
        r = dict(seed=int(seed), copy=c, FL0=fl_np(W0[c]), FL_adam=fl_np(W[c].double().numpy()), gen_len=float(gen_len[c]))
        for k in R:
            r[f'FL_{k}'] = fl_np(R[k][c] @ W0[c]); r[f'wlen_{k}'] = float(L[k][c])
        rows.append(r)
    return rows
