"""Direction experiments (exploratory; plans/PROTOCOL_v4.md, Part B). Held-out seeds, never used elsewhere.

early: Adam from scratch, eta=0.004 (warmup 200, cosine over 1500), bias rate 0.3*eta, fresh B=512 batches,
       init scale 1 and 4, C1 and C2, seeds 9700-9707. For every step t <= 300 and every represented column
       with a unique dominant coordinate k (w_k^2 >= 1.05 * second largest), log
         actual  dphi = phi(w + d) - phi(w),  phi = w_k^2 / ||w||^2,
         linear  dphi_lin  = (2 / ||w||^2) (w_k d_k - phi w.d),
         sign    dphi_sign = s (2 a / ||w||^2) |w_k| (1 - |w_k| ||w||_1 / ||w||^2),
       where s = sign(d . sign(w)) (growth +1 / shrink -1) and a = mean_j |d_j| (the +-a sign(w) step that
       matches d's mean coordinate size), plus cos(d, sign(w)); and per step the tangent (rotational) part
       of the change in FL, FL(e^Om W) - FL(W), next to the total change.
late:  Section 4 checkpoints recipe (base Adam 0.064, 6000 steps, bias rate eta) on seeds 9710-9713, C1 and C2.
       Starts Q = expm(s A) (A random skew, ||A||_F = 1) for s in a grid, plus 2 Haar starts; state reset;
       ordinary Adam vs scalar-second-moment Adam (scalv), eta=0.016, warmup 200, then CONSTANT; 1200 steps.
Usage: python scripts/run_direction.py {early|late}"""
import math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
S_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]


def early_job(job):
    from src.tms import Cfg, sample, forward, loss_per_model
    from src.continuation import eig_S, skew_solve, fl_parts
    from src.optimizers import lr_factor
    torch.set_num_threads(1)
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(n=n, m=m, S=S, imp=imp, B=512)
    seeds, scale, eta, T, Te = job['seeds'], job['scale'], 0.004, 1500, 300
    K = len(seeds)
    W = torch.stack([scale * torch.randn(m, n, generator=torch.Generator().manual_seed(int(s))) / math.sqrt(n) for s in seeds]).double()
    b = torch.zeros(K, n, 1, dtype=torch.float64)
    M = [torch.zeros_like(W), torch.zeros_like(b)]
    V = [torch.zeros_like(W), torch.zeros_like(b)]
    gens = [torch.Generator().manual_seed(int(s) + 333_333) for s in seeds]
    rec = {k: np.zeros((Te, K, n)) for k in ['act', 'lin', 'sgn', 'cos', 'ok']}
    step = {k: np.zeros((Te, K)) for k in ['dFL', 'rot']}
    for t in range(1, Te + 1):
        x = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens]).double()
        Wg, bg = W.clone().requires_grad_(True), b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        fac = lr_factor(t, T)
        with torch.no_grad():
            ups = []
            for i in range(2):
                M[i] = 0.9 * M[i] + 0.1 * gs[i]
                V[i] = 0.999 * V[i] + 0.001 * gs[i] ** 2
                ups.append(-(1.0 if i == 0 else 0.3) * eta * fac * (M[i] / (1 - 0.9 ** t)) / ((V[i] / (1 - 0.999 ** t)).sqrt() + 1e-8))
            d = ups[0]
            W2 = W ** 2
            nn2 = W2.sum(1)
            k = W2.argmax(1, keepdim=True)
            top = W2.max(1).values
            second = W2.scatter(1, k, -1.0).max(1).values
            nr = nn2.sqrt()
            rep = nr > 0.5 * nr.max(1, keepdim=True).values
            ok = rep & (top >= 1.05 * second)
            phi = top / nn2
            wk = torch.gather(W, 1, k).squeeze(1)
            dk = torch.gather(d, 1, k).squeeze(1)
            wd = (W * d).sum(1)
            lin = 2 / nn2 * (wk * dk - phi * wd)
            sg = torch.sign(W)
            s_dir = torch.sign((d * sg).sum(1))
            a = d.abs().mean(1)
            l1 = W.abs().sum(1)
            sgn = s_dir * 2 * a / nn2 * wk.abs() * (1 - wk.abs() * l1 / nn2)
            Wn = W + d
            phin = torch.gather(Wn ** 2, 1, k).squeeze(1) / (Wn ** 2).sum(1)
            cosv = (d * sg).sum(1) / (d.norm(dim=1) * sg.norm(dim=1)).clamp_min(1e-300)
            for key, v in [('act', phin - phi), ('lin', lin), ('sgn', sgn), ('cos', cosv), ('ok', ok.double())]:
                rec[key][t - 1] = v.numpy()
            s_, U = eig_S(W)
            Om = skew_solve(W, d, s_, U)
            f0 = fl_parts(W)[0]
            step['rot'][t - 1] = (fl_parts(torch.linalg.matrix_exp(Om) @ W)[0] - f0).numpy()
            step['dFL'][t - 1] = (fl_parts(Wn)[0] - f0).numpy()
            W, b = Wn, b + ups[1]
    out = f"results/direction/early__{job['cid']}__x{job['scale']:g}.npz"
    np.savez_compressed(out, seeds=np.array(seeds), **{f'col_{k}': v for k, v in rec.items()}, **{f'step_{k}': v for k, v in step.items()})
    print('done', out, flush=True)


def late_job(job):
    from src.tms import Cfg
    from src.continuation import run_continuation
    from src.intervene import adam_train
    from src.tms import haar
    torch.set_num_threads(1)
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(n=n, m=m, S=S, imp=imp, B=512)
    seeds = job['seeds']
    base = adam_train(cfg, seeds, 0.064, 6000)
    Qs = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s) + 555_555)
        L = [torch.eye(m)]
        for sc in S_GRID:
            A = torch.randn(m, m, generator=g)
            A = A - A.T
            A = A / A.norm()
            L.append(torch.linalg.matrix_exp(sc * A))
        L += list(haar(2, m, g))
        Qs.append(torch.stack(L))
    Qs = torch.stack(Qs)
    nrot = Qs.shape[1] - 1
    r = run_continuation(cfg, seeds, 0.016, T=1200, nrot=nrot, base=base, arms={'adam', 'scalv'}, Qs=Qs,
                         cosine=False, snap_t=[0, 1, 2, 5, 10, 50, 100, 200, 400, 700, 1200])
    out = f"results/direction/late__{job['cid']}__s{seeds[0]}.npz"
    np.savez_compressed(out, W=r['W'].numpy(), b=r['b'].numpy(), t=np.array(r['t']), arm=np.array(r['arm']),
                        rot=np.array(r['rot']), seed=np.array(r['seed']), s_grid=np.array(S_GRID + [-1, -1]),
                        **{f'acc_{k}': np.stack([l[k].numpy() for l in r['acc']]) for k in ['rot', 'geom', 'tsq', 'lensq']})
    print('done', out, flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    part = sys.argv[1]
    os.makedirs('results/direction', exist_ok=True)
    if part == 'early':
        J = [dict(cid=c, scale=sc, seeds=list(range(9700, 9708))) for c in CONFIGS for sc in [1.0, 4.0]]
        f = early_job
    else:
        J = [dict(cid=c, seeds=[s]) for c in CONFIGS for s in range(9710, 9714)]
        f = late_job
    with mp.get_context('fork').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4, maxtasksperchild=1) as p:
        p.map(f, J, chunksize=1)
    print('DIRECTION DONE', part, flush=True)
