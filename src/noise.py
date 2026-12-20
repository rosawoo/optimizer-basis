"""Matched-objective gradient-noise intervention (new study, protocol plans/PROTOCOL_v3.md).

Every slot k of a K-stack belongs to one seed and one arm. All slots of a seed share
- the initialization (Generator(seed)),
- the finite training set X_seed (N samples, Generator(1_000_003 * seed + 17)),
- the sequence of sampled minibatch indices (Generator(seed + 555_555); B indices drawn uniformly
  without replacement at every step),
- the schedule (warmup 200, cosine to 0.1).
Adam (beta=(0.9,0.999), eps=1e-8) is applied to
    g = g_full + lam * (g_batch - g_full),
where g_full is the exact gradient of the empirical objective (mean loss over X_seed) and g_batch
the gradient of the same per-sample loss averaged over the sampled minibatch. lam may switch at
step `switch` (lam_pre before, lam_post from switch+1 on); this gives branches from a common
checkpoint. Arm 'online' uses fresh samples from the data distribution (infinite data, lam = 1).

Update-size matching (protocol v3.1): a slot with key `mag_from` = <arm name> takes, at every step
and for each parameter tensor separately, its own Adam step direction rescaled to the Frobenius norm
of the step that the named arm of the same seed takes at that step. Moments are unaffected; only
the applied update is rescaled. Without `mag_from` nothing changes.

Isotropic noise (protocol v3.1): a slot with `iso: True` replaces the minibatch perturbation
lam * (g_batch - g_full) by a Gaussian direction with the same Frobenius norm, per parameter tensor
and per step (Generator(seed + 777_777)). It keeps the size of the perturbation and discards its
data-dependent structure.
"""
import math
import torch
from .tms import sample, forward, loss_per_model, fl_stat, fl_null, atilde
from .optimizers import lr_factor


def init_W(cfg, seed):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(cfg.m, cfg.n, generator=g) / math.sqrt(cfg.n)


@torch.no_grad()
def eval_metrics(cfg, W, b, xtest, ng):
    E = (W, b)
    _, y = forward(cfg, E, xtest)
    Lt = loss_per_model(cfg, y, xtest)
    FL, nrep = fl_stat(W)
    FL0 = fl_null(W, ng)
    G = W.transpose(1, 2) @ W
    diag = torch.diagonal(G, dim1=1, dim2=2) + b[:, :, 0]
    nfunc = (diag.clamp_min(0) >= 0.5).float().sum(1)
    return dict(test_loss=Lt, At=atilde(FL, FL0), nrep=nrep, nfunc=nfunc)


def run_noise(cfg, slots, N=2048, Bm=512, T=6000, log_every=250, test_seed=424242, n_test=32768,
              null_seed=4242, data_seed_online=31):
    """slots: list of dicts(seed, lr, lam_pre, lam_post, switch, online(bool)).
    Returns logs per slot and final (W, b)."""
    K = len(slots)
    seeds = sorted({s['seed'] for s in slots})
    si = {s: i for i, s in enumerate(seeds)}
    slot_seed = torch.tensor([si[s['seed']] for s in slots])
    # data: per-seed finite sets, identical for all slots of a seed
    X = torch.stack([sample(cfg, 1, N, torch.Generator().manual_seed(1_000_003 * s + 17))[0] for s in seeds])
    Xk = X[slot_seed]  # (K, n, N)
    idx_gens = [torch.Generator().manual_seed(s + 555_555) for s in seeds]
    online_gen = torch.Generator().manual_seed(data_seed_online)
    # common independent test set (same for every slot)
    xt = sample(cfg, 1, n_test, torch.Generator().manual_seed(test_seed))[0]
    xtest = xt.unsqueeze(0).expand(K, -1, -1)
    W = torch.stack([init_W(cfg, s['seed']) for s in slots]).requires_grad_(True)
    b = torch.zeros(K, cfg.n, 1, requires_grad=True)
    P = [W, b]
    mom = [torch.zeros_like(p) for p in P]
    vel = [torch.zeros_like(p) for p in P]
    lr = torch.tensor([s['lr'] for s in slots])
    online = torch.tensor([bool(s.get('online', False)) for s in slots])
    lam_pre = torch.tensor([float(s['lam_pre']) for s in slots])
    lam_post = torch.tensor([float(s['lam_post']) for s in slots])
    switch = torch.tensor([int(s.get('switch', T)) for s in slots])
    names = [(s['seed'], s.get('arm')) for s in slots]
    don = torch.tensor([names.index((s['seed'], s['mag_from'])) if s.get('mag_from') else -1 for s in slots])
    matched = don >= 0
    iso = torch.tensor([bool(s.get('iso', False)) for s in slots])
    iso_gens = {k: torch.Generator().manual_seed(int(s['seed']) + 777_777) for k, s in enumerate(slots) if s.get('iso')}
    assert not matched[don[matched]].any(), 'a magnitude donor must not itself be matched'
    ng = torch.Generator().manual_seed(null_seed)
    logs = [[] for _ in range(K)]
    acc = dict(noise=torch.zeros(K), gfull=torch.zeros(K), upd=torch.zeros(K), updsq=torch.zeros(K), cnt=0)
    cum = dict(D=torch.zeros(K), V=torch.zeros(K))
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, T + 1):
        # sampled minibatch indices per seed (shared across that seed's slots)
        I = torch.stack([torch.randperm(N, generator=g)[:Bm] for g in idx_gens])[slot_seed]  # (K, Bm)
        xb = torch.gather(Xk, 2, I.unsqueeze(1).expand(-1, cfg.n, -1))
        if online.any():
            xo = sample(cfg, int(online.sum()), Bm, online_gen)
            xb = xb.clone()
            xb[online] = xo
        _, yb = forward(cfg, (W, b), xb)
        gb = torch.autograd.grad(loss_per_model(cfg, yb, xb).sum(), P)
        _, yf = forward(cfg, (W, b), Xk)
        gf = torch.autograd.grad(loss_per_model(cfg, yf, Xk).sum(), P)
        lam = torch.where(torch.tensor(t) <= switch, lam_pre, lam_post)
        lam = torch.where(online, torch.ones_like(lam), lam)
        fac = lr_factor(t, T)
        with torch.no_grad():
            dW = None
            for i, p in enumerate(P):
                sh = (-1,) + (1,) * (p.dim() - 1)
                pert = lam.view(sh) * (gb[i] - gf[i])
                if iso.any():
                    pert = pert.clone()
                    for k, gk in iso_gens.items():
                        z = torch.randn(p.shape[1:], generator=gk)
                        pert[k] = z * (pert[k].norm() / z.norm().clamp_min(1e-30))
                g = torch.where(online.view(sh), gb[i], gf[i] + pert)
                mom[i].mul_(b1).add_(g, alpha=1 - b1)
                vel[i].mul_(b2).addcmul_(g, g, value=1 - b2)
                step = lr.view(sh) * fac * (mom[i] / (1 - b1 ** t)) / ((vel[i] / (1 - b2 ** t)).sqrt() + eps)
                if matched.any():
                    nrm = step.flatten(1).norm(dim=1)
                    scale = torch.where(matched, nrm[don.clamp_min(0)] / nrm.clamp_min(1e-30), torch.ones_like(nrm))
                    step = step * scale.view(sh)
                p.sub_(step)
                if i == 0:
                    dW, pW = step, pert
            acc['noise'] += pW.flatten(1).norm(dim=1) ** 2  # applied perturbation (= lam*(g_b-g_f) unless iso)
            acc['gfull'] += gf[0].flatten(1).norm(dim=1) ** 2
            un = dW.flatten(1).norm(dim=1)
            acc['upd'] += un
            cum['D'] += un
            cum['V'] += un ** 2
            acc['cnt'] += 1
        if t % log_every == 0 or t == T:
            with torch.no_grad():
                m = eval_metrics(cfg, W, b, xtest, ng)
                _, ytr = forward(cfg, (W, b), Xk)
                m['train_loss'] = loss_per_model(cfg, ytr, Xk)
                m['noise_rms'] = (acc['noise'] / acc['cnt']).sqrt()
                m['gfull_rms'] = (acc['gfull'] / acc['cnt']).sqrt()
                m['upd_mean'] = acc['upd'] / acc['cnt']
                m['cum_D'] = cum['D'].clone()  # sum_t ||dW_t||_F
                m['cum_V'] = cum['V'].clone()  # sum_t ||dW_t||_F^2
                acc = dict(noise=torch.zeros(K), gfull=torch.zeros(K), upd=torch.zeros(K), updsq=torch.zeros(K), cnt=0)
                for k in range(K):
                    logs[k].append(dict(t=t, **{kk: float(v[k]) for kk, v in m.items()}))
    return logs, W.detach(), b.detach()
