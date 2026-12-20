"""Attack checks (scratch seeds 5000+, data_seed 77)."""
import sys, math, json, numpy as np, torch
sys.path.insert(0, '/home/user/optimizer-basis')
from src.tms import Cfg, train, fl_stat, fl_null, atilde, haar, sample, effective, forward, loss_per_model, init_params
from src.optimizers import StackedOpt, lr_factor
torch.set_num_threads(1)
mode = sys.argv[1]

def metrics(W, gen):
    """W (K,m,n). variants."""
    out = {}
    FL, nrep = fl_stat(W); FL0 = fl_null(W, gen); out['At'] = atilde(FL, FL0)
    K, m, n = W.shape
    # (a) all features, weighted by ||W_i||^2, no threshold
    def flw(X):
        c = (X**2).sum(1); f = (X**2).max(1).values / c.clamp_min(1e-30)
        return (f*c).sum(1)/c.sum(1)
    a = flw(W); a0 = torch.stack([flw(haar(K, m, gen) @ W) for _ in range(64)]).mean(0)
    out['At_wall'] = atilde(a, a0)
    # (b) rows normalized to unit norm (kills neuron-norm imbalance)
    Wr = W / W.norm(dim=2, keepdim=True).clamp_min(1e-30)
    FLr, _ = fl_stat(Wr); out['At_rownorm'] = atilde(FLr, fl_null(Wr, gen))
    # (c) fixed set: top-m most important features
    Wf = W[:, :, :m]
    FLf = ((Wf**2).max(1).values/(Wf**2).sum(1).clamp_min(1e-30)).mean(1)
    FLf0 = torch.stack([((X**2).max(1).values/(X**2).sum(1)).mean(1) for X in [haar(K,m,gen)@Wf for _ in range(64)]]).mean(0)
    out['At_topm'] = atilde(FLf, FLf0)
    # (d) median feature instead of mean (represented)
    nrm = W.norm(dim=1); rep = nrm > 0.5*nrm.max(1, keepdim=True).values
    F = (W**2).max(1).values/(W**2).sum(1).clamp_min(1e-30)
    out['FL_med'] = torch.tensor([F[k][rep[k]].median() for k in range(K)])
    out['FL0'] = FL0
    # (e) basis-free: kurtosis of entries of rows (unnormalized) vs Haar null
    def kurt(X): return ((X**4).sum((1,2)) / ((X**2).sum((1,2))**2)) * m*n
    out['kurt_ratio'] = kurt(W) / torch.stack([kurt(haar(K,m,gen)@W) for _ in range(64)]).mean(0)
    out['rownorm_cv'] = W.norm(dim=2).std(1)/W.norm(dim=2).mean(1)
    out['nrep'] = nrep
    return {k: v.tolist() for k, v in out.items()}

def run(cfg, lrs, seeds, fixed_batch=None, dtype=torch.float32, arm='adam'):
    torch.set_default_dtype(dtype)
    K = len(seeds)
    P, isM, R = init_params(cfg, seeds, False)
    opt = StackedOpt(arm, P, isM, torch.tensor(lrs, dtype=dtype))
    gen = torch.Generator().manual_seed(77)
    xfix = sample(cfg, K, fixed_batch, torch.Generator().manual_seed(78)) if fixed_batch else None
    for t in range(1, cfg.T+1):
        x = xfix if fixed_batch else sample(cfg, K, cfg.B, gen)
        E = effective(cfg, P, R); _, y = forward(cfg, E, x)
        gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), P)
        opt.step(gs, lr_factor(t, cfg.T))
    xp = sample(cfg, K, 4096, torch.Generator().manual_seed(999))
    torch.set_default_dtype(torch.float32)
    with torch.no_grad():
        E = effective(cfg, P, R); _, yp = forward(cfg, E, xp.to(dtype)); L = loss_per_model(cfg, yp, xp)
        M = metrics(E[0].float() if dtype != torch.float32 else E[0], torch.Generator().manual_seed(4242))
    M['loss'] = L.tolist(); M['lr'] = lrs
    torch.set_default_dtype(torch.float32)
    return M

S = list(range(5000, 5008))
res = {}
if mode == 'metric':
    for lr in [0.002, 0.016, 0.064, 0.128]:
        res[f'm10_lr{lr}'] = run(Cfg(n=40, m=10), [lr]*8, S)
    for lr in [0.004, 0.016, 0.064]:
        res[f'm20_lr{lr}'] = run(Cfg(n=40, m=20), [lr]*8, S)
    res['m10_sgdm_lr3.2'] = run(Cfg(n=40, m=10), [3.2]*8, S, arm='sgdm')
elif mode == 'fullbatch':
    lr = float(sys.argv[2])
    res[f'fixed2048_lr{lr}'] = run(Cfg(n=40, m=10, B=2048), [lr]*6, S[:6], fixed_batch=2048)
    res[f'B2048_lr{lr}'] = run(Cfg(n=40, m=10, B=2048), [lr]*6, S[:6])
    res[f'B64_lr{lr}'] = run(Cfg(n=40, m=10, B=64), [lr]*6, S[:6])
elif mode == 'f64':
    for lr in [0.004, 0.064]:
        res[f'f64_lr{lr}'] = run(Cfg(n=40, m=10), [lr]*8, S, dtype=torch.float64)
        res[f'f32_lr{lr}'] = run(Cfg(n=40, m=10), [lr]*8, S)
elif mode == 'eta2t':
    # eta^2 t collapse test on new seeds: pairs with matched eta^2 T but 4x different eta*T
    for lr, T in [(0.064, 3000), (0.032, 12000), (0.016, 3000), (0.008, 12000), (0.032, 3000), (0.064, 750)]:
        res[f'lr{lr}_T{T}'] = run(Cfg(n=40, m=10, T=T), [lr]*8, S)
json.dump(res, open(f'/tmp/claude-0/s/571210218766/scratchpad/attack_{mode}{sys.argv[2] if len(sys.argv)>2 else ""}.json', 'w'))
for k, v in res.items():
    print(k, ' '.join(f"{m}={np.mean(v[m]):+.3f}" for m in v if m not in ('lr',)), flush=True)
