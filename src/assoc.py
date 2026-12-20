"""Paper B: Zipfian linear associative memory, K-stacked.

Logits z = E_out W e_i, W in R^{d x d}, init 0, cross-entropy, batch B iid from
pi_i ~ i^{-alpha}. Embeddings fixed (seed-specific). ORTH: N=d Haar-orthogonal;
GAUSS: iid N(0,1/d).
"""
import math
import time
import torch
import torch.nn.functional as F
from .optimizers import MatrixOpt, lr_factor


def embeddings(kind, N, d, seed):
    g = torch.Generator().manual_seed(int(seed))
    if kind == 'orth':
        assert N == d
        Qi = torch.linalg.qr(torch.randn(d, d, generator=g))[0]
        Qo = torch.linalg.qr(torch.randn(d, d, generator=g))[0]
        return Qi, Qo
    return (torch.randn(N, d, generator=g) / math.sqrt(d),
            torch.randn(N, d, generator=g) / math.sqrt(d))


def zipf(N, alpha):
    p = torch.arange(1, N + 1, dtype=torch.float32) ** (-alpha)
    return p / p.sum()


@torch.no_grad()
def evaluate(W, Ein, Eout, pi):
    """Returns per-model dict of per-class acc and losses."""
    logits = (Ein @ W.transpose(1, 2)) @ Eout.transpose(1, 2)  # (K,N,N): row i = z(e_i)
    K, N, _ = logits.shape
    lab = torch.arange(N).expand(K, N)
    ell = F.cross_entropy(logits.reshape(K * N, N), lab.reshape(-1), reduction='none').view(K, N)
    acc = (logits.argmax(-1) == lab).float()
    return acc, ell


def summarize(acc, ell, pi):
    N = acc.shape[1]
    return dict(TR=acc[:, N // 2:].mean(1), HR=acc[:, :max(1, N // 10)].mean(1),
                acc_pi=(acc * pi).sum(1), Lpi=(ell * pi).sum(1), Lu=ell.mean(1))


def band_recall(acc, nb=8):
    N = acc.shape[1]
    edges = torch.unique(torch.round(torch.logspace(0, math.log10(N), nb + 1)).long())
    edges[0] = 0
    edges[-1] = N
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            out.append(((int(a) + 1, int(b)), acc[:, a:b].mean(1)))
    return out


def train(arm, lrs, seeds, kind='gauss', d=64, N=256, alpha=1.0, T=4000, B=256,
          data_seed=1, log_every=250, warmup=100, verbose=False):
    K = len(seeds)
    embs = [embeddings(kind, N, d, s) for s in seeds]
    Ein = torch.stack([e[0] for e in embs])
    Eout = torch.stack([e[1] for e in embs])
    pi = zipf(N, alpha)
    W = torch.zeros(K, d, d, requires_grad=True)
    lr = torch.tensor(lrs, dtype=torch.float32)
    gen = torch.Generator().manual_seed(int(data_seed))
    kgen = torch.Generator().manual_seed(int(data_seed) + 31337)
    opt = MatrixOpt(arm, W, lr, gen=kgen)
    logs = [[] for _ in range(K)]
    bsum = torch.zeros(K, N)
    nb = 0
    spec = []
    ar = torch.arange(K).view(K, 1)
    t0 = time.time()
    for t in range(1, T + 1):
        idx = torch.multinomial(pi, K * B, replacement=True, generator=gen).view(K, B)
        X = Ein[ar, idx]  # (K,B,d)
        logits = (X @ W.transpose(1, 2)) @ Eout.transpose(1, 2)
        loss = F.cross_entropy(logits.reshape(K * B, N), idx.reshape(-1), reduction='sum') / B
        G, = torch.autograd.grad(loss, [W])
        bad = ~torch.isfinite(G).flatten(1).all(1)
        if bad.any():  # diverged models: freeze (W stays non-finite -> scored TR=0 / loss=inf)
            G = torch.where(bad.view(-1, 1, 1), torch.zeros_like(G), G)
            opt.M[bad] = 0
        fac = min(1.0, t / warmup)
        D = opt.step(G, fac)
        with torch.no_grad():
            if T // 10 <= t <= T // 2 and t % 10 == 0:
                bsum += ((Eout @ D) * Ein).sum(-1)  # u_i^T D e_i
                nb += 1
            if t in (max(1, T // 10), T // 2, T):
                s = torch.linalg.svdvals(torch.nan_to_num(G)) / G.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None]
                spec.append(dict(t=t, lt1e3=(s < 1e-3).float().mean(1), lt1e2=(s < 1e-2).float().mean(1),
                                 smax=s[:, 0]))
            if t % log_every == 0 or t == T:
                acc, ell = evaluate(W, Ein, Eout, pi)
                sm = summarize(acc, ell, pi)
                for k in range(K):
                    logs[k].append(dict(t=t, **{a: float(v[k]) for a, v in sm.items()}))
    with torch.no_grad():
        acc, ell = evaluate(W, Ein, Eout, pi)
        bands = band_recall(acc)
        bbar = (bsum / max(nb, 1)).abs().clamp_min(1e-30)
        x = torch.log(pi)
        xc = x - x.mean()
        y = torch.log(bbar)
        beta = ((y - y.mean(1, keepdim=True)) * xc).sum(1) / (xc ** 2).sum()
    res = []
    for k in range(K):
        res.append(dict(logs=logs[k], bands=[[list(b), float(v[k])] for b, v in bands],
                        beta_upd=float(beta[k]), final_nan=bool(torch.isnan(W[k]).any()),
                        spec=[{a: (v if a == 't' else float(v[k])) for a, v in s.items()} for s in spec]))
    if verbose:
        print(f'{arm} K={K} {time.time() - t0:.1f}s', flush=True)
    return res
