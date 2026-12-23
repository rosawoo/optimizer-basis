"""Attention-head value-space version of the orbit-tangent intervention (protocol plans/PROTOCOL_v8attn.md).

Model: decoder-only pre-LN transformer, row-vector convention, learned positional embeddings, GELU MLP, untied
unembedding, no dropout. Every head (l, h) has its own W_Q, W_K, W_V (d x dh), b_Q, b_K, b_V (dh) and W_O (dh x d):
    V = X W_V + 1 b_V^T,  Z = P V,  Y = Z W_O,   attention output = sum_h Y_h + b_O.
Exact symmetry per head (Q in O(dh)):  W_V -> W_V Q,  b_V -> b_V Q,  W_O -> Q^T W_O.
Joint block (left action):  B = [W_V^T | b_V | W_O]  in R^{dh x (2d+1)},  B -> Q^T B.
`rotate_heads(p, R)` applies B -> R B for every head (R = Q^T).

Tangent split of Adam's proposed block increment dB at the pre-step B (same Sylvester solve as the toy model,
src/continuation.skew_solve): Omega S + S Omega = dB B^T - B dB^T, S = B B^T, T = Omega B, H = dB - T.
B + T = (I + Omega) B is a first-order left rotation, so (W_V W_O) and the Gram B^T B are unchanged to first order.

Task: key-value retrieval. Tokens 0..NK-1 are keys, NK..NK+NV-1 values, NK+NV a null token. Two layouts:
  'seq'  (interleaved): k1 v1 ... kK vK kq, one token per position (needs an induction-style two-layer circuit; in the
         pilot it sat on a loss plateau for ~10k steps, too slow for the CPU budget);
  'pair' (default, factored input): position i < K carries the pair (k_i, v_i) as emb[k_i] + emb[v_i]; the last
         position carries emb[kq] + emb[null]. tok has shape (n, K+1, 2).
The target is the value paired with kq. Keys distinct and values distinct within a sequence. A fixed set of
(key, value) combinations (HELD-OUT, (7k + v) % 10 == 0) never occurs in training sequences; the test set queries
exactly such pairs.
"""
import math
import torch
import torch.nn.functional as F
from .continuation import skew_solve, eig_S, procrustes_R


class Cfg:
    def __init__(self, **kw):
        self.NK, self.NV, self.K = 32, 32, 6
        self.d, self.H, self.dh, self.L, self.ff = 128, 4, 32, 2, 4
        self.B = 128
        self.lr, self.warm, self.T = 1e-3, 200, 6000
        self.final_frac = 0.1
        self.init_std = 0.02
        self.layout = 'pair'
        for k, v in kw.items():
            setattr(self, k, v)
        self.V = self.NK + self.NV
        self.S = 2 * self.K + 1 if self.layout == 'seq' else self.K + 1


# ---------------------------------------------------------------- data
def heldout_mask(cfg):
    k = torch.arange(cfg.NK).view(-1, 1)
    v = torch.arange(cfg.NV).view(1, -1)
    return (7 * k + v) % 10 == 0


def _distinct(n, N, K, g):
    return torch.rand(n, N, generator=g).argsort(1)[:, :K]


def sample(cfg, n, g, mode='train'):
    """Returns tokens (n, S), queried index qi (n,), keys (n,K), values (n,K) (value ids in 0..NV-1).
    mode 'train': no held-out pair anywhere; 'test': the queried pair is held out (others unrestricted)."""
    HO = heldout_mask(cfg)
    out_k, out_v, out_q = [], [], []
    need = n
    while need > 0:
        m = 2 * need + 16
        ks = _distinct(m, cfg.NK, cfg.K, g)
        vs = _distinct(m, cfg.NV, cfg.K, g)
        qi = torch.randint(cfg.K, (m,), generator=g)
        ho = HO[ks, vs]
        if mode == 'train':
            ok = ~ho.any(1)
        else:
            ok = ho[torch.arange(m), qi]
        ks, vs, qi = ks[ok][:need], vs[ok][:need], qi[ok][:need]
        out_k.append(ks); out_v.append(vs); out_q.append(qi)
        need -= ks.shape[0]
    ks, vs, qi = torch.cat(out_k), torch.cat(out_v), torch.cat(out_q)
    return to_tokens(cfg, ks, vs, qi), qi, ks, vs


def to_tokens(cfg, ks, vs, qi):
    n = ks.shape[0]
    if cfg.layout == 'pair':
        tok = torch.empty(n, cfg.S, 2, dtype=torch.long)
        tok[:, :cfg.K, 0] = ks
        tok[:, :cfg.K, 1] = vs + cfg.NK
        tok[:, -1, 0] = ks[torch.arange(n), qi]
        tok[:, -1, 1] = cfg.NK + cfg.NV
        return tok
    tok = torch.empty(n, cfg.S, dtype=torch.long)
    tok[:, 0:2 * cfg.K:2] = ks
    tok[:, 1:2 * cfg.K:2] = vs + cfg.NK
    tok[:, -1] = ks[torch.arange(n), qi]
    return tok


def target(cfg, vs, qi):
    return vs[torch.arange(vs.shape[0]), qi] + cfg.NK   # token id


def counterfactual_pairs(cfg, n, g):
    """Clean and corrupted sequences differing only in the value paired with the queried key (both in-distribution).
    Returns tok_clean, tok_corr, tgt_clean, tgt_corr (token ids)."""
    HO = heldout_mask(cfg)
    tok, qi, ks, vs = sample(cfg, n, g, 'train')
    vs2 = vs.clone()
    ar = torch.arange(n)
    kq = ks[ar, qi]
    for i in range(n):
        while True:
            v2 = int(torch.randint(cfg.NV, (1,), generator=g))
            if v2 not in vs[i].tolist() and not bool(HO[kq[i], v2]):
                break
        vs2[i, qi[i]] = v2
    return tok, to_tokens(cfg, ks, vs2, qi), target(cfg, vs, qi), target(cfg, vs2, qi)


# ---------------------------------------------------------------- model
HEAD_KEYS = ('WV', 'bV', 'WO')


def init_params(cfg, g, dtype=torch.float32):
    d, H, dh, L, V, S = cfg.d, cfg.H, cfg.dh, cfg.L, cfg.V, cfg.S
    s = cfg.init_std
    r = lambda *sh: (torch.randn(*sh, generator=g, dtype=torch.float64) * s).to(dtype)
    z = lambda *sh: torch.zeros(*sh, dtype=dtype)
    o = lambda *sh: torch.ones(*sh, dtype=dtype)
    p = dict(emb=r(V + 1, d), pos=r(S, d), lnf_g=o(d), lnf_b=z(d), U=r(d, V))
    p.update(ln1_g=o(L, d), ln1_b=z(L, d), ln2_g=o(L, d), ln2_b=z(L, d),
             WQ=r(L, H, d, dh), bQ=z(L, H, dh), WK=r(L, H, d, dh), bK=z(L, H, dh),
             WV=r(L, H, d, dh), bV=z(L, H, dh), WO=r(L, H, dh, d) / math.sqrt(2 * L), bO=z(L, d),
             W1=r(L, d, cfg.ff * d), b1=z(L, cfg.ff * d), W2=r(L, cfg.ff * d, d) / math.sqrt(2 * L), b2=z(L, d))
    return p


def _ln(x, g, b):
    return F.layer_norm(x, (x.shape[-1],), g, b, 1e-5)


def _mlp(p, l, x):
    h = _ln(x, p['ln2_g'][l], p['ln2_b'][l])
    return F.gelu(h @ p['W1'][l] + p['b1'][l]) @ p['W2'][l] + p['b2'][l]


def forward(p, tok, cfg, cache=False, patch=None):
    """Returns last-position logits (n, V); with cache=True also a dict for `tail` and Z at the last position.
    patch = (l, h, z): brute-force override of head (l, h)'s Z at the last position by z (n, dh) (testing only)."""
    n, S = tok.shape[:2]
    x = (p['emb'][tok].sum(2) if tok.dim() == 3 else p['emb'][tok]) + p['pos'][:S]
    mask = torch.ones(S, S, dtype=torch.bool).tril()
    C = dict(x_in=[], K=[], V=[], Zlast=[])
    for l in range(cfg.L):
        h = _ln(x, p['ln1_g'][l], p['ln1_b'][l])
        q = torch.einsum('btd,hdk->bhtk', h, p['WQ'][l]) + p['bQ'][l][None, :, None]
        k = torch.einsum('btd,hdk->bhtk', h, p['WK'][l]) + p['bK'][l][None, :, None]
        v = torch.einsum('btd,hdk->bhtk', h, p['WV'][l]) + p['bV'][l][None, :, None]
        a = (q @ k.transpose(-1, -2)) / math.sqrt(cfg.dh)
        a = a.masked_fill(~mask, float('-inf')).softmax(-1)
        Z = a @ v                                                  # (n, H, S, dh)
        if patch is not None and patch[0] == l:
            Z = Z.clone()
            Z[:, patch[1], -1] = patch[2]
        if cache:
            C['x_in'].append(x); C['K'].append(k); C['V'].append(v); C['Zlast'].append(Z[:, :, -1])
        x = x + torch.einsum('bhtk,hkd->btd', Z, p['WO'][l]) + p['bO'][l]
        x = x + _mlp(p, l, x)
    logits = _ln(x[:, -1], p['lnf_g'], p['lnf_b']) @ p['U']
    return (logits, C) if cache else logits


def tail(p, C, l, Zl, cfg, idx=None):
    """Last-position logits when the layer-l last-position head outputs are replaced by Zl (n, H, dh).
    Exact because with causal attention nothing at earlier positions depends on the last position.
    idx: optional index into the cache batch (to replicate pairs over candidate patches)."""
    g = (lambda t: t) if idx is None else (lambda t: t[idx])
    x = g(C['x_in'][l][:, -1]) + torch.einsum('bhk,hkd->bd', Zl, p['WO'][l]) + p['bO'][l]
    x = x + _mlp(p, l, x)
    for l2 in range(l + 1, cfg.L):
        h = _ln(x, p['ln1_g'][l2], p['ln1_b'][l2])
        q = torch.einsum('bd,hdk->bhk', h, p['WQ'][l2]) + p['bQ'][l2]
        kn = torch.einsum('bd,hdk->bhk', h, p['WK'][l2]) + p['bK'][l2]
        vn = torch.einsum('bd,hdk->bhk', h, p['WV'][l2]) + p['bV'][l2]
        K = torch.cat([g(C['K'][l2][:, :, :-1]), kn[:, :, None]], 2)
        V = torch.cat([g(C['V'][l2][:, :, :-1]), vn[:, :, None]], 2)
        a = (torch.einsum('bhk,bhtk->bht', q, K) / math.sqrt(cfg.dh)).softmax(-1)
        Z = torch.einsum('bht,bhtk->bhk', a, V)
        x = x + torch.einsum('bhk,hkd->bd', Z, p['WO'][l2]) + p['bO'][l2]
        x = x + _mlp(p, l2, x)
    return _ln(x, p['lnf_g'], p['lnf_b']) @ p['U']


def loss_fn(p, tok, tgt, cfg):
    return F.cross_entropy(forward(p, tok, cfg), tgt)


# ---------------------------------------------------------------- head blocks and symmetry
def get_blocks(p, cfg):
    """B (L*H, dh, 2d+1) = [W_V^T | b_V | W_O]."""
    L, H = cfg.L, cfg.H
    WVt = p['WV'].transpose(-1, -2).reshape(L * H, cfg.dh, cfg.d)
    return torch.cat([WVt, p['bV'].reshape(L * H, cfg.dh, 1), p['WO'].reshape(L * H, cfg.dh, cfg.d)], 2)


def split_blocks(Bk, cfg):
    L, H, d, dh = cfg.L, cfg.H, cfg.d, cfg.dh
    WV = Bk[:, :, :d].transpose(-1, -2).reshape(L, H, d, dh)
    bV = Bk[:, :, d].reshape(L, H, dh)
    WO = Bk[:, :, d + 1:].reshape(L, H, dh, d)
    return dict(WV=WV, bV=bV, WO=WO)


def rotate_heads(p, R, cfg):
    """B -> R B per head (R (L*H, dh, dh) orthogonal): W_V -> W_V R^T, b_V -> b_V R^T, W_O -> R W_O."""
    q = dict(p)
    q.update(split_blocks(R.to(p['WV'].dtype) @ get_blocks(p, cfg), cfg))
    return q


def tangent_split(Bk, dB):
    """float64 T = Omega B, H = dB - T, and Omega."""
    Bd, dBd = Bk.double(), dB.double()
    s, U = eig_S(Bd)
    Om = skew_solve(Bd, dBd, s, U)
    T = Om @ Bd
    return T, dBd - T, Om


def haar_orth(n, m, g, dtype=torch.float64):
    A = torch.randn(n, m, m, generator=g, dtype=torch.float64)
    Qm, Rm = torch.linalg.qr(A)
    Qm = Qm * torch.sign(torch.diagonal(Rm, dim1=1, dim2=2)).unsqueeze(1)
    return Qm.to(dtype)


def signed_perm(n, m, g, dtype=torch.float64):
    out = []
    for _ in range(n):
        P = torch.eye(m, dtype=dtype)[torch.randperm(m, generator=g)]
        s = torch.where(torch.rand(m, generator=g) < 0.5, -1.0, 1.0).to(dtype)
        out.append(P * s.view(-1, 1))
    return torch.stack(out)


# ---------------------------------------------------------------- optimizer and arms
ARMS = ['adam', 'adam_ind', 'rm', 'rev', 'proc', 'scalv_n']


def lr_at(cfg, t):
    if t <= cfg.warm:
        return cfg.lr * t / cfg.warm
    u = (t - cfg.warm) / max(1, cfg.T - cfg.warm)
    return cfg.lr * (cfg.final_frac + (1 - cfg.final_frac) * 0.5 * (1 + math.cos(math.pi * min(u, 1.0))))


class State:
    """Parameters, Adam moments (fixed laboratory frame), step counter, per-head scalar second moment."""

    def __init__(self, p, cfg):
        self.p = {k: v.clone() for k, v in p.items()}
        self.m = {k: torch.zeros_like(v) for k, v in p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in p.items()}
        self.vs = torch.zeros(cfg.L * cfg.H, 1, 1, dtype=torch.float64)
        self.t = 0

    def clone(self):
        s = State.__new__(State)
        s.p = {k: v.clone() for k, v in self.p.items()}
        s.m = {k: v.clone() for k, v in self.m.items()}
        s.v = {k: v.clone() for k, v in self.v.items()}
        s.vs = self.vs.clone()
        s.t = self.t
        return s


def step(st, arm, tok, tgt, cfg, b1=0.9, b2=0.999, eps=1e-8, stats=None):
    """One step of `arm`. Moments are updated from this arm's own gradients in the fixed frame. Returns loss and
    (per head) ||T||^2, ||dB||^2 of the proposed block increment."""
    p = {k: v.requires_grad_(True) for k, v in st.p.items()}
    loss = loss_fn(p, tok, tgt, cfg)
    gr = torch.autograd.grad(loss, list(p.values()))
    G = dict(zip(p.keys(), gr))
    st.t += 1
    t = st.t
    lr = lr_at(cfg, t)
    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    D = {}
    with torch.no_grad():
        for k in p:
            st.p[k] = p[k].detach()
            st.m[k].mul_(b1).add_(G[k], alpha=1 - b1)
            st.v[k].mul_(b2).add_(G[k] * G[k], alpha=1 - b2)
            D[k] = -lr * (st.m[k] / bc1) / ((st.v[k] / bc2).sqrt() + eps)
        gB = get_blocks(G, cfg).double()
        st.vs.mul_(b2).add_((gB * gB).mean((1, 2), keepdim=True), alpha=1 - b2)
        Bk = get_blocks(st.p, cfg)
        dB = get_blocks(D, cfg).double()
        T, Hh, _ = tangent_split(Bk, dB)
        nd = dB.flatten(1).norm(dim=1).view(-1, 1, 1)
        rescale = lambda X: X * (nd / X.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-300))
        newB = None
        if arm in ('adam', 'adam_ind'):
            app = dB
        elif arm == 'rm':
            app = rescale(Hh)
        elif arm == 'rev':
            app = rescale(Hh - T)
        elif arm == 'scalv_n':
            mB = get_blocks(st.m, cfg).double() / bc1
            app = rescale(-lr * mB / ((st.vs / bc2).sqrt() + eps))
        elif arm == 'proc':
            Y = Bk.double() + dB
            R = procrustes_R(Bk.double(), Y)
            newB = R @ Y
        else:
            raise ValueError(arm)
        if newB is None:
            newB = Bk.double() + app
        for k in p:
            if k not in HEAD_KEYS:
                st.p[k] = st.p[k] + D[k]
        st.p.update({k: v.to(st.p['WV'].dtype) for k, v in split_blocks(newB, cfg).items()})
        tsq = T.flatten(1).pow(2).sum(1)
        dsq = dB.flatten(1).pow(2).sum(1)
    return float(loss.detach()), tsq, dsq


# ---------------------------------------------------------------- measurements
def haar_maxsq(dh, n=200_000, seed=12345):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(n, dh, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=1, keepdim=True)
    return float((u ** 2).max(1).values.mean())


def zlast(p, tok, cfg, chunk=4096):
    """Z at the last (query) position for every layer: (L, n, H, dh) and logits."""
    Zs, Ls = [], []
    with torch.no_grad():
        for i in range(0, tok.shape[0], chunk):
            lg, C = forward(p, tok[i:i + chunk], cfg, cache=True)
            Zs.append(torch.stack(C['Zlast'])); Ls.append(lg)
    return torch.cat(Zs, 1), torch.cat(Ls)


def class_dirs(Z, y, ncls):
    """Unit directions of class-mean minus grand mean. Z (n, dh), y in 0..ncls-1. Returns (ncls, dh)."""
    mu = Z.mean(0)
    M = torch.stack([Z[y == c].mean(0) - mu for c in range(ncls)])
    return M / M.norm(dim=1, keepdim=True).clamp_min(1e-30)


def localization(U, haar):
    """Normalized localization: (mean_c max_j u_cj^2 - haar) / (1 - haar)."""
    L = (U ** 2).max(1).values.mean()
    return float((L - haar) / (1 - haar))


def ridge_probe(Z, y, ncls, lam_rel=1e-2):
    """Ridge regression to one-hot on all dh coordinates (penalty lam * ||W||_F^2, rotation invariant, lam scaled
    by tr(Zc^T Zc)/(n dh) which is also invariant). First half train, second half test. Returns accuracy."""
    n = Z.shape[0] // 2
    Ztr, Zte = Z[:n].double(), Z[n:].double()
    mu = Ztr.mean(0)
    Ztr, Zte = Ztr - mu, Zte - mu
    Y = F.one_hot(y[:n], ncls).double()
    Y = Y - Y.mean(0)
    lam = lam_rel * float((Ztr ** 2).sum()) / Ztr.shape[1]
    W = torch.linalg.solve(Ztr.T @ Ztr + lam * torch.eye(Ztr.shape[1], dtype=torch.float64), Ztr.T @ Y)
    return float(((Zte @ W).argmax(1) == y[n:]).double().mean())


class PatchSite:
    """Activation patching of head (l, h) at the query position: base = corrupted run, source = clean run.
    rec(M) = mean(LD_patch - LD_corr) / mean(LD_clean - LD_corr), LD = logit[clean target] - logit[corr target]."""

    def __init__(self, p, cfg, tc, tx, yc, yx):
        self.p, self.cfg = p, cfg
        with torch.no_grad():
            lc, Cc = forward(p, tc, cfg, cache=True)
            lx, Cx = forward(p, tx, cfg, cache=True)
        ar = torch.arange(tc.shape[0])
        self.yc, self.yx, self.ar = yc, yx, ar
        self.Cx = Cx
        self.Zc, self.Zx = Cc['Zlast'], Cx['Zlast']
        self.ld_c = (lc[ar, yc] - lc[ar, yx])
        self.ld_x = (lx[ar, yc] - lx[ar, yx])
        self.den = float((self.ld_c - self.ld_x).mean())

    def rec_masks(self, l, h, masks, chunk=8192):
        """masks (c, dh) in [0,1] or projection matrices (c, dh, dh). Returns rec for each candidate (c,)."""
        n = self.Zc[l].shape[0]
        dZ = self.Zc[l][:, h] - self.Zx[l][:, h]                     # (n, dh)
        c = masks.shape[0]
        out = torch.empty(c)
        per = max(1, chunk // n)
        with torch.no_grad():
            for i in range(0, c, per):
                Mk = masks[i:i + per]
                cc = Mk.shape[0]
                if Mk.dim() == 2:
                    pd = (dZ[None] * Mk[:, None]).reshape(cc * n, -1)
                else:
                    pd = torch.einsum('nk,ckj->cnj', dZ, Mk).reshape(cc * n, -1)
                idx = torch.arange(n).repeat(cc)
                Zl = self.Zx[l][idx].clone()
                Zl[:, h] = Zl[:, h] + pd
                lg = tail(self.p, self.Cx, l, Zl, self.cfg, idx=idx)
                ld = (lg[torch.arange(cc * n), self.yc[idx]] - lg[torch.arange(cc * n), self.yx[idx]]).view(cc, n)
                out[i:i + cc] = (ld - self.ld_x[None]).mean(1) / self.den
        return out

    def full(self, l, h):
        return float(self.rec_masks(l, h, torch.ones(1, self.cfg.dh))[0])


def greedy_order(site, l, h, dh):
    chosen, cur = [], torch.zeros(dh)
    for _ in range(dh):
        rest = [j for j in range(dh) if j not in chosen]
        M = cur.repeat(len(rest), 1)
        M[torch.arange(len(rest)), rest] = 1.0
        r = site.rec_masks(l, h, M)
        j = rest[int(r.argmax())]
        chosen.append(j); cur[j] = 1.0
    return chosen


def curve_coords(site, l, h, order):
    dh = len(order)
    M = torch.zeros(dh, dh)
    for k in range(dh):
        M[k, order[:k + 1]] = 1.0
    return site.rec_masks(l, h, M)


def subspace_basis(site, l, h):
    """Top right singular vectors of (Z_clean - Z_corr) on the calibration pairs (basis-free)."""
    dZ = (site.Zc[l][:, h] - site.Zx[l][:, h]).double()
    _, _, Vh = torch.linalg.svd(dZ, full_matrices=False)
    return Vh  # rows = directions


def curve_subspace(site, l, h, Vh):
    dh = Vh.shape[1]
    P = torch.stack([(Vh[:k + 1].T @ Vh[:k + 1]) for k in range(dh)]).to(site.Zc[l].dtype)
    return site.rec_masks(l, h, P)


def kx(curve_norm, frac):
    ok = (curve_norm >= frac).nonzero()
    return int(ok[0]) + 1 if len(ok) else len(curve_norm) + 1
