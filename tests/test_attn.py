"""Tests for the attention value-space tangent intervention (src/attn.py)."""
import torch
from src.attn import (Cfg, init_params, sample, target, forward, loss_fn, tail, get_blocks, split_blocks,
                      rotate_heads, tangent_split, haar_orth, signed_perm, State, step, ARMS, counterfactual_pairs,
                      PatchSite, curve_subspace, subspace_basis, curve_coords, class_dirs, localization, haar_maxsq,
                      ridge_probe, zlast, heldout_mask)
from src.continuation import procrustes_R

torch.set_num_threads(1)
CFG = Cfg(d=32, H=2, dh=8, L=2, NK=12, NV=12, K=3, B=32, T=50, warm=5)


def _model(dtype, seed=0, std=0.3):
    cfg = Cfg(**{**CFG.__dict__, 'init_std': std})
    g = torch.Generator().manual_seed(seed)
    p = init_params(cfg, g, dtype)
    # non-trivial LN gains / biases so the symmetry test is not vacuous
    for k in ['bV', 'bQ', 'bK', 'bO', 'b1', 'b2', 'ln1_b', 'ln2_b', 'lnf_b']:
        p[k] = (torch.randn(p[k].shape, generator=g, dtype=torch.float64) * 0.3).to(dtype)
    tok, qi, ks, vs = sample(cfg, 64, g)
    return cfg, p, tok, target(cfg, vs, qi)


def _grads(p, tok, y, cfg):
    q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    gr = torch.autograd.grad(loss_fn(q, tok, y, cfg), list(q.values()))
    return dict(zip(q.keys(), gr))


def test_blocks_roundtrip():
    cfg, p, _, _ = _model(torch.float64)
    B = get_blocks(p, cfg)
    assert B.shape == (cfg.L * cfg.H, cfg.dh, 2 * cfg.d + 1)
    q = split_blocks(B, cfg)
    for k in q:
        assert torch.equal(q[k], p[k])
    # explicit slice convention for one head
    l, h = 1, 0
    i = l * cfg.H + h
    assert torch.equal(B[i, :, :cfg.d], p['WV'][l, h].T)
    assert torch.equal(B[i, :, cfg.d], p['bV'][l, h])
    assert torch.equal(B[i, :, cfg.d + 1:], p['WO'][l, h])


def _sym_check(dtype, kind, tol_fwd, tol_grad):
    cfg, p, tok, y = _model(dtype)
    g = torch.Generator().manual_seed(5)
    n = cfg.L * cfg.H
    R = haar_orth(n, cfg.dh, g) if kind == 'haar' else signed_perm(n, cfg.dh, g)
    q = rotate_heads(p, R, cfg)
    la, lb = forward(p, tok, cfg), forward(q, tok, cfg)
    scale = la.abs().max()
    assert (la - lb).abs().max() / scale < tol_fwd
    Ga, Gb = _grads(p, tok, y, cfg), _grads(q, tok, y, cfg)
    # gradients transform like the blocks: grad B -> R grad B; all other gradients unchanged
    gB = R.to(dtype) @ get_blocks(Ga, cfg)
    assert (gB - get_blocks(Gb, cfg)).abs().max() / gB.abs().max() < tol_grad
    gscale = max(float(v.abs().max()) for v in Ga.values())
    for k in Ga:
        if k not in ('WV', 'bV', 'WO'):   # (grad b_K is zero up to rounding: softmax shift invariance)
            assert (Ga[k] - Gb[k]).abs().max() / max(float(Ga[k].abs().max()), 1e-3 * gscale) < tol_grad
    return float((la - lb).abs().max() / scale)


def test_symmetry_float64_haar():
    _sym_check(torch.float64, 'haar', 1e-12, 1e-10)


def test_symmetry_float64_signed_perm():
    _sym_check(torch.float64, 'perm', 1e-13, 1e-11)


def test_symmetry_float32():
    for kind in ['haar', 'perm']:
        _sym_check(torch.float32, kind, 1e-5, 1e-4)


def test_rotation_is_not_a_symmetry_of_other_params():
    """Sanity: rotating only W_V (not W_O) changes the function, so the forward test has power."""
    cfg, p, tok, y = _model(torch.float64)
    R = haar_orth(cfg.L * cfg.H, cfg.dh, torch.Generator().manual_seed(1))
    q = dict(p)
    q['WV'] = p['WV'] @ R.view(cfg.L, cfg.H, cfg.dh, cfg.dh).transpose(-1, -2)
    assert (forward(p, tok, cfg) - forward(q, tok, cfg)).abs().max() > 1e-3


def test_tangent_planted_rotation_and_horizontal():
    g = torch.Generator().manual_seed(2)
    B = torch.randn(4, 8, 65, generator=g, dtype=torch.float64)
    A = torch.randn(4, 8, 8, generator=g, dtype=torch.float64)
    Om = A - A.transpose(1, 2)
    T, H, Oh = tangent_split(B, Om @ B)
    assert H.norm() < 1e-10 * T.norm()
    assert torch.allclose(Oh, Om, atol=1e-9)
    # horizontal: dB with B dB^T symmetric  <=>  orthogonal to every Omega B
    N = torch.randn(4, 8, 8, generator=g, dtype=torch.float64)
    Ssym = N + N.transpose(1, 2)
    dBh = Ssym @ torch.linalg.inv(B @ B.transpose(1, 2)) @ B   # B dBh^T = S S^-1 Ssym = Ssym, symmetric
    assert torch.allclose(B @ dBh.transpose(1, 2), (B @ dBh.transpose(1, 2)).transpose(1, 2), atol=1e-9)
    T2, H2, _ = tangent_split(B, dBh)
    assert T2.norm() < 1e-9 * dBh.norm()
    # general step: H orthogonal to the tangent space
    dB = torch.randn(4, 8, 65, generator=g, dtype=torch.float64)
    T3, H3, _ = tangent_split(B, dB)
    X = B @ H3.transpose(1, 2)
    assert (X - X.transpose(1, 2)).abs().max() < 1e-9
    assert abs(float((T3 * H3).sum())) < 1e-9 * float(dB.norm() ** 2)


def test_tangent_near_rank_deficient():
    g = torch.Generator().manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 8, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(65, 8, generator=g, dtype=torch.float64))
    s = torch.tensor([5, 3, 2, 1, 1, .5, 1e-7, 1e-9], dtype=torch.float64)
    B = (U @ torch.diag(s) @ V.T)[None]
    dB = torch.randn(1, 8, 65, generator=g, dtype=torch.float64)
    T, H, Om = tangent_split(B, dB)
    assert torch.isfinite(T).all() and torch.isfinite(Om).all()
    assert H.norm() <= dB.norm() * (1 + 1e-9)
    # T lies in the tangent space and the residual is (numerically) orthogonal to it in the well-conditioned part
    A = torch.randn(1, 8, 8, generator=g, dtype=torch.float64)
    Ot = A - A.transpose(1, 2)
    assert abs(float((H * (Ot @ B)).sum())) < 1e-5 * float(dB.norm() * (Ot @ B).norm())


def test_tangent_preserves_product_to_first_order():
    """B -> (I + eps Omega) B changes W_V W_O and the Gram B^T B only at O(eps^2); exp(eps Omega) B exactly not.
    Sign convention: B + T = (I + Omega) B ~= exp(Omega) B, i.e. Q^T = exp(Omega) in W_V -> W_V Q."""
    cfg, p, tok, _ = _model(torch.float64)
    B = get_blocks(p, cfg)
    g = torch.Generator().manual_seed(4)
    dB = torch.randn(B.shape, generator=g, dtype=torch.float64)
    _, _, Om = tangent_split(B, dB)
    d = cfg.d
    prod = lambda X: X[:, :, :d].transpose(1, 2) @ X[:, :, d + 1:]
    errs = []
    for eps in [1e-2, 1e-3]:
        X = B + eps * Om @ B
        errs.append(float((prod(X) - prod(B)).norm()))
        G = (X.transpose(1, 2) @ X - B.transpose(1, 2) @ B).norm()
        assert G < 50 * eps ** 2 * float((Om @ B).norm() ** 2) + 1e-12
    assert errs[1] < errs[0] / 50          # quadratic, not linear
    q = split_blocks(torch.matrix_exp(Om) @ B, cfg)
    pe = dict(p); pe.update(q)
    assert (forward(pe, tok, cfg) - forward(p, tok, cfg)).abs().max() < 1e-10


def test_tail_matches_forward_and_patch_full():
    cfg, p, tok, _ = _model(torch.float64)
    lg, C = forward(p, tok, cfg, cache=True)
    for l in range(cfg.L):
        assert (tail(p, C, l, C['Zlast'][l], cfg) - lg).abs().max() < 1e-10
    g = torch.Generator().manual_seed(6)
    tc, tx, yc, yx = counterfactual_pairs(cfg, 40, g)
    assert ((tc != tx).flatten(1).sum(1) == 1).all()
    site = PatchSite(p, cfg, tc, tx, yc, yx)
    # tail with a patched head equals a brute-force full forward with the same override
    for l in range(cfg.L):
        for h in range(cfg.H):
            Zl = site.Zx[l].clone()
            Zl[:, h] = site.Zc[l][:, h]
            ref = forward(p, tx, cfg, patch=(l, h, site.Zc[l][:, h]))
            assert (tail(p, site.Cx, l, Zl, cfg, idx=torch.arange(40)) - ref).abs().max() < 1e-10
            assert (ref - forward(p, tx, cfg)).abs().max() > 1e-6
    # subspace curve at full dimension = full-head patch
    Vh = subspace_basis(site, 1, 0)
    cs = curve_subspace(site, 1, 0, Vh)
    assert abs(float(cs[-1]) - site.full(1, 0)) < 1e-9
    cc = curve_coords(site, 1, 0, list(range(cfg.dh)))
    assert abs(float(cc[-1]) - site.full(1, 0)) < 1e-9


def test_readouts_rotation_behaviour():
    """Subspace patching, ridge probe and full-head effects are invariant under an exact rotation; coordinate
    localization is not (in general)."""
    cfg, p, tok, _ = _model(torch.float64)
    R = haar_orth(cfg.L * cfg.H, cfg.dh, torch.Generator().manual_seed(7))
    q = rotate_heads(p, R, cfg)
    g = torch.Generator().manual_seed(8)
    tc, tx, yc, yx = counterfactual_pairs(cfg, 30, g)
    sa, sb = PatchSite(p, cfg, tc, tx, yc, yx), PatchSite(q, cfg, tc, tx, yc, yx)
    for l in range(cfg.L):
        for h in range(cfg.H):
            assert abs(sa.full(l, h) - sb.full(l, h)) < 1e-9
            ca = curve_subspace(sa, l, h, subspace_basis(sa, l, h))
            cb = curve_subspace(sb, l, h, subspace_basis(sb, l, h))
            assert (ca - cb).abs().max() < 1e-7
    tk, qi, ks, vs = sample(cfg, 400, g)
    y = vs[torch.arange(400), qi]
    Za, _ = zlast(p, tk, cfg)
    Zb, _ = zlast(q, tk, cfg)
    assert abs(ridge_probe(Za[1, :, 0], y, cfg.NV) - ridge_probe(Zb[1, :, 0], y, cfg.NV)) < 1e-12
    hz = haar_maxsq(cfg.dh, 20000)
    la = localization(class_dirs(Za[1, :, 0], y, cfg.NV), hz)
    lb = localization(class_dirs(Zb[1, :, 0], y, cfg.NV), hz)
    assert abs(la - lb) > 1e-4


def test_haar_baseline():
    # E max_j u_j^2 for d = 1 is 1, for d = 2 it is 1/2 + 1/pi
    import math
    assert abs(haar_maxsq(1, 1000) - 1) < 1e-12
    assert abs(haar_maxsq(2, 200000) - (0.5 + 1 / math.pi)) < 3e-3


def test_arms_run_and_proc_function_identical():
    cfg, p, tok, y = _model(torch.float64, std=0.1)
    st = State(p, cfg)
    for _ in range(3):
        step(st, 'adam', tok, y, cfg)
    for arm in ARMS:
        s2 = st.clone()
        loss, tsq, dsq = step(s2, arm, tok, y, cfg)
        assert all(torch.isfinite(v).all() for v in s2.p.values())
        assert (tsq <= dsq * (1 + 1e-9)).all()
    # proc: function equals the plain Adam proposal from the same state
    sa, sp = st.clone(), st.clone()
    step(sa, 'adam', tok, y, cfg)
    step(sp, 'proc', tok, y, cfg)
    assert (forward(sa.p, tok, cfg) - forward(sp.p, tok, cfg)).abs().max() < 1e-10
    # rm / rev keep the proposed block norm per head
    for arm in ['rm', 'rev', 'scalv_n']:
        s0, s1 = st.clone(), st.clone()
        B0 = get_blocks(s0.p, cfg)
        step(s0, 'adam', tok, y, cfg)
        step(s1, arm, tok, y, cfg)
        na = (get_blocks(s0.p, cfg) - B0).flatten(1).norm(dim=1)
        nb = (get_blocks(s1.p, cfg) - B0).flatten(1).norm(dim=1)
        assert torch.allclose(na, nb, rtol=1e-8)
        for k in s0.p:
            if k not in ('WV', 'bV', 'WO'):
                assert torch.equal(s0.p[k], s1.p[k])


def test_offline_replay_identical_function():
    cfg, p, tok, y = _model(torch.float64, std=0.1)
    st = State(p, cfg)
    n = cfg.L * cfg.H
    Q = torch.eye(cfg.dh, dtype=torch.float64).repeat(n, 1, 1)
    Bt_prev = get_blocks(st.p, cfg)
    g = torch.Generator().manual_seed(9)
    for _ in range(5):
        tk, qi, ks, vs = sample(cfg, 32, g)
        step(st, 'adam', tk, target(cfg, vs, qi), cfg)
        Y = Q @ get_blocks(st.p, cfg)
        R = procrustes_R(Bt_prev, Y)
        Q = R @ Q
        Bt_prev = Q @ get_blocks(st.p, cfg)
    q = rotate_heads(st.p, Q, cfg)
    assert (forward(q, tok, cfg) - forward(st.p, tok, cfg)).abs().max() < 1e-10
    assert (Q @ Q.transpose(1, 2) - torch.eye(cfg.dh, dtype=torch.float64)).abs().max() < 1e-12


def test_data_holdout():
    cfg = CFG
    g = torch.Generator().manual_seed(10)
    HO = heldout_mask(cfg)
    tok, qi, ks, vs = sample(cfg, 500, g, 'train')
    assert not HO[ks, vs].any()
    tok, qi, ks, vs = sample(cfg, 500, g, 'test')
    assert HO[ks[torch.arange(500), qi], vs[torch.arange(500), qi]].all()
    assert (tok[:, -1, 0] == ks[torch.arange(500), qi]).all() and (tok[:, -1, 1] == cfg.NK + cfg.NV).all()
    assert (tok[:, :cfg.K, 1] >= cfg.NK).all() and (tok[:, :cfg.K, 0] < cfg.NK).all()
    cs = Cfg(**{**cfg.__dict__, 'layout': 'seq'})
    cs.S = 2 * cs.K + 1
    tok, qi, ks, vs = sample(cs, 50, g, 'train')
    assert tok.shape == (50, 2 * cs.K + 1)
    assert (tok[:, -1] == ks[torch.arange(50), qi]).all()
    assert ((tok[:, 1:2 * cs.K:2] >= cs.NK)).all() and (tok[:, 0:2 * cs.K:2] < cs.NK).all()
