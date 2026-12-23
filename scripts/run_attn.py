"""Attention value-space tangent intervention (plans/PROTOCOL_v8attn.md).
Usage: python scripts/run_attn.py {pilot|pilot_s2|final_s1|final_s2|symcheck|one SEED TAG SETTING} [workers<=2]
Seeds and settings: see PLAN / SETTINGS below and plans/PROTOCOL_v8attn.md (final seeds only after the protocol).
Each seed writes results/attn_<tag>/seed<S>.json."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch

# setting s1: 32 values, head dim 16 (task solved to near-zero loss); setting s2: 64 values, head dim 8 (capacity
# pressure: more value classes than coordinates in each head, analogous to the toy model's superposition regime)
SETTINGS = {
    's1': dict(cfg=dict(d=64, H=4, dh=16, L=2, NK=32, NV=32, K=6, B=64, lr=1e-3, warm=200, T=4000, final_frac=0.1,
                        layout='pair'), T_LATE=1000, ACC_LATE=0.97),
    's2': dict(cfg=dict(d=64, H=4, dh=8, L=2, NK=32, NV=64, K=6, B=64, lr=1e-3, warm=200, T=4000, final_frac=0.1,
                        layout='pair'), T_LATE=1000, ACC_LATE=0.0),
}
PLAN = {'pilot': ([8800, 8801], 's1'), 'pilot_s2': ([8802, 8803], 's2'),
        'final_s1': (list(range(8810, 8818)), 's1'), 'final_s2': (list(range(8820, 8828)), 's2')}
CFG = SETTINGS['s1']['cfg']
EVAL_EARLY = 25          # base-run evaluation interval until the early fork is found
ACC_EARLY = 0.5           # early fork: first evaluation with validation accuracy >= 0.5 (during learning)
T_LATE, ACC_LATE = 1000, 0.97   # late fork: step T_LATE, required validation accuracy >= ACC_LATE (else 'not learned')
SNAP_EVERY = 250          # arm snapshots (cheap readouts)
SEL_MIN = 0.2             # head selection: full-head recovery on calibration pairs at the fork (Adam model)
FULL_MIN = 0.1            # K-statistics only where the evaluated model's full-head recovery on eval pairs >= this
N_LOC, N_CAL, N_EVAL, N_VAL = 4096, 256, 512, 2048


def batch(cfg, stream, t):
    from src.attn import sample, target
    g = torch.Generator().manual_seed(stream * 100_003 + t)
    tok, qi, ks, vs = sample(cfg, cfg.B, g)
    return tok, target(cfg, vs, qi)


def eval_sets(cfg, seed):
    from src.attn import sample, target, counterfactual_pairs
    g = torch.Generator().manual_seed(seed + 2_000_003)
    tv, qv, kv, vv = sample(cfg, N_VAL, g); yv = target(cfg, vv, qv)
    tt, qt, kt, vt = sample(cfg, N_VAL, g, 'test'); yt = target(cfg, vt, qt)
    tl, ql, kl, vl = sample(cfg, N_LOC, g); yl = vl[torch.arange(N_LOC), ql]
    cal = counterfactual_pairs(cfg, N_CAL, g)
    ev = counterfactual_pairs(cfg, N_EVAL, g)
    return dict(val=(tv, yv), test=(tt, yt), loc=(tl, yl), cal=cal, ev=ev)


def cheap(p, cfg, E, haar, ref_logits=None):
    """Loss/accuracy, localization of class-mean directions per head, logit disagreement with a reference."""
    from src.attn import forward, zlast, class_dirs, localization
    import torch.nn.functional as F
    with torch.no_grad():
        lv = forward(p, E['val'][0], cfg)
        lt = forward(p, E['test'][0], cfg)
        Z, _ = zlast(p, E['loc'][0], cfg)
    out = dict(val_loss=float(F.cross_entropy(lv, E['val'][1])), val_acc=float((lv.argmax(1) == E['val'][1]).float().mean()),
               test_acc=float((lt.argmax(1) == E['test'][1]).float().mean()))
    loc = [[localization(class_dirs(Z[l, :, h].double(), E['loc'][1], cfg.NV), haar) for h in range(cfg.H)]
           for l in range(cfg.L)]
    out['loc'] = loc
    if ref_logits is not None:
        lr = ref_logits
        out['dis_abs'] = float((lv - lr).abs().mean())
        out['dis_rel'] = float((lv - lr).norm() / lr.norm())
        out['dis_argmax'] = float((lv.argmax(1) != lr.argmax(1)).float().mean())
        out['dis_kl'] = float(F.kl_div(lv.log_softmax(1), lr.log_softmax(1), log_target=True, reduction='batchmean'))
    return out, lv


def full_readout(p, cfg, E, haar, heads=None):
    """Per head: localization, ridge probe, full-head effects, coordinate curves (greedy on cal, evaluated on eval),
    transported-subspace curves (subspace from cal, evaluated on eval)."""
    from src.attn import zlast, class_dirs, localization, ridge_probe, PatchSite, greedy_order, curve_coords, \
        subspace_basis, curve_subspace, kx
    Z, _ = zlast(p, E['loc'][0], cfg)
    sc, se = PatchSite(p, cfg, *E['cal']), PatchSite(p, cfg, *E['ev'])
    res = dict(den_cal=sc.den, den_ev=se.den)
    for l in range(cfg.L):
        for h in range(cfg.H):
            Zh = Z[l, :, h].double()
            r = dict(loc=localization(class_dirs(Zh, E['loc'][1], cfg.NV), haar),
                     probe=ridge_probe(Zh, E['loc'][1], cfg.NV),
                     full_cal=sc.full(l, h), full_ev=se.full(l, h))
            if heads is None or (l, h) in heads:
                if r['full_ev'] >= FULL_MIN:
                    order = greedy_order(sc, l, h, cfg.dh)
                    cc = curve_coords(se, l, h, order) / r['full_ev']
                    cs = curve_subspace(se, l, h, subspace_basis(sc, l, h)) / r['full_ev']
                    r.update(order=order, curve=[float(x) for x in cc], curve_sub=[float(x) for x in cs],
                             K50=kx(cc, 0.5), K90=kx(cc, 0.9), R1=float(cc[0]),
                             K50_sub=kx(cs, 0.5), K90_sub=kx(cs, 0.9), R1_sub=float(cs[0]))
                else:
                    r['K_undefined'] = True
            res[f'{l}.{h}'] = r
    return res


def run_seed(seed, tag, setting='s1'):
    global CFG, T_LATE, ACC_LATE
    if setting is not None:
        CFG, T_LATE, ACC_LATE = SETTINGS[setting]['cfg'], SETTINGS[setting]['T_LATE'], SETTINGS[setting]['ACC_LATE']
    from src.attn import Cfg, init_params, State, step, ARMS, get_blocks, rotate_heads, haar_maxsq, forward
    from src.continuation import procrustes_R
    torch.set_num_threads(1)
    out = f'results/attn_{tag}/seed{seed}.json'
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time(); c0 = time.process_time()
    cfg = Cfg(**CFG)
    haar = haar_maxsq(cfg.dh)
    E = eval_sets(cfg, seed)
    nh = cfg.L * cfg.H
    I = torch.eye(cfg.dh, dtype=torch.float64).repeat(nh, 1, 1)
    st = State(init_params(cfg, torch.Generator().manual_seed(seed)), cfg)
    R = dict(seed=seed, cfg=CFG, setting=setting, T_LATE=T_LATE, ACC_LATE=ACC_LATE, haar=haar, base=[], forks={}, timing={})
    # ---- base run (stream 1) with aligned-replay orientation tracked from step 0
    Q0 = I.clone(); Bprev = get_blocks(st.p, cfg).double()
    ckpt = {}
    fe = fl = None
    tb = time.time()
    t = 0
    while t < cfg.T:
        t += 1
        tok, y = batch(cfg, seed * 10 + 1, t)
        step(st, 'adam', tok, y, cfg)
        Y = Q0 @ get_blocks(st.p, cfg).double()
        Q0 = procrustes_R(Bprev, Y) @ Q0
        Bprev = Q0 @ get_blocks(st.p, cfg).double()
        if (fe is None and t % EVAL_EARLY == 0) or t % SNAP_EVERY == 0:
            c, _ = cheap(st.p, cfg, E, haar)
            c['t'] = t
            R['base'].append(c)
            print(f'seed {seed} base t={t} loss={c["val_loss"]:.3f} acc={c["val_acc"]:.3f} test={c["test_acc"]:.3f}', flush=True)
            if fe is None and c['val_acc'] >= ACC_EARLY:
                fe = t; ckpt['early'] = (st.clone(), Q0.clone(), Bprev.clone())
            if t == T_LATE:
                if c['val_acc'] >= ACC_LATE:
                    fl = t; ckpt['late'] = (st.clone(), Q0.clone(), Bprev.clone())
                break
    R['timing']['base_s'] = time.time() - tb
    R['timing']['base_cpu_s'] = time.process_time() - c0
    R['timing']['base_steps'] = t
    R['fork_early'], R['fork_late'] = fe, fl
    if fl is None or fe is None:
        R['status'] = 'not_learned'
        json.dump(R, open(out, 'w'))
        print(f'seed {seed}: not learned (early {fe}, late {fl})', flush=True)
        return
    R['status'] = 'ok'
    for fname in ['late', 'early']:
        st0, Qz, Bz = ckpt[fname]
        tf = st0.t
        tfk = time.time()
        # head selection at the fork (Adam model = fork model)
        F0 = full_readout(st0.p, cfg, E, haar)
        sel = [(l, h) for l in range(cfg.L) for h in range(cfg.H) if F0[f'{l}.{h}']['full_cal'] >= SEL_MIN]
        arms = {a: st0.clone() for a in ARMS}
        acc = {a: dict(tsq=torch.zeros(nh, dtype=torch.float64), dsq=torch.zeros(nh, dtype=torch.float64),
                       plen=torch.zeros(nh, dtype=torch.float64)) for a in ARMS}
        Bfork = get_blocks(st0.p, cfg).double()
        Qf, Bpf = I.clone(), get_blocks(st0.p, cfg).double()       # replay from the fork
        Qz, Bz = Qz.clone(), Bz.clone()                              # replay from step 0
        snaps = []
        armtime = {a: 0.0 for a in ARMS}

        def snapshot(tt):
            s = dict(t=tt)
            ca, la = cheap(arms['adam'].p, cfg, E, haar)
            s['adam'] = ca
            for a in ARMS[1:]:
                s[a], _ = cheap(arms[a].p, cfg, E, haar, la)
            for nm, Qr in [('replayF', Qf), ('replay0', Qz)]:
                pr = rotate_heads(arms['adam'].p, Qr, cfg)
                s[nm], lr_ = cheap(pr, cfg, E, haar, la)
            s['rot_share'] = {a: [float(x) for x in (acc[a]['tsq'] / acc[a]['dsq'].clamp_min(1e-300))] for a in ARMS}
            s['path_len'] = {a: [float(x) for x in acc[a]['plen']] for a in ARMS}
            s['disp_rel'] = {a: [float(x) for x in ((get_blocks(arms[a].p, cfg).double() - Bfork).flatten(1).norm(dim=1)
                                                     / Bfork.flatten(1).norm(dim=1))] for a in ARMS}
            snaps.append(s)

        snapshot(tf)
        for tt in range(tf + 1, cfg.T + 1):
            tok, y = batch(cfg, seed * 10 + 1, tt)            # Adam's own continuing stream (= base stream)
            toki, yi = batch(cfg, seed * 10 + 2, tt)          # independent stream
            for a in ARMS:
                ta = time.time()
                if a == 'adam_ind':
                    _, ts_, ds_ = step(arms[a], a, toki, yi, cfg)
                else:
                    _, ts_, ds_ = step(arms[a], a, tok, y, cfg)
                acc[a]['tsq'] += ts_; acc[a]['dsq'] += ds_; acc[a]['plen'] += ds_.sqrt()
                armtime[a] += time.time() - ta
            Ba = get_blocks(arms['adam'].p, cfg).double()
            Qf = procrustes_R(Bpf, Qf @ Ba) @ Qf; Bpf = Qf @ Ba
            Qz = procrustes_R(Bz, Qz @ Ba) @ Qz; Bz = Qz @ Ba
            if tt % SNAP_EVERY == 0 or tt == cfg.T:
                snapshot(tt)
                s = snaps[-1]
                print(f'seed {seed} {fname} t={tt} ' + ' '.join(
                    f'{a}:{s[a]["val_acc"]:.3f}/' + '/'.join(f'{s[a]["loc"][l][h]:.2f}' for (l, h) in sel)
                    for a in ARMS + ['replay0']), flush=True)
        # function identity of the replays at the end
        with torch.no_grad():
            la = forward(arms['adam'].p, E['val'][0], cfg)
            fid = {nm: float((forward(rotate_heads(arms['adam'].p, Qr, cfg), E['val'][0], cfg) - la).abs().max() / la.abs().max())
                   for nm, Qr in [('replayF', Qf), ('replay0', Qz)]}
        endr = {a: full_readout(arms[a].p, cfg, E, haar, sel) for a in ARMS}
        endr['replayF'] = full_readout(rotate_heads(arms['adam'].p, Qf, cfg), cfg, E, haar, sel)
        endr['replay0'] = full_readout(rotate_heads(arms['adam'].p, Qz, cfg), cfg, E, haar, sel)
        startr = dict(adam=F0, replay0=full_readout(rotate_heads(st0.p, ckpt[fname][1], cfg), cfg, E, haar, sel))
        torch.save({k: v.detach().clone() for k, v in arms['adam'].p.items()}, out.replace('.json', f'_{fname}_adam_end.pt'))
        R['forks'][fname] = dict(t=tf, selected=sel, snaps=snaps, start=startr, end=endr, replay_fid=fid,
                                 arm_seconds=armtime, seconds=time.time() - tfk)
        print(f'seed {seed} fork {fname} done {time.time() - tfk:.0f}s sel={sel} fid={fid}', flush=True)
    R['timing']['total_s'] = time.time() - t0
    R['timing']['total_cpu_s'] = time.process_time() - c0
    json.dump(R, open(out + '.tmp', 'w'))
    os.replace(out + '.tmp', out)
    print(f'done {out} {time.time() - t0:.0f}s', flush=True)


def symcheck():
    """Exact-symmetry checks (forward logits, loss, transformed gradients) for signed permutations and Haar Q in
    float64 and float32, against a precision baseline (float32 vs float64 evaluation of the same parameters)."""
    from src.attn import Cfg, init_params, sample, target, forward, loss_fn, get_blocks, rotate_heads, haar_orth, \
        signed_perm, State, step
    torch.set_num_threads(1)
    cfg = Cfg(**CFG)
    out = []
    g = torch.Generator().manual_seed(4242)
    models = {}
    st = State(init_params(cfg, torch.Generator().manual_seed(4243)), cfg)
    models['init'] = {k: v.clone() for k, v in st.p.items()}
    for t in range(1, 501):
        tok, y = batch(cfg, 99, t)
        step(st, 'adam', tok, y, cfg)
    models['adam500'] = {k: v.detach().clone() for k, v in st.p.items()}
    for pt in sorted(__import__('glob').glob('results/attn_final_s1/seed*_late_adam_end.pt'))[:2]:
        models[os.path.basename(pt)] = torch.load(pt)
    tok, qi, ks, vs = sample(cfg, 512, g); y = target(cfg, vs, qi)

    def grads(p):
        q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
        l = loss_fn(q, tok, y, cfg)
        return float(l), dict(zip(q.keys(), torch.autograd.grad(l, list(q.values()))))
    for mname, p32 in models.items():
        p64 = {k: v.double() for k, v in p32.items()}
        l32, l64 = forward(p32, tok, cfg), forward(p64, tok, cfg)
        base = float((l32.double() - l64).abs().max() / l64.abs().max())
        _, G32 = grads(p32); _, G64 = grads(p64)
        gb = float((get_blocks(G32, cfg).double() - get_blocks(G64, cfg)).abs().max() / get_blocks(G64, cfg).abs().max())
        for kind in ['signed_perm', 'haar']:
            for rep in range(3):
                Rm = (signed_perm if kind == 'signed_perm' else haar_orth)(cfg.L * cfg.H, cfg.dh, g)
                for dt, p in [('float64', p64), ('float32', p32)]:
                    q = rotate_heads(p, Rm, cfg)
                    la, lb = forward(p, tok, cfg), forward(q, tok, cfg)
                    La, Ga = grads(p); Lb, Gb = grads(q)
                    gBa = Rm.to(p['WV'].dtype) @ get_blocks(Ga, cfg)
                    gs = max(float(v.abs().max()) for v in Ga.values())
                    other = max(float((Ga[k] - Gb[k]).abs().max()) for k in Ga if k not in ('WV', 'bV', 'WO')) / gs
                    out.append(dict(model=mname, kind=kind, rep=rep, dtype=dt,
                                    logit_rel=float((la - lb).abs().max() / la.abs().max()),
                                    loss_abs=abs(La - Lb),
                                    grad_block_rel=float((gBa - get_blocks(Gb, cfg)).abs().max() / gBa.abs().max()),
                                    grad_other_rel=other, baseline_f32_vs_f64_logit=base, baseline_f32_vs_f64_gradblock=gb))
                    print(out[-1], flush=True)
    os.makedirs('results/attn_symcheck', exist_ok=True)
    json.dump(out, open('results/attn_symcheck/symcheck.json', 'w'), indent=1)


if __name__ == '__main__':
    import multiprocessing as mp
    if sys.argv[1] == 'symcheck':
        symcheck()
    elif sys.argv[1] == 'one':
        run_seed(int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 's1')
    else:
        seeds, setting = PLAN[sys.argv[1]]
        w = min(2, int(sys.argv[2]) if len(sys.argv) > 2 else 2)
        with mp.get_context('spawn').Pool(w, maxtasksperchild=1) as pool:
            pool.starmap(run_seed, [(s, sys.argv[1], setting) for s in seeds], chunksize=1)
