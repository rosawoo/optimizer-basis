"""Pre-registered analysis for Paper A (A1, A2). Writes results/A/prereg_A.json and figures."""
import json, os, sys, math
import numpy as np
from scipy import stats as sst
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import summary, paired, tost, holm, fmt, NB
from src.runner import load

R = 'results/A'
F = 'results/figs'
os.makedirs(F, exist_ok=True)
tuned = json.load(open(f'{R}/tuned.json'))
OUT = {}


def recs(phase, cfg, arm, suffix=''):
    p = f'{R}/{phase}/{cfg}__{arm}{suffix}.jsonl'
    return load(p) if os.path.exists(p) else []


def final(r, key):
    return r['logs'][-1][key]


def matched(r, Lstar, keys):
    for l in r['logs']:
        if np.isfinite(l['loss']) and l['loss'] <= Lstar:
            return {k: l[k] for k in keys + ['loss', 't']}
    return None


def close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def at_lr(rs, lr):
    return [r for r in rs if close(r['lr'], lr)]


def verdict(ok, refuted=None):
    if ok:
        return 'CONFIRMED'
    if refuted is None or refuted:
        return 'REFUTED'
    return 'INCONCLUSIVE'


def strip(sm):
    return {k: v for k, v in sm.items() if k != 'boot'}


# ============================ A1 ============================
def a1():
    out = {}
    arms = ['sgdm', 'adam', 'adam_rotH', 'muon_polar', 'signum']
    T = tuned['ltms']
    E = {a: recs('eval', 'ltms', a) for a in arms}
    Lstar = T['Lstar']
    seedv = {}
    for a in arms:
        rs = at_lr(E[a], T[a]['lr'])
        seedv[a] = {r['seed']: final(r, 'At') for r in rs}
        out[f'At_{a}'] = strip(summary(list(seedv[a].values())))
        out[f'loss_{a}'] = float(np.median([final(r, 'loss') for r in rs]))
        out[f'nrep_{a}'] = float(np.mean([final(r, 'nrep') for r in rs]))
    seedR = {r['seed']: final(r, 'At_R') for r in at_lr(E['adam_rotH'], T['adam_rotH']['lr'])}
    out['At_R_adam_rotH'] = strip(summary(list(seedR.values())))
    # A-P0
    p0 = all(abs(out[f'At_{a}']['mean']) < 0.02 for a in ['sgdm', 'muon_polar', 'adam_rotH'])
    out['A-P0'] = verdict(p0)
    d = paired(seedR, seedv['adam'])
    _, eq = tost(d, 0.03)
    ref = (d['ci95'][0] > 0 or d['ci95'][1] < 0) and abs(d['mean']) >= 0.03
    out['A-P0b'] = dict(diff=strip(d), verdict='CONFIRMED' if eq else ('REFUTED' if ref else 'INCONCLUSIVE'))
    # A-P1, A-P1s
    pv = {}
    for name, a in [('A-P1', 'adam'), ('A-P1s', 'signum')]:
        sm = summary(list(seedv[a].values()))
        ok = sm['mean'] <= -0.05 and sm['ci95'][1] < 0
        pv[name] = sm['p_ge0']
        if ok:
            v = 'CONFIRMED'
        elif sm['ci95'][1] >= 0:
            v = 'REFUTED'
        else:
            v = 'PARTIAL (sign confirmed, |mean| < 0.05 MEI)'
        out[name] = dict(stat=strip(sm), verdict=v)
    # A-P6 eps
    EPS = [1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    epsres = {}
    for e in EPS:
        rs = recs('eps_eval', 'ltms', 'adam', f'__eps{e:g}')
        if rs:
            epsres[e] = summary([final(r, 'At') for r in rs])
            epsres[e]['loss'] = float(np.median([final(r, 'loss') for r in rs]))
    if len(epsres) == len(EPS):
        rho, p = sst.spearmanr(np.log10(EPS), [epsres[e]['mean'] for e in EPS])
        ok = rho >= 0.8 and abs(epsres[1.0]['mean']) < 0.02
        pv['A-P6'] = float(p) if rho > 0 else 1.0
        out['A-P6'] = dict(spearman=float(rho), p=float(p), At_eps1=strip(epsres[1.0]),
                           per_eps={f'{e:g}': strip(epsres[e]) for e in EPS}, verdict=verdict(ok))
    adj = holm(pv)
    for k, v in adj.items():
        out[k]['holm_p'] = v
        if v >= 0.05 and out[k]['verdict'] == 'CONFIRMED':
            out[k]['verdict'] = 'INCONCLUSIVE (Holm)'
    # A-P1-lr: per-lr
    perlr = {}
    for a in arms:
        perlr[a] = {}
        for m in [0.25, 0.5, 1, 2, 4]:
            rs = at_lr(E[a], T[a]['lr'] * m)
            vals = [final(r, 'At') for r in rs if np.isfinite(final(r, 'loss'))]
            if len(vals) > 2:
                sm = summary(vals)
                perlr[a][m] = dict(lr=T[a]['lr'] * m, loss=float(np.median([final(r, 'loss') for r in rs])),
                                   **strip(sm))
    out['per_lr'] = perlr
    ok = all(perlr['adam'][m]['ci95'][1] < 0 for m in perlr['adam'])
    out['A-P1-lr'] = verdict(ok, refuted=any(perlr['adam'][m]['ci95'][0] > 0 for m in perlr['adam']) or None)
    if not ok and out['A-P1-lr'] != 'REFUTED':
        out['A-P1-lr'] = 'REFUTED (CI includes 0 at some lr)'
    # A-P1-sig
    d = paired(seedv['signum'], seedv['adam'])
    out['A-P1-sig'] = dict(diff=strip(d), verdict='CONFIRMED' if d['ci95'][1] < 0 else
                           ('REFUTED' if d['ci95'][0] > 0 else 'INCONCLUSIVE'))
    # A-P1-ml matched loss
    ml = {}
    for a in arms:
        vals = []
        for r in at_lr(E[a], T[a]['lr']):
            m_ = matched(r, Lstar, ['At'])
            if m_:
                vals.append(m_['At'])
        ml[a] = strip(summary(vals)) if vals else None
    out['matched_loss'] = dict(Lstar=Lstar, **ml)
    smA = ml['adam']
    out['A-P1-ml'] = verdict(smA['mean'] <= -0.05 and smA['ci95'][1] < 0)
    # time course (exploratory)
    tc = {}
    for a in arms:
        rs = at_lr(E[a], T[a]['lr'])
        ts = [l['t'] for l in rs[0]['logs']]
        tc[a] = dict(t=ts, At=[float(np.mean([r['logs'][i]['At'] for r in rs])) for i in range(len(ts))],
                     loss=[float(np.median([r['logs'][i]['loss'] for r in rs])) for i in range(len(ts))])
    out['timecourse'] = tc
    # robustness
    rob = {}
    t2p = f'{R}/tuned2.json'
    if os.path.exists(t2p):
        t2 = json.load(open(t2p))
        allok = True
        for c in ['ltms_m20', 'ltms_S09', 'ltms_n80m20']:
            rob[c] = {}
            for a in ['sgdm', 'adam', 'adam_rotH', 'muon_polar']:
                rs = recs('rob_eval', c, a)
                if not rs:
                    allok = None
                    continue
                for m in [0.5, 1, 2]:
                    sel = at_lr(rs, t2['rob'][c][a]['lr'] * m)
                    vals = [final(r, 'At') for r in sel if np.isfinite(final(r, 'loss'))]
                    if vals:
                        rob[c].setdefault(a, {})[m] = dict(loss=float(np.median([final(r, 'loss') for r in sel])),
                                                           **strip(summary(vals)))
                        if a == 'adam_rotH' and m == 1:
                            sm = summary([final(r, 'At_R') for r in sel])
                            rob[c][a]['R_basis'] = strip(sm)
            if allok is not None:
                if not (rob[c]['adam'][1]['ci95'][1] < 0 and abs(rob[c]['adam_rotH'][1]['mean']) < 0.02):
                    allok = False
        out['robustness'] = rob
        out['A-P-R'] = 'INCOMPLETE' if allok is None else verdict(allok)
    return out, seedv, seedR, epsres


# ============================ A2 ============================
def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def a2_cfg(c):
    out = {}
    T = tuned[c]
    Lstar = T['Lstar']
    arms = ['sgdm', 'adam', 'adam_rotH', 'muon_polar']
    E = {a: recs('eval', c, a) for a in arms}
    keys = ['MS', 'dead', 'nrep']
    M = {}  # arm -> list of dicts (seed, lr_mult, readout)
    excl = {}
    for a in arms:
        M[a] = []
        excl[a] = 0
        for r in E[a]:
            m_ = matched(r, Lstar, keys)
            mult = r['lr'] / T[a]['lr']
            if m_ is None or not np.isfinite(m_['MS']):
                excl[a] += 1
                continue
            M[a].append(dict(seed=r['seed'], mult=mult, **m_))
    out['Lstar'] = Lstar
    out['excluded_not_reaching_Lstar'] = excl
    out['n_runs'] = {a: len(E[a]) for a in arms}
    tl = {a: {d['seed']: d for d in M[a] if abs(d['mult'] - 1) < 1e-6} for a in arms}
    desc = {}
    for a in arms:
        desc[a] = {k: strip(summary([d[k] for d in tl[a].values()])) for k in keys + ['loss', 't']}
        # final readout too
        fr = at_lr(E[a], T[a]['lr'])
        desc[a]['final'] = {k: strip(summary([final(r, k) for r in fr])) for k in keys + ['loss']}
    out['tuned_lr_matched'] = desc
    # A-P2a
    d = paired({s: v['MS'] for s, v in tl['adam'].items()}, {s: v['MS'] for s, v in tl['adam_rotH'].items()})
    p, eq = tost(d, 0.03)
    ref = (d['ci95'][0] > 0 or d['ci95'][1] < 0) and abs(d['mean']) >= 0.03
    out['A-P2a'] = dict(diff=strip(d), tost_p=p, equivalent=eq, refuted=ref)
    # A-P2b/c: covariate adjusted
    def adjusted(a1, a0):
        rows = [(1.0, d['MS'], d['dead'], d['nrep'], math.log(d['loss']), d['seed']) for d in M[a1]] + \
               [(0.0, d['MS'], d['dead'], d['nrep'], math.log(d['loss']), d['seed']) for d in M[a0]]
        A = np.array(rows)
        seeds = np.unique(A[:, 5])
        def fit(Asub):
            X = np.column_stack([np.ones(len(Asub)), Asub[:, 0], Asub[:, 2], Asub[:, 3], Asub[:, 4]])
            return ols(Asub[:, 1], X)[1]
        est = fit(A)
        rng = np.random.default_rng(7)
        bs = []
        groups = {s: A[A[:, 5] == s] for s in seeds}
        for _ in range(2000):
            pick = rng.choice(seeds, len(seeds))
            bs.append(fit(np.vstack([groups[s] for s in pick])))
        bs = np.array(bs)
        sm = dict(mean=float(est), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                  ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))], n=len(A), boot=bs)
        p, eq = tost(sm, 0.03)
        ref = (sm['ci95'][0] > 0 or sm['ci95'][1] < 0) and abs(est) >= 0.03
        # raw (unadjusted) pooled difference for reference
        X = np.column_stack([np.ones(len(A)), A[:, 0]])
        raw = ols(A[:, 1], X)[1]
        return dict(coef=strip(sm), tost_p=p, equivalent=eq, refuted=ref, raw_pooled_diff=float(raw))
    out['A-P2b'] = adjusted('adam', 'sgdm')
    out['A-P2c'] = adjusted('muon_polar', 'sgdm')
    out['A-P2b_rotH_vs_sgd(expl)'] = adjusted('adam_rotH', 'sgdm')
    # A-P2d dead
    d = paired({s: v['dead'] for s, v in tl['sgdm'].items()}, {s: v['dead'] for s, v in tl['adam'].items()})
    out['A-P2d'] = dict(diff=strip(d), verdict='CONFIRMED' if d['ci95'][0] > 0 else
                        ('REFUTED' if d['ci95'][1] < 0 else 'INCONCLUSIVE'))
    # A-P2e descriptive: raw Adam - SGD at tuned lr (paired), per-lr, iso-nrep
    d = paired({s: v['MS'] for s, v in tl['adam'].items()}, {s: v['MS'] for s, v in tl['sgdm'].items()})
    out['raw_adam_minus_sgd_matched'] = strip(d)
    perlr = {}
    for a in arms:
        perlr[a] = {}
        for m in [0.25, 0.5, 1, 2, 4]:
            sel = [x for x in M[a] if abs(x['mult'] - m) < 1e-6]
            fr = at_lr(E[a], T[a]['lr'] * m)
            perlr[a][m] = dict(n_matched=len(sel),
                               MS_matched=float(np.mean([x['MS'] for x in sel])) if sel else None,
                               dead_matched=float(np.mean([x['dead'] for x in sel])) if sel else None,
                               nrep_matched=float(np.mean([x['nrep'] for x in sel])) if sel else None,
                               MS_final=float(np.nanmean([final(r, 'MS') for r in fr])),
                               loss_final=float(np.nanmedian([final(r, 'loss') for r in fr])),
                               nrep_final=float(np.nanmean([final(r, 'nrep') for r in fr])),
                               dead_final=float(np.nanmean([final(r, 'dead') for r in fr])))
    out['per_lr'] = perlr
    nstar = min(np.median([final(r, 'nrep') for r in at_lr(E[a], T[a]['lr'])]) for a in arms)
    iso = {}
    for a in arms:
        vals = {}
        for r in at_lr(E[a], T[a]['lr']):
            for l in r['logs']:
                if l['nrep'] >= nstar and np.isfinite(l['MS']):
                    vals[r['seed']] = l
                    break
        iso[a] = vals
    out['iso_nrep'] = dict(nstar=float(nstar),
                           **{a: dict(MS=strip(summary([v['MS'] for v in iso[a].values()])),
                                      loss=float(np.median([v['loss'] for v in iso[a].values()])),
                                      dead=float(np.mean([v['dead'] for v in iso[a].values()])))
                              for a in arms if iso[a]})
    if iso['adam'] and iso['sgdm']:
        out['iso_nrep']['adam_minus_sgd'] = strip(paired({s: v['MS'] for s, v in iso['adam'].items()},
                                                         {s: v['MS'] for s, v in iso['sgdm'].items()}))
        out['iso_nrep']['adam_minus_rotH'] = strip(paired({s: v['MS'] for s, v in iso['adam'].items()},
                                                          {s: v['MS'] for s, v in iso['adam_rotH'].items()}))
    return out, M, E


def a2():
    res = {c: a2_cfg(c) for c in ['rae', 'abs']}
    out = {c: r[0] for c, r in res.items()}
    fam = {}
    for key in ['A-P2a', 'A-P2b', 'A-P2c']:
        eq = all(out[c][key]['equivalent'] for c in ['rae', 'abs'])
        ref = any(out[c][key]['refuted'] for c in ['rae', 'abs'])
        p = max(out[c][key]['tost_p'] for c in ['rae', 'abs'])
        out[key] = dict(verdict='CONFIRMED' if eq else ('REFUTED' if ref else 'INCONCLUSIVE'), tost_p_max=p)
        if key != 'A-P2c':
            fam[key] = p
    adj = holm(fam)
    for k, v in adj.items():
        out[k]['holm_p'] = v
        if v >= 0.05 and out[k]['verdict'] == 'CONFIRMED':
            out[k]['verdict'] = 'INCONCLUSIVE (Holm)'
    out['A-P2d'] = out['rae']['A-P2d']['verdict']
    return out, res


if __name__ == '__main__':
    o1, seedv, seedR, epsres = a1()
    o2, res2 = a2()
    json.dump(dict(A1=o1, A2=o2), open(f'{R}/prereg_A.json', 'w'), indent=1, default=float)
    print(json.dumps({k: (v if isinstance(v, str) else v.get('verdict', '')) for k, v in o1.items()
                      if k.startswith('A-P')}, indent=0))
    print(json.dumps({k: v for k, v in o2.items() if k.startswith('A-P')}, indent=0, default=float))
