"""Pre-registered analysis for Paper B. Writes results/B/prereg_B.json."""
import json, os, sys
import numpy as np
from scipy import stats as sst
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import summary, holm, NB
from src.runner import load
from src.optimizers import B_ARMS

R = 'results/B'
sel = json.load(open(f'{R}/selected.json'))
CONF = ['G1', 'G2', 'G3', 'G4', 'OR']


def close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def get(c, a, which='tail'):
    p = f'{R}/eval/{c}__{a}.jsonl'
    if not os.path.exists(p):
        return {}
    lr = sel[c]['arms'][a][f'{which}_lr']
    return {r['seed']: r for r in load(p) if close(r['lr'], lr)}


def val(r, k):
    v = r['logs'][-1][k]
    if k == 'TR' and not np.isfinite(r['logs'][-1]['Lpi']):
        return 0.0
    return v


def boot_ratio(num_a, base, top, nb=NB, rng=None):
    """rho = (mean a - mean base)/(mean top - mean base), paired seed bootstrap."""
    rng = rng or np.random.default_rng(3)
    s = sorted(set(num_a) & set(base) & set(top))
    A = np.array([num_a[k] for k in s]); B0 = np.array([base[k] for k in s]); T = np.array([top[k] for k in s])
    est = (A.mean() - B0.mean()) / (T.mean() - B0.mean())
    idx = rng.integers(0, len(s), (nb, len(s)))
    bs = (A[idx].mean(1) - B0[idx].mean(1)) / (T[idx].mean(1) - B0[idx].mean(1))
    return dict(mean=float(est), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], n=len(s)), bs


def pdiff(a, b):
    s = sorted(set(a) & set(b))
    sm = summary([a[k] - b[k] for k in s])
    return sm


def strip(sm):
    return {k: v for k, v in sm.items() if k != 'boot'}


def config_tests(c):
    out = {}
    TR = {a: {s: val(r, 'TR') for s, r in get(c, a).items()} for a in B_ARMS}
    HR = {a: {s: val(r, 'HR') for s, r in get(c, a).items()} for a in B_ARMS}
    LP = {a: {s: val(r, 'Lpi') for s, r in get(c, a, 'loss').items()} for a in B_ARMS}
    BU = {a: {s: r['beta_upd'] for s, r in get(c, a).items()} for a in B_ARMS}
    out['T'] = sel[c]['T']
    out['per_arm'] = {a: dict(TR=strip(summary(list(TR[a].values()))), HR=float(np.mean(list(HR[a].values()))),
                              Lpi_losstuned=strip(summary(list(LP[a].values()))),
                              beta_upd=float(np.mean(list(BU[a].values()))),
                              tail_lr=sel[c]['arms'][a]['tail_lr'], loss_lr=sel[c]['arms'][a]['loss_lr'])
                      for a in B_ARMS if TR[a]}
    d1 = pdiff(TR['polar'], TR['adam']); d2 = pdiff(TR['polar'], TR['sgd'])
    ok = d1['mean'] >= 0.10 and d2['mean'] >= 0.10 and d1['ci95'][0] > 0 and d2['ci95'][0] > 0
    out['B-P1'] = dict(polar_minus_adam=strip(d1), polar_minus_sgd=strip(d2), ok=ok,
                       p=max(d1['p_le0'], d2['p_le0']),
                       refuted=d1['ci95'][1] < 0.10 or d2['ci95'][1] < 0.10)
    rN, bsN = boot_ratio(TR['normsgd'], TR['sgd'], TR['polar'])
    out['B-P3'] = dict(rho_normsgd=rN, ok=rN['mean'] <= 0.30 and rN['ci95'][1] < 0.5,
                       p=float((bsN >= 0.5).mean()), refuted=rN['ci95'][0] > 0.30)
    rK, bsK = boot_ratio(TR['kaon_iid'], TR['sgd'], TR['polar'])
    rKA, bsKA = boot_ratio(TR['kaon_iid'], TR['adam'], TR['polar'])
    ok = rK['mean'] >= 0.70 and rK['ci95'][0] > 0.4 and rKA['mean'] >= 0.70
    out['B-P5'] = dict(rho_kaon_iid_vs_sgd=rK, rho_kaon_iid_vs_adam=rKA, ok=ok,
                       p=float(max((bsK <= 0.4).mean(), (bsKA < 0.7).mean())),
                       refuted=rK['ci95'][1] < 0.70 or rKA['ci95'][1] < 0.70)
    # all recovery ratios (descriptive)
    out['recovery_vs_sgd'] = {a: boot_ratio(TR[a], TR['sgd'], TR['polar'])[0] for a in B_ARMS if a not in ('sgd', 'polar')}
    lp0 = np.mean(list(LP['polar'].values()))
    rel = {a: float(np.mean(list(LP[a].values())) / lp0 - 1) for a in ['muon_ns5', 'kaon_iid', 'kaon_chaos', 'freon_0.25', 'freon_0.75', 'normsgd', 'sgd', 'adam']}
    out['B-P2'] = dict(rel_Lpi_vs_polar=rel, ok=all(abs(rel[a]) <= 0.05 for a in ['muon_ns5', 'kaon_iid', 'kaon_chaos', 'freon_0.25', 'freon_0.75']))
    m = {a: np.mean(list(TR[a].values())) for a in B_ARMS}
    out['B-P6'] = dict(TR_normsgd=m['normsgd'], TR_freon025=m['freon_0.25'], TR_polar=m['polar'],
                       TR_freon075=m['freon_0.75'], ok=bool(m['normsgd'] < m['freon_0.25'] < m['polar']))
    out['B-P7_parts'] = dict(polar_minus_ns5=strip(pdiff(TR['polar'], TR['muon_ns5'])),
                             kiid_minus_kchaos=strip(pdiff(TR['kaon_iid'], TR['kaon_chaos'])))
    out['B-P7_ok'] = bool(out['B-P7_parts']['polar_minus_ns5']['mean'] >= 0.05 and
                          out['B-P7_parts']['kiid_minus_kchaos']['mean'] >= 0.05)
    # spectrum diagnostics
    spec = {}
    for a in B_ARMS:
        rs = list(get(c, a).values())
        if rs:
            spec[a] = {k: float(np.mean([r['spec'][-1][k] for r in rs])) for k in ['lt1e3', 'lt1e2', 'smax']}
    out['spectrum_final_grad'] = spec
    return out, TR, BU


def main():
    out = {}
    raw = {}
    for c in CONF:
        out[c], TRc, BUc = config_tests(c)
        raw[c] = (TRc, BUc)
    # ceilings
    for c in ['G1_unif', 'G2_unif']:
        rs = get(c, 'polar')
        out[c] = dict(TR=strip(summary([val(r, 'TR') for r in rs.values()])), T=sel[c]['T'])
    fam = {}
    for k in ['B-P1', 'B-P3', 'B-P5']:
        t = out['G1'][k]
        v = 'CONFIRMED' if t['ok'] else ('REFUTED' if t['refuted'] else 'INCONCLUSIVE')
        if sel['G1'].get('floored'):
            v = 'INCONCLUSIVE (floored)'
        out[k] = dict(verdict=v, p=t['p'])
        fam[k] = t['p']
    for k, v in holm(fam).items():
        out[k]['holm_p'] = v
        if v >= 0.05 and out[k]['verdict'] == 'CONFIRMED':
            out[k]['verdict'] = 'INCONCLUSIVE (Holm)'
    o = out['OR']['per_arm']
    out['B-P0'] = dict(verdict='CONFIRMED' if (o['polar']['TR']['mean'] > o['sgd']['TR']['mean'] and
                                              -0.15 <= o['polar']['beta_upd'] <= 0.15 and o['sgd']['beta_upd'] >= 0.6)
                       else 'REFUTED', TR_polar=o['polar']['TR']['mean'], TR_sgd=o['sgd']['TR']['mean'],
                       beta_polar=o['polar']['beta_upd'], beta_sgd=o['sgd']['beta_upd'])
    out['B-P2'] = 'CONFIRMED' if out['G1']['B-P2']['ok'] else 'REFUTED'
    out['B-P6'] = 'CONFIRMED' if out['G1']['B-P6']['ok'] else 'REFUTED'
    out['B-P7'] = 'CONFIRMED' if out['G3']['B-P7_ok'] else 'REFUTED'
    xs, ys = [], []
    for c in ['G1', 'G2', 'G3', 'G4']:
        TRc, BUc = raw[c]
        for a in B_ARMS:
            if TRc[a]:
                xs.append(np.mean(list(BUc[a].values()))); ys.append(np.mean(list(TRc[a].values())))
    rho, p = sst.spearmanr(xs, ys)
    out['B-P9'] = dict(spearman=float(rho), p=float(p), verdict='CONFIRMED' if rho <= -0.6 else 'REFUTED')
    rep = {}
    for c in ['G2', 'G3', 'G4']:
        rep[c] = {k: ('CONFIRMED' if out[c][k]['ok'] else ('REFUTED' if out[c][k]['refuted'] else 'INCONCLUSIVE'))
                  for k in ['B-P1', 'B-P3', 'B-P5']}
    out['B-Rep'] = rep
    ce = out['G1_unif']['TR']['mean']
    out['B-Ceil'] = dict(polar_TR=out['G1']['per_arm']['polar']['TR']['mean'], ceiling=ce,
                         verdict='CONFIRMED' if out['G1']['per_arm']['polar']['TR']['mean'] < 0.9 * ce else 'REFUTED')
    json.dump(out, open(f'{R}/prereg_B.json', 'w'), indent=1, default=float)
    for k in ['B-P0', 'B-P1', 'B-P3', 'B-P5', 'B-P2', 'B-P6', 'B-P7', 'B-P9', 'B-Rep', 'B-Ceil']:
        print(k, out[k] if isinstance(out[k], str) else {kk: vv for kk, vv in out[k].items()})


if __name__ == '__main__':
    main()
