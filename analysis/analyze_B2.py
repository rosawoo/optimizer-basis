"""Pre-registered analysis for B2 (time-to-tail). Writes results/B2/prereg_B2.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import holm
from src.runner import load
from src.optimizers import B_ARMS
from scripts.run_B2 import tau50, CONFIGS

R = 'results/B2'
sel = json.load(open(f'{R}/selected.json'))
NB = 10000


def data(c):
    D = {}
    for a in B_ARMS:
        rs = load(f'{R}/eval/{c}__{a}.jsonl')
        D[a] = {r['seed']: r for r in rs}
    return D


def tests(c):
    D = data(c)
    T = CONFIGS[c][3]
    seeds = sorted(set.intersection(*[set(D[a]) for a in B_ARMS]))
    lt = {a: np.array([np.log(tau50(D[a][s])) for s in seeds]) for a in B_ARMS}
    cens = {a: int(sum(tau50(D[a][s]) >= T for s in seeds)) for a in B_ARMS}
    rng = np.random.default_rng(11)
    idx = rng.integers(0, len(seeds), (NB, len(seeds)))
    out = dict(T_max=T, censored=cens, n=len(seeds),
               tau50_geomean={a: float(np.exp(lt[a].mean())) for a in B_ARMS},
               tuned_lr={a: sel[c][a]['lr'] for a in B_ARMS})
    def sp(a, b):  # log tau(a) - log tau(b)
        d = lt[a] - lt[b]; bs = d[idx].mean(1)
        return dict(mean=float(d.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], boot=bs)
    def rho(x):
        num = lt['sgd'] - lt[x]; den = lt['sgd'] - lt['polar']
        est = num.mean() / den.mean() if den.mean() != 0 else np.nan
        bs = num[idx].mean(1) / den[idx].mean(1)
        return dict(mean=float(est), ci95=[float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]), bs
    s1, s2 = sp('sgd', 'polar'), sp('adam', 'polar')
    L = np.log(1.5)
    ok = s1['mean'] >= L and s2['mean'] >= L and s1['ci95'][0] > 0 and s2['ci95'][0] > 0
    out['B2-P1'] = dict(logspeedup_vs_sgd={k: v for k, v in s1.items() if k != 'boot'},
                        logspeedup_vs_adam={k: v for k, v in s2.items() if k != 'boot'}, ok=bool(ok),
                        refuted=bool(s1['ci95'][1] < L or s2['ci95'][1] < L),
                        p=float(max((s1['boot'] <= 0).mean(), (s2['boot'] <= 0).mean())))
    rN, bN = rho('normsgd')
    out['B2-P3'] = dict(rho=rN, ok=bool(rN['mean'] >= .7 and rN['ci95'][0] > .4), refuted=bool(rN['ci95'][1] < .7),
                        p=float(np.nanmean(bN <= .4)))
    rK, bK = rho('kaon_iid')
    out['B2-P5'] = dict(rho=rK, ok=bool(rK['mean'] >= .7 and rK['ci95'][0] > .4), refuted=bool(rK['ci95'][1] < .7),
                        p=float(np.nanmean(bK <= .4)))
    out['rho_all'] = {a: rho(a)[0] for a in B_ARMS if a not in ('sgd', 'polar')}
    g = out['tau50_geomean']
    out['B2-P2'] = dict(ratio_to_polar={a: g[a] / g['polar'] for a in ['normsgd', 'muon_ns5', 'kaon_chaos', 'kaon_iid', 'freon_0.25', 'freon_0.75']})
    out['B2-P2']['ok'] = bool(all(1 / 1.5 <= v <= 1.5 for v in out['B2-P2']['ratio_to_polar'].values()))
    # secondary: TR at T* = median polar tau50, L_pi at T_max
    tstar = int(np.median([tau50(D['polar'][s]) for s in seeds]))
    def at(r, t):
        best = None
        for l in r['logs']:
            if l['t'] <= t:
                best = l
        return best
    out['T_star'] = tstar
    out['TR_at_Tstar'] = {a: float(np.mean([at(D[a][s], tstar)['TR'] for s in seeds])) for a in B_ARMS}
    out['TR_final'] = {a: float(np.mean([D[a][s]['logs'][-1]['TR'] for s in seeds])) for a in B_ARMS}
    out['HR_at_Tstar'] = {a: float(np.mean([at(D[a][s], tstar)['HR'] for s in seeds])) for a in B_ARMS}
    out['Lpi_final'] = {a: float(np.mean([D[a][s]['logs'][-1]['Lpi'] for s in seeds])) for a in B_ARMS}
    out['beta_upd'] = {a: float(np.mean([D[a][s]['beta_upd'] for s in seeds])) for a in B_ARMS}
    return out


def verdict(t, floored=False):
    if floored:
        return 'INCONCLUSIVE (floored/censored)'
    return 'CONFIRMED' if t['ok'] else ('REFUTED' if t['refuted'] else 'INCONCLUSIVE')


def main():
    out = {c: tests(c) for c in ['G1', 'G3']}
    g5 = {}
    for a in ['sgd', 'adam', 'polar', 'muon_ns5']:
        rs = load(f'{R}/tune/G5__{a}.jsonl')
        g5[a] = {str(lr): dict(tau50=[tau50(r) for r in rs if r['lr'] == lr],
                               TR_final=float(np.mean([r['logs'][-1]['TR'] for r in rs if r['lr'] == lr])),
                               Lpi_final=float(np.mean([r['logs'][-1]['Lpi'] for r in rs if r['lr'] == lr])))
                 for lr in sorted(set(r['lr'] for r in rs))}
    out['G5_floor_tuning_seeds'] = g5
    for k in ['B2-P1', 'B2-P3', 'B2-P5']:
        out[k] = dict(verdict='INCONCLUSIVE (G5 floored: Polar censored on all seeds/lrs)')
    out['B2-P2'] = 'INCONCLUSIVE (G5 floored)'
    out['B2-Rep'] = {c: {k: verdict(out[c][k], out[c]['censored']['polar'] > out[c]['n'] // 2) for k in ['B2-P1', 'B2-P3', 'B2-P5']}
                     | {'B2-P2': 'CONFIRMED' if out[c]['B2-P2']['ok'] else 'REFUTED'} for c in ['G1', 'G3']}
    json.dump(out, open(f'{R}/prereg_B2.json', 'w'), indent=1, default=float)
    for c in ['G1', 'G3']:
        o = out[c]
        print(c, 'cens', o['censored'], '\n tau', {a: round(v) for a, v in o['tau50_geomean'].items()},
              '\n lr', o['tuned_lr'], '\n rho', {a: (round(v['mean'], 2), [round(x, 2) for x in v['ci95']]) for a, v in o['rho_all'].items()},
              '\n TR@T*', o['T_star'], {a: round(v, 2) for a, v in o['TR_at_Tstar'].items()},
              '\n Lpi', {a: round(v, 3) for a, v in o['Lpi_final'].items()}, '\n beta', {a: round(v, 2) for a, v in o['beta_upd'].items()})
    for k in ['B2-P1', 'B2-P3', 'B2-P5', 'B2-P2', 'B2-Rep']:
        print(k, out[k])


if __name__ == '__main__':
    main()
