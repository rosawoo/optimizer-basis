"""Primary/secondary statistics for Study I (plans/PROTOCOL_v3.md §3, §5).
Usage: python analysis/analyze_intervene_stats.py {pilot|final}; writes results/intervene_<phase>/analysis.json"""
import json, sys
import numpy as np
import pandas as pd
from scipy import stats

NB = 10000
SESOI = {'C1': 0.01, 'C2': 0.05}


def summ(x, rng):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    tci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x)) if len(x) > 1 else (np.nan, np.nan)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)),
                boot_ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                t_ci95=[float(tci[0]), float(tci[1])],
                p_greater=float(stats.ttest_1samp(x, 0, alternative='greater').pvalue))


def main(phase):
    rng = np.random.default_rng(4321)
    d = pd.read_csv(f'results/intervene_{phase}/geometry.csv')
    T = d.t.max()
    out = dict(primary={}, by_eta={})
    for (c, e), g in d.groupby(['cid', 'eta_c']):
        a = g.pivot_table(index=['seed', 'arm'], columns='t', values='At')
        f = g[g.t == T].set_index(['seed', 'arm'])
        H = [f'reset_H{k}' for k in range(1, 5)]
        rec = dict(rise=[], closure=[], gapT=[], gap0=[], E_P=[], pred_H=[], gram_H=[], raw_H=[], proc_H=[], proc_sgd=[],
                   restart=[], AI0=[], AIT=[], AH0=[], AHT=[], loss_H=[], loss_I=[], loss0=[], nfunc_H=[], cross_pred=[],
                   rise_sgd=[])
        for s in sorted(g.seed.unique()):
            hT = np.mean([a.loc[(s, h), T] for h in H]); h0 = np.mean([a.loc[(s, h), 0] for h in H])
            sg = a.loc[(s, 'sgd_H1'), T] - a.loc[(s, 'sgd_H1'), 0]
            I0, IT = a.loc[(s, 'reset_I'), 0], a.loc[(s, 'reset_I'), T]
            rec['rise'].append((hT - h0) - sg); rec['rise_sgd'].append(sg)
            rec['gap0'].append(I0 - h0); rec['gapT'].append(IT - hT)
            rec['closure'].append(1 - (IT - hT) / (I0 - h0))
            rec['AI0'].append(I0); rec['AIT'].append(IT); rec['AH0'].append(h0); rec['AHT'].append(hT)
            ph = np.mean([f.loc[(s, h), 'procrustes_rel'] for h in H])
            rec['proc_H'].append(ph); rec['proc_sgd'].append(f.loc[(s, 'sgd_H1'), 'procrustes_rel'])
            rec['E_P'].append(ph - f.loc[(s, 'sgd_H1'), 'procrustes_rel'])
            rec['pred_H'].append(np.mean([f.loc[(s, h), 'pred_rel'] for h in H]))
            rec['gram_H'].append(np.mean([f.loc[(s, h), 'gram_rel'] for h in H]))
            rec['raw_H'].append(np.mean([f.loc[(s, h), 'W_raw_rel'] for h in H]))
            rec['cross_pred'].append(np.mean([f.loc[(s, h), 'cross_pred_rel'] for h in H]))
            rec['restart'].append(IT - a.loc[(s, 'cont'), T])
            rec['loss_H'].append(np.mean([f.loc[(s, h), 'test_loss'] for h in H]))
            rec['loss_I'].append(f.loc[(s, 'reset_I'), 'test_loss'])
            rec['loss0'].append(g[(g.seed == s) & (g.t == 0) & (g.arm == 'reset_I')].test_loss.iloc[0])
            rec['nfunc_H'].append(np.mean([f.loc[(s, h), 'nfunc'] for h in H]))
        r = {k: summ(v, rng) for k, v in rec.items()}
        r['stable'] = bool(r['E_P']['boot_ci95'][1] <= 0.02 and r['pred_H']['mean'] <= 0.05)
        out['by_eta'][f'{c}|{e:g}'] = r
        if e == 0.016:
            out['primary'][f'I_{c}'] = dict(rise=r['rise'], sesoi=SESOI[c], ci_above_sesoi=bool(r['rise']['boot_ci95'][0] > SESOI[c]),
                                            stability=dict(E_P=r['E_P'], pred_H=r['pred_H'], stable=r['stable']))
    json.dump(out, open(f'results/intervene_{phase}/analysis.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    o = main(sys.argv[1])
    for k, r in o['by_eta'].items():
        print(k, {kk: (round(v['mean'], 4), [round(z, 4) for z in v['boot_ci95']]) for kk, v in r.items()
                  if isinstance(v, dict) and kk in ('rise', 'rise_sgd', 'closure', 'E_P', 'pred_H', 'gram_H', 'raw_H', 'proc_H', 'proc_sgd', 'restart', 'AI0', 'AIT', 'AH0', 'AHT', 'loss0', 'loss_H', 'nfunc_H')}, 'stable', r['stable'], 'p', r['rise']['p_greater'])
