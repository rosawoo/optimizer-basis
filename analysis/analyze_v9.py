"""Analysis for protocol v9 (attention positive control). python analysis/analyze_v9.py pilot|final"""
import json, sys, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from analyze_v7 import boot


def per_seed(block, key):
    arms, sidx = block['arm'], block['sidx']
    tr = block['trace']
    out = {}
    for k, a in enumerate(arms):
        v = np.array(tr[key][k])
        out.setdefault(a, {})[sidx[k]] = v
    return out, tr['t']


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def main(phase):
    D = f'results/v9_{phase}'
    rng = np.random.default_rng(2041)
    out = {}
    for name in ['two', 'dense', 'two64', 'dense64']:
        f = f'{D}/{name}.json'
        if not os.path.exists(f):
            continue
        R = json.load(open(f)); S = len(R['seeds'])
        res = {}
        fk = R['fork']
        for key in ['A_V', 'A_O', 's4_V', 'k90_V', 'nrep']:
            v, t = per_seed(fk, key)
            res[f'fork_{key}_start'] = {a: float(np.mean([v[a][s][0] for s in range(S)])) for a in v}
            res[f'fork_{key}_end'] = {a: float(np.mean([v[a][s][-1] for s in range(S)])) for a in v}
            d = {a: np.array([v[a][s][-1] - v[a][s][0] for s in range(S)]) for a in v}
            if key in ('A_V', 'A_O', 's4_V'):
                for b in ['proc', 'rm', 'rev']:
                    res[f'fork_{key}_adam_minus_{b}'] = boot(d['adam'] - d[b], rng)
        pair = {a: np.array(x) for a, x in fk['pair'].items()}
        res['pair_mean'] = {a: float(x.mean()) for a, x in pair.items()}
        res['pair_proc_minus_alt'] = boot(pair['proc'] - pair['adam_alt'], rng)
        x = pair['proc'] - pair['adam_alt'] - 0.01
        res['P2_p'] = float(stats.ttest_1samp(x, 0, alternative='less').pvalue) if S > 1 else None
        arms = fk['arm']; L = fk['loss_eval']
        res['fork_loss'] = {a: float(np.mean([L[k] for k in range(len(arms)) if arms[k] == a])) for a in set(arms)}
        res['fork_attn'] = {a: float(np.mean([fk['attn_j'][k] for k in range(len(arms)) if arms[k] == a])) for a in set(arms)}
        acc = fk['acc']
        res['fork_tshare'] = {a: float(np.mean([acc['tan2'][k] / acc['step2'][k] for k in range(len(arms)) if arms[k] == a]))
                              for a in set(arms)}
        res['proc_out_max'] = float(max(acc['proc_out']))
        z = R['zero']
        for key in ['A_V', 'A_O', 'k90_V', 'nrep']:
            v, t = per_seed(z, key)
            res[f'zero_{key}_end'] = {a: float(np.mean([v[a][s][-1] for s in range(S)])) for a in v}
            if key in ('A_V', 'k90_V'):
                rep = np.array([z['trace'][key + '_rep'][k][-1] for k in range(len(z['arm'])) if z['arm'][k] == 'adam'])
                res[f'zero_{key}_replay_end'] = float(rep.mean())
                ad = np.array([v['adam'][s][-1] for s in range(S)])
                res[f'zero_{key}_adam_minus_replay'] = boot(ad - rep, rng)
        v, _ = per_seed(z, 'A_V')
        res['zero_A_V_adam_minus_proc'] = boot(np.array([v['adam'][s][-1] - v['proc'][s][-1] for s in range(S)]), rng)
        zl = z['loss_eval']; za = z['arm']
        res['zero_loss'] = {a: float(np.mean([zl[k] for k in range(len(za)) if za[k] == a])) for a in set(za)}
        res['base_loss'] = float(np.mean(R['base']['loss_eval']))
        res['base_A_V_6k'] = float(np.mean([R['base']['trace']['A_V'][k][-1] for k in range(S)]))
        out[name] = res
    names = [n for n in ['two', 'dense'] if n in out]
    sec = [n for n in ['two64', 'dense64'] if n in out]
    p1 = [out[n]['fork_A_V_adam_minus_proc']['p_t_greater'] for n in names]
    p2 = [out[n]['P2_p'] for n in names]
    if S > 1:
        for n, a, b in zip(names, holm(p1), holm(p2)):
            out[n]['P1_holm'] = a; out[n]['P2_holm'] = b
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    for n in names + sec:
        r = out[n]
        print(n, 'base loss', round(r['base_loss'], 5), 'A_V@6k', round(r['base_A_V_6k'], 3))
        print('  fork A_V start/end', {a: (round(r['fork_A_V_start'][a], 3), round(r['fork_A_V_end'][a], 3)) for a in r['fork_A_V_end']})
        for b in ['proc', 'rm', 'rev']:
            c = r[f'fork_A_V_adam_minus_{b}']; print('  adam-', b, round(c['mean'], 4), [round(x, 4) for x in c['ci95']], c['n_pos'], '/', c['n'])
        print('  A_O adam-proc', round(r['fork_A_O_adam_minus_proc']['mean'], 4))
        print('  pair', {a: round(x, 4) for a, x in r['pair_mean'].items()}, 'proc-alt', round(r['pair_proc_minus_alt']['mean'], 4), r['pair_proc_minus_alt']['ci95'])
        print('  loss', r['fork_loss'], 'attn', r['fork_attn'], 'tshare', r['fork_tshare'], 'procout', r['proc_out_max'])
        print('  zero A_V', r['zero_A_V_end'], 'replay', r['zero_A_V_replay_end'], 'k90', r['zero_k90_V_end'], 'k90 rep', r['zero_k90_V_replay_end'], 'zero loss', r['zero_loss'])
        if 'P1_holm' in r: print('  P1 holm', r['P1_holm'], 'P2 holm', r['P2_holm'])


if __name__ == '__main__':
    main(sys.argv[1])
