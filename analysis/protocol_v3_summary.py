"""Primary family of PROTOCOL_v3 (I-1 C1, I-1 C2, N-1, N-2) with Holm, plus the interpretability
example (top-feature labelling of neurons) on Study 2 representative runs. Writes results/protocol_v3_summary.json"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import holm
from analysis.audit.geometry import haar, at_exact, rep_norm


def labelling(W, signed):
    """Label each neuron (or neuron half) by its largest-|weight| feature; report number of distinct
    features labelled and the mean share of the neuron's squared incoming weight taken by its label."""
    rows = [np.clip(W, 0, None), np.clip(-W, 0, None)] if signed else [W]
    labs, share = [], []
    for X in rows:
        X2 = X ** 2
        ok = X2.sum(1) > 1e-12
        labs += list(np.argmax(X2[ok], 1)); share += list((X2.max(1) / X2.sum(1).clip(1e-30))[ok])
    return dict(n_features_labelled=int(len(set(labs))), mean_top_share=float(np.mean(share)))


def main():
    I = json.load(open('results/intervene_final/analysis.json'))['primary']
    N = json.load(open('results/noise_final/analysis.json'))['primary']
    p = {'I_C1': I['I_C1']['rise']['p_greater'], 'I_C2': I['I_C2']['rise']['p_greater'],
         'N_C1': N['N_C1']['p_one_sided'], 'N_C2': N['N_C2']['p_one_sided']}
    out = dict(pvals=p, holm=holm(p), intervention=I, noise=N)
    import pandas as pd
    d = pd.read_csv('results/audit/confirm_runs.csv')
    ex = {}
    for c, lr, T in [('C6', 0.064, 24000), ('C1', 0.064, 24000)]:
        g = d[(d.cid == c) & (d.arm == 'adam') & (d.lr == lr) & (d['T'] == T)].sort_values('At')
        r = g.iloc[(len(g) - 1) // 2]
        Z = np.load(f'results/confirm/{c}__adam__T{T}__W.npz')
        k = [i for i in range(len(Z['seed'])) if Z['seed'][i] == r.seed and abs(Z['lr'][i] - lr) < 1e-12][0]
        W = Z['W'][k].astype(float)
        Q = haar(W.shape[0], np.random.default_rng(11))
        ex[c] = dict(seed=int(r.seed), At=float(at_exact(W)), At_rot=float(at_exact(Q @ W)),
                     aligned_unsigned=labelling(W, False), aligned_signed=labelling(W, True),
                     rotated_unsigned=labelling(Q @ W, False), rotated_signed=labelling(Q @ W, True))
    out['labelling_example'] = ex
    json.dump(out, open('results/protocol_v3_summary.json', 'w'), indent=1)
    print(json.dumps(dict(holm=out['holm'], ex=ex), indent=1))


if __name__ == '__main__':
    main()
