"""POST-HOC EXPLORATORY analysis for Paper A (E1-E6). Writes results/A/explore_A.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import summary
from src.runner import load

R = 'results/A'


def st(v):
    s = summary(v)
    return dict(mean=s['mean'], ci95=s['ci95'], n=s['n'])


def diff_unpaired(a, b, nb=10000):
    rng = np.random.default_rng(1)
    a, b = np.array(a), np.array(b)
    bs = a[rng.integers(0, len(a), (nb, len(a)))].mean(1) - b[rng.integers(0, len(b), (nb, len(b)))].mean(1)
    return dict(mean=float(a.mean() - b.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])


out = {}
# E1: same-lr comparison of Adam (neuron basis) vs Adam-rotH (R basis), core L-TMS, eval seeds
A = load(f'{R}/eval/ltms__adam.jsonl'); H = load(f'{R}/eval/ltms__adam_rotH.jsonl')
e1 = {}
for lr in sorted(set(r['lr'] for r in A) & set(r['lr'] for r in H)):
    a = [r['logs'][-1]['At'] for r in A if r['lr'] == lr]
    h = [r['logs'][-1]['At_R'] for r in H if r['lr'] == lr]
    hn = [r['logs'][-1]['At'] for r in H if r['lr'] == lr]
    e1[lr] = dict(adam=st(a), rotH_Rbasis=st(h), rotH_neuron=st(hn), diff_R_minus_adam=diff_unpaired(h, a))
out['E1_same_lr_frame_tracking'] = e1
# full lr curve (tuning + eval seeds) for adam / signum / rotH
curve = {}
for arm, key in [('adam', 'At'), ('signum', 'At'), ('adam_rotH', 'At_R'), ('adam_rotH', 'At'), ('sgdm', 'At'), ('muon_polar', 'At')]:
    rs = load(f'{R}/tune/ltms__{arm}.jsonl') + load(f'{R}/eval/ltms__{arm}.jsonl')
    d = {}
    for lr in sorted(set(r['lr'] for r in rs)):
        v = [r['logs'][-1][key] for r in rs if r['lr'] == lr and np.isfinite(r['logs'][-1]['loss'])]
        if len(v) > 2:
            d[lr] = dict(st(v), loss=float(np.median([r['logs'][-1]['loss'] for r in rs if r['lr'] == lr])))
    curve[f'{arm}:{key}'] = d
out['E1_lr_curve_tune_plus_eval'] = curve
# E2: eps sweeps at fixed lr
nu = json.load(open(f'{R}/eps_nu.json'))['nu']
EPS = [1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
e2 = {}
for lr0 in [0.008, 0.064]:
    e2[lr0] = {}
    for e in EPS:
        rs = load(f'{R}/x_eps/ltms__adam__lr{lr0:g}__eps{e:g}.jsonl')
        e2[lr0][e] = dict(st([r['logs'][-1]['At'] for r in rs]), loss=float(np.median([r['logs'][-1]['loss'] for r in rs])))
out['E2_eps_fixed_lr'] = e2
out['nu'] = nu
# E4: long training
rs = load(f'{R}/x_long/ltms__adam.jsonl')
e4 = {}
for lr in [0.016, 0.032]:
    v = [r for r in rs if r['lr'] == lr]
    e4[lr] = dict(final=st([r['logs'][-1]['At'] for r in v]), t=[l['t'] for l in v[0]['logs']],
                  At=[float(np.mean([r['logs'][i]['At'] for r in v])) for i in range(len(v[0]['logs']))],
                  loss=float(np.median([r['logs'][-1]['loss'] for r in v])))
out['E4_long_training_T24000'] = e4
# E5: batch size
b4096 = load(f'{R}/x_batch/ltms__adam__B4096.jsonl')
b512 = load(f'{R}/x_eps/ltms__adam__lr0.064__eps1e-08.jsonl')  # same seeds 200-215, data_seed 3, B=512
out['E5_batch'] = dict(B4096=st([r['logs'][-1]['At'] for r in b4096]), B512=st([r['logs'][-1]['At'] for r in b512]),
                       diff=diff_unpaired([r['logs'][-1]['At'] for r in b4096], [r['logs'][-1]['At'] for r in b512]),
                       loss4096=float(np.median([r['logs'][-1]['loss'] for r in b4096])),
                       loss512=float(np.median([r['logs'][-1]['loss'] for r in b512])))
# E6: ReLU at higher lr (+ main eval lrs) - full Adam vs Adam-rotH lr curves
e6 = {}
for c in ['rae', 'abs']:
    e6[c] = {}
    for a in ['adam', 'adam_rotH', 'sgdm', 'muon_polar']:
        rs = load(f'{R}/eval/{c}__{a}.jsonl')
        if a in ('adam', 'adam_rotH'):
            rs = rs + load(f'{R}/x_relu_hilr/{c}__{a}.jsonl')
        d = {}
        for lr in sorted(set(r['lr'] for r in rs)):
            v = [r['logs'][-1] for r in rs if r['lr'] == lr]
            ms = [x['MS'] for x in v if np.isfinite(x['MS'])]
            if len(ms) > 2:
                d[lr] = dict(MS=st(ms), loss=float(np.median([x['loss'] for x in v])),
                             nrep=float(np.mean([x['nrep'] for x in v])), dead=float(np.mean([x['dead'] for x in v])))
        e6[c][a] = d
    # Adam - rotH at each common lr
    e6[c]['adam_minus_rotH'] = {}
    A_ = load(f'{R}/eval/{c}__adam.jsonl') + load(f'{R}/x_relu_hilr/{c}__adam.jsonl')
    H_ = load(f'{R}/eval/{c}__adam_rotH.jsonl') + load(f'{R}/x_relu_hilr/{c}__adam_rotH.jsonl')
    for lr in sorted(set(r['lr'] for r in A_) & set(r['lr'] for r in H_)):
        a = [r['logs'][-1]['MS'] for r in A_ if r['lr'] == lr and np.isfinite(r['logs'][-1]['MS'])]
        h = [r['logs'][-1]['MS'] for r in H_ if r['lr'] == lr and np.isfinite(r['logs'][-1]['MS'])]
        if len(a) > 2 and len(h) > 2:
            e6[c]['adam_minus_rotH'][lr] = diff_unpaired(a, h)
out['E6_relu_lr_curves'] = e6
json.dump(out, open(f'{R}/explore_A.json', 'w'), indent=1, default=float)
for k in ['E1_same_lr_frame_tracking']:
    for lr, v in out[k].items():
        print('E1', lr, round(v['adam']['mean'], 3), round(v['rotH_Rbasis']['mean'], 3), v['diff_R_minus_adam'])
for lr0, d in e2.items():
    print('E2', lr0, {f'{e:g}': (round(v['mean'], 3), round(v['loss'], 4)) for e, v in d.items()})
print('E4', {lr: (v['final'], v['loss']) for lr, v in e4.items()})
print('E5', out['E5_batch'])
for c in e6:
    print('E6', c, {lr: (round(v['mean'], 3), [round(x, 3) for x in v['ci95']]) for lr, v in e6[c]['adam_minus_rotH'].items()})
