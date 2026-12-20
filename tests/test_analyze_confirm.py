"""Synthetic-data tests of the confirmatory analysis (verdict logic, exclusions, a-hat recovery)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from analysis.analyze_confirm import build_cells, analyze, CIDS, ETAS, TS, RAE_ETAS

SEEDS = list(range(3000, 3012))


def rec(cid, arm, rot, lr, T, B, seed, fixed=False, **m):
    logs = [dict(t=T, loss=m.pop('loss', 0.01), **{k: v for k, v in m.items() if k in ('At', 'At_R', 'MS')})]
    r = dict(cid=cid, arm=arm, rot=rot, fixed=fixed, lr=lr, seed=seed, cfg=dict(T=T, B=B), logs=logs)
    r.update({k: v for k, v in m.items() if k not in ('At', 'At_R', 'MS')})
    return r


def synth(a_true=2.0, noise_dep=True, rng=None, scale=1.0):
    rng = rng or np.random.default_rng(0)
    R = []
    F = lambda e, T: scale * 0.08 * np.tanh(0.6 * (a_true * np.log(e) + np.log(T) - (2 * np.log(0.016) + np.log(6000))))
    for c in CIDS:
        for e in ETAS:
            for T in TS:
                for s in SEEDS:
                    A = F(e, T) + rng.normal(0, 0.01)
                    R.append(rec(c, 'adam', False, e, T, 512, s, At=A, z_phi=-20 * A + rng.normal(0, 0.1)))
        if c in ('C1', 'C2', 'C3'):
            for s in SEEDS:
                R.append(rec(c, 'adam', True, 0.064, 24000, 512, s, At=rng.normal(0, 0.005),
                             At_R=F(0.064, 24000) + rng.normal(0, 0.01), z_phi=0.0))
    for s in SEEDS:
        R.append(rec('C1', 'sgdm', False, 3.2, 6000, 512, s, At=rng.normal(0, 0.005), z_phi=0.0))
        R.append(rec('C1', 'adam', False, 0.064, 6000, 2048, s, fixed=True,
                     At=(-0.03 if noise_dep else 0.06) + rng.normal(0, 0.01), z_phi=0.0))
        R.append(rec('C1', 'adam', False, 0.064, 6000, 2048, s, At=0.06 + rng.normal(0, 0.01), z_phi=0.0))
    for rot in (False, True):
        for e in RAE_ETAS:
            for T in TS:
                for s in SEEDS:
                    g = -0.05 * (1 - (np.log(e * e * T) - np.log(1.5e-3)) / (np.log(6.1) - np.log(1.5e-3)))
                    R.append(rec('RAE', 'adam', rot, e, T, 512, s, MS=0.5 + (0 if rot else g) + rng.normal(0, 0.005)))
    return R


def test_true_model_confirms_and_recovers_a():
    out = analyze(build_cells(synth()), nb=2000, nb_a=200)
    assert out['gates']['G1_pass'] and out['gates']['G2_pass']
    assert abs(out['P']['P2']['a_hat'] - 2.0) < 0.2
    assert all(v == 'CONFIRMED' for v in out['verdict'].values()), out['verdict']


def test_eta_T_clock_refutes_P2():
    out = analyze(build_cells(synth(a_true=1.0)), nb=2000, nb_a=200)
    assert out['verdict']['P2'] == 'REFUTED'
    assert abs(out['P']['P2']['a_hat'] - 1.0) < 0.2


def test_no_noise_dependence_refutes_P4():
    out = analyze(build_cells(synth(noise_dep=False)), nb=2000, nb_a=200)
    assert out['verdict']['P4'] == 'REFUTED'


def test_exclusion_rule_marks_NA():
    R = synth()
    n = 0
    for r in R:
        if r['cid'] == 'C1' and r['arm'] == 'adam' and r['lr'] == 0.064 and r['cfg']['T'] == 24000 \
                and r['cfg']['B'] == 512 and not r['rot'] and n < 4:
            r['logs'][-1]['loss'] = 1.0; n += 1
    cells = build_cells(R)
    c = cells[('C1', 'adam', 0.064, 24000, 512)]
    assert c['n_excl'] == 4 and c['NA']
    out = analyze(cells, nb=500, nb_a=50)
    assert not out['P']['P1']['gen']['C1']['ok']


def test_vectorized_sse_matches_polyfit():
    # a-hat from the vectorized fit equals a brute-force np.polyfit grid search
    rng = np.random.default_rng(3)
    out = analyze(build_cells(synth(a_true=1.7, rng=rng)), nb=200, nb_a=5)
    import analysis.analyze_confirm as ac
    cells = build_cells(synth(a_true=1.7, rng=np.random.default_rng(3)))
    best, AG = None, np.round(np.arange(0.5, 3.5 + 1e-9, 0.025), 3)
    tot = np.zeros(len(AG))
    for c in CIDS:
        P = np.array([(e, T, x['logs'][-1]['At']) for e in ETAS for T in TS
                      for x in cells[(c, 'adam', e, T, 512)]['runs']])
        for j, a in enumerate(AG):
            xx = a * np.log(P[:, 0]) + np.log(P[:, 1])
            tot[j] += ((np.polyval(np.polyfit(xx, P[:, 2], 3), xx) - P[:, 2]) ** 2).sum()
    assert out['P']['P2']['a_hat'] == float(AG[np.argmin(tot)])


def test_sensitivity_without_C6_runs():
    out = analyze(build_cells(synth()), nb=500, nb_a=20, cids=CIDS[:5])
    assert out['P']['P1']['gen_ok'] and len(out['P']['P2']['per_cfg']) == 5


def test_NA_cell_fails_tests_that_need_it():
    R = synth()
    for r in R:
        if r['cid'] == 'C2' and r['lr'] == 0.064 and r['cfg']['T'] == 24000 and not r['rot'] and r['arm'] == 'adam':
            r['logs'][-1]['loss'] = 1.0
    out = analyze(build_cells(R), nb=500, nb_a=20)
    assert out['verdict']['P1'].startswith('FAILED') and out['verdict']['P2'].startswith('FAILED')
    assert out['verdict']['P3'].startswith('FAILED')
    assert out['verdict']['P4'] == 'CONFIRMED' and out['verdict']['P5'] == 'CONFIRMED'
    assert out['P']['P1']['p_holm'] == 1.0
    out2 = analyze(build_cells(R, exclude=False), nb=500, nb_a=20)
    assert not out2['P']['P1']['NA_cells']
