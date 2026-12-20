"""Render the auto-generated tables of results/CONFIRMATORY_RESULTS.md from results/confirm_analysis.json.
Prints markdown to stdout; prose is written by hand around it."""
import json

o = json.load(open('results/confirm_analysis.json'))
P, V = o['P'], o['verdict']
f = lambda s: f"{s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]"
print('## Sanity gates\n')
print('| gate | values | pass |\n|---|---|---|')
print(f"| G1 (rotH, SGD-m: abs(Ã) ≤ 0.02) | " + ', '.join(f'{k}: {v:+.4f}' for k, v in o['gates']['G1'].items()) + f" | {o['gates']['G1_pass']} |")
print(f"| G2 (abs(Ã_R(rotH) − Ã(Adam)) ≤ 0.03) | " + ', '.join(f'{k}: {v:+.4f}' for k, v in o['gates']['G2'].items()) + f" | {o['gates']['G2_pass']} |")
print('\n## Primary tests (Holm across 5, α = 0.05)\n')
print('| test | statistic [95% CI] | n | p (one-sided) | p Holm | conditions | verdict |\n|---|---|---|---|---|---|---|')
p1 = P['P1']
print(f"| P1 sign reversal | mean_c[Ã(0.064,24k) − Ã(0.004,1.5k)] = {p1['stat']:+.3f} [{p1['ci95'][0]:+.3f}, {p1['ci95'][1]:+.3f}] | 12/cell × 6 cfg | {p1['p']:.4f} | {p1['p_holm']:.4f} | ≥+0.10 & CI>0: {p1['point_ok']}; generalisation {p1['n_gen']}/6 (need ≥5) | **{V['P1']}** |")
p2 = P['P2']
print(f"| P2 clock exponent | â = {p2['a_hat']:.3f} [{p2['ci95'][0]:.3f}, {p2['ci95'][1]:.3f}] | {p2['n_runs']} runs | {p2['p']:.4f} | {p2['p_holm']:.4f} | â∈[1.4,2.6] & CI lo>1.25: {p2['point_ok']} | **{V['P2']}** |")
p3 = P['P3']
print(f"| P3 Φ mechanism | mean_c z_Φ(0.064,24k) = {p3['z_hi']['mean']:+.2f} [{p3['z_hi']['ci95'][0]:+.2f}, {p3['z_hi']['ci95'][1]:+.2f}] | 12 × 6 | {p3['p']:.4f} | {p3['p_holm']:.4f} | Spearman ≤ −0.6 in {p3['n_spearman_ok']}/6 (need ≥5); pooled<0: {p3['pooled_ok']} | **{V['P3']}** |")
p4 = P['P4']
print(f"| P4 noise required | Ã(fixed) − Ã(fresh) = {p4['diff']['mean']:+.3f} [{p4['diff']['ci95'][0]:+.3f}, {p4['diff']['ci95'][1]:+.3f}] | {p4['fixed']['n']}+{p4['fresh']['n']} | {p4['p']:.4f} | {p4['p_holm']:.4f} | diff≤−0.04 & CI<0: {p4['diff_ok']}; Ã(fixed)={p4['fixed']['mean']:+.3f} ≤ 0.01: {p4['fixed_ok']} | **{V['P4']}** |")
p5 = P['P5']
c = p5['cells']
print(f"| P5 ReLU frame cost | gap(0.016,24k) − gap(0.001,1.5k) = {f(p5['contrast'])} | 12+12/cell | {p5['p']:.4f} | {p5['p_holm']:.4f} | gap(0.001,1.5k)={c['0.001_1500']['gap']['mean']:+.3f} (≤−0.02, CI<0: {p5['low_ok']}); gap(0.016,24k)={c['0.016_24000']['gap']['mean']:+.3f} (≥−0.01: {p5['high_ok']}); Spearman={p5['spearman']:+.2f} (≥0.7: {p5['spearman_ok']}) | **{V['P5']}** |")
print('\n## P1 generalisation per config\n')
print('| config | Ã(0.064,24k) | hi ok | Ã(0.004,1.5k) | lo ok | both |\n|---|---|---|---|---|---|')
for k, g in p1['gen'].items():
    print(f"| {k} | {f(g['hi'])} | {g['hi_ok']} | {f(g['lo'])} | {g['lo_ok']} | {g['ok']} |")
print('\n## Per-config Ã table (mean [95% CI], n=12 unless excluded; z_Φ mean)\n')
cells = [f'{e}_{T}' for e in [0.004, 0.016, 0.064] for T in [1500, 6000, 24000]]
print('| η, T | η²T | ' + ' | '.join(o['table']) + ' |\n|---|---|' + '---|' * len(o['table']))
for k in cells:
    e, T = k.split('_')
    print(f"| {e}, {T} | {float(e)**2*int(T):.3g} | " + ' | '.join(
        f"{o['table'][cfg][k]['At']['mean']:+.3f} [{o['table'][cfg][k]['At']['ci95'][0]:+.3f},{o['table'][cfg][k]['At']['ci95'][1]:+.3f}] (z_Φ {o['table'][cfg][k]['z_phi']:+.1f})"
        for cfg in o['table']) + ' |')
print('\n## P2 details\n')
print(f"Per-config â: " + ', '.join(f'{k} {v:.3f}' for k, v in p2['per_cfg'].items()) + f" (in [1.25,3] in ≥5/6: {p2['per_cfg_ok']}).")
print(f"Mean |ΔÃ| over 12 ηT-matched pairs = {p2['etaT_matched_absdiff']:.4f}; over 12 η²T-matched pairs = {p2['eta2T_matched_absdiff']:.4f}; difference {p2['pair_diff']['mean']:+.4f} [{p2['pair_diff']['ci95'][0]:+.4f}, {p2['pair_diff']['ci95'][1]:+.4f}] (secondary criterion met: {p2['pair_ok']}).")
print('\n## P3 details\n')
print('Spearman(ln η²T, z_Φ) per config: ' + ', '.join(f'{k} {v:+.2f}' for k, v in p3['spearman'].items()) + '. z_Φ(0.064,24k) per config: ' + ', '.join(f'{k} {v:+.2f}' for k, v in p3['z_hi_per_cfg'].items()) + '.')
print('\n## P5 cells (R-AE; gap = MS(Adam) − MS(Adam-rotH))\n')
print('| η, T | η²T | gap [95% CI] | MS Adam | MS rotH | matched-loss gap (secondary; n reaching L*) |\n|---|---|---|---|---|---|')
for k, v in c.items():
    e, T = k.split('_'); ml = p5['matched_loss_secondary'][k]
    print(f"| {e}, {T} | {float(e)**2*int(T):.3g} | {f(v['gap'])} | {v['MS_adam']:.3f} | {v['MS_rotH']:.3f} | {('%+.3f' % ml['gap']) if ml['gap'] is not None else 'NA'} ({ml['n'][0]},{ml['n'][1]}) |")
print('\n## Secondary (uncorrected, exploratory)\n')
s = o['secondary']
print(f"- S1: Ã(0.064,24k) in C2 = {s['S1']['At']:+.3f} (≥ +0.3: {s['S1']['ok']}).")
print(f"- S2: Spearman(Ã, −z_Φ) over {s['S2']['n']} L-TMS runs = {s['S2']['spearman']:+.3f} (≥ 0.5: {s['S2']['ok']}).")
print(f"- S3: sign agreement over 9 cells: C5 vs C1 {s['S3']['sign_agree_C5_vs_C1']}/9, C6 vs C2 {s['S3']['sign_agree_C6_vs_C2']}/9. Signs (η-major, T-minor): " + '; '.join(f"{k} {''.join('+' if x > 0 else '−' for x in v)}" for k, v in s['S3']['signs'].items()) + '.')
print(f"- S4: R-AE abs(gap(0.004,24k) − gap(0.016,1.5k)) = {s['S4']['absdiff']:.4f} (≤ 0.015: {s['S4']['ok']}).")
print('\n## Exclusions\n')
print(('\n'.join(f'- {k}: {v[0]}/{v[1]} excluded, NA={v[2]}' for k, v in o['excl'].items())) or '- none')
print('\n## NA cells (pre-registered rule: >25% of a cell excluded => NA; a test needing an NA cell fails)\n')
print(f"- Gates: {o['gates']['NA_cells']}")
for k, v in P.items():
    print(f"- {k}: {v['NA_cells'] or 'none'}")
print('\n## Sensitivity: literal compute-cap rule (C6 dropped; ≥4 of 5)\n')
print(', '.join(f'{k}: {v}' for k, v in o['sensitivity_noC6']['verdict'].items()))
d = o['descriptive_no_exclusion']
print('\n## NON-BINDING descriptive re-analysis: no exclusion rule (all 12 runs in every cell)\n')
print('| test | statistic | verdict under same rules |\n|---|---|---|')
print(f"| P1 | {d['P']['P1']['stat']:+.3f} [{d['P']['P1']['ci95'][0]:+.3f}, {d['P']['P1']['ci95'][1]:+.3f}]; generalisation {d['P']['P1']['n_gen']}/6 | {d['verdict']['P1']} |")
print(f"| P2 | â = {d['P']['P2']['a_hat']:.3f} [{d['P']['P2']['ci95'][0]:.3f}, {d['P']['P2']['ci95'][1]:.3f}] | {d['verdict']['P2']} |")
print(f"| P3 | z_Φ(0.064,24k) = {d['P']['P3']['z_hi']['mean']:+.2f} [{d['P']['P3']['z_hi']['ci95'][0]:+.2f}, {d['P']['P3']['z_hi']['ci95'][1]:+.2f}]; Spearman ≤ −0.6 in {d['P']['P3']['n_spearman_ok']}/6 | {d['verdict']['P3']} |")
print(f"| P4 | {d['P']['P4']['diff']['mean']:+.3f} | {d['verdict']['P4']} |")
print(f"| P5 | {d['P']['P5']['contrast']['mean']:+.3f} | {d['verdict']['P5']} |")
print(f"\nGates without exclusion: G1 {d['gates']['G1']} pass={d['gates']['G1_pass']}; G2 {d['gates']['G2']} pass={d['gates']['G2_pass']}.")
