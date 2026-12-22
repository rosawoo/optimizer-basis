"""Protocol v6 primary report (Holm over C2, C6, C1). Writes results/rev6_dir_confirm_analysis/primary.json."""
import json, numpy as np
s = json.load(open('results/rev6_dir_confirm_analysis/summary.json'))
C = ['C2', 'C6', 'C1']
ps = np.array([s[c]['transfer']['diff_t']['p'] for c in C])
order = np.argsort(ps); holm = np.empty(3); run = 0
for r, i in enumerate(order):
    run = max(run, min(1, (3 - r) * ps[i])); holm[i] = run
out = {}
for c, p, h in zip(C, ps, holm):
    t = s[c]['transfer']; d = t['diff']
    verdict = ('curvature adds meaningful information' if h < 0.05 and d['lo'] > 0.01 else
               'detectable but below 0.01' if h < 0.05 and d['hi'] < 0.01 else 'not established')
    out[c] = dict(D=d, p=float(p), holm=float(h), verdict=verdict,
                  cos_geoV=float(np.mean(list(t['geoV']['per'].values()))), cos_geoVP=float(np.mean(list(t['geoV+P']['per'].values()))),
                  P_minus_L4=s[c]['P_minus_L4'], cos_P=s[c]['cos_P'], cos_L4=s[c]['cos_L4'], cos_F=s[c]['cos_F'])
    print(c, f"D={d['mean']:.4f} [{d['lo']:.4f},{d['hi']:.4f}] pos {d['n_pos']}/16 holm={h:.2g} -> {verdict}; "
             f"geoV {out[c]['cos_geoV']:.3f} geoV+P {out[c]['cos_geoVP']:.3f}; P-L4 {s[c]['P_minus_L4']['mean']:.3f} "
             f"[{s[c]['P_minus_L4']['lo']:.3f},{s[c]['P_minus_L4']['hi']:.3f}]")
json.dump(out, open('results/rev6_dir_confirm_analysis/primary.json', 'w'), indent=1)
