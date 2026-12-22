"""Rev6 audit, part 1: the eta-T sweep exclusion rule and the reversal contrast, from raw logs.
Writes results/rev6_audit/{exclusion_C2_high.csv, exclusion_all.csv, reversal.json}."""
import json, glob, csv, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis.analyze_confirm import load_all, build_cells, key
OUT = 'results/rev6_audit'; os.makedirs(OUT, exist_ok=True)
R = load_all()
cells = build_cells(R, exclude=True)
common = {}
for row in csv.DictReader(open('results/audit/confirm_runs.csv')):
    common[(row['cid'], row['arm'], float(row['lr']), int(row['T']), int(row['B']), int(row['seed']))] = row
raw = {}
for r in R: raw.setdefault(key(r), []).append(r)
rows = []
for k, rs in raw.items():
    cid, arm, lr, T, B = k
    if cid == 'RAE': continue
    ref = (cid, 'adam', 0.004, T, 512)
    refl = [x['logs'][-1]['loss'] for x in raw[ref]]; med = float(np.median(refl))
    for x in rs:
        L = x['logs'][-1]['loss']; c = common.get((cid, arm, lr, T, B, x['seed']), {})
        rows.append(dict(cid=cid, arm=arm, lr=lr, T=T, B=B, seed=x['seed'], selection_loss=L,
                         reference='median final logged loss, adam eta=0.004, same config and T (B=512)',
                         ref_median=med, threshold=3*med, excluded=bool(not np.isfinite(L) or L > 3*med),
                         own_cell_median=float(np.median([y['logs'][-1]['loss'] for y in rs])),
                         loss_common=float(c.get('loss_common', 'nan')), coverage=int(float(c.get('nfunc', 'nan'))) if c else -1,
                         At_logged=x['logs'][-1]['At'], At_common=float(c.get('At', 'nan'))))
keys = list(rows[0].keys())
with open(f'{OUT}/exclusion_all.csv', 'w') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
hi = [r for r in rows if r['cid'] == 'C2' and r['arm'] == 'adam' and r['lr'] == 0.064 and r['T'] == 24000 and r['B'] == 512]
with open(f'{OUT}/exclusion_C2_high.csv', 'w') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(sorted(hi, key=lambda r: r['seed']))
# consistency with the original pipeline
for k, c in cells.items():
    if k[0] == 'RAE': continue
    mine = sum(r['excluded'] for r in rows if (r['cid'], r['arm'], r['lr'], r['T'], r['B']) == k)
    assert mine == c['n_excl'], (k, mine, c['n_excl'])
# reversal contrast from raw logged At (as originally computed) and common-probe At
def At(cid, lr, T, col, keep=None):
    rs = {r['seed']: r for r in rows if r['cid'] == cid and r['arm'] == 'adam' and r['lr'] == lr and r['T'] == T and r['B'] == 512}
    return {s: r[col] for s, r in rs.items() if keep is None or keep(r)}
C = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']; seeds = list(range(3000, 3012))
def contrast(cfgs, col, keep=None, idx=None):
    vals = []
    for c in cfgs:
        hi_ = At(c, 0.064, 24000, col, keep); lo = At(c, 0.004, 1500, col, keep)
        sh = [s for s in (idx if idx is not None else seeds) if s in hi_]; sl = [s for s in (idx if idx is not None else seeds) if s in lo]
        if not sh or not sl: return np.nan
        vals.append(np.mean([hi_[s] for s in sh]) - np.mean([lo[s] for s in sl]))
    return float(np.mean(vals))
rng = np.random.default_rng(0); out = {}
for name, cfgs in [('all_six', C), ('leave_C2_out', [c for c in C if c != 'C2'])]:
    for col in ['At_logged', 'At_common']:
        for kn, keep in [('all_runs', None), ('retained', lambda r: not r['excluded'])]:
            est = contrast(cfgs, col, keep)
            bs = []
            for _ in range(5000):
                idx = list(rng.choice(seeds, 12))
                v = contrast(cfgs, col, keep, idx)
                if np.isfinite(v): bs.append(v)
            out[f'{name}|{col}|{kn}'] = dict(est=est, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_boot_valid=len(bs))
hi_sorted = sorted(hi, key=lambda r: r['seed'])
out['C2_high'] = dict(n=len(hi), n_excluded=sum(r['excluded'] for r in hi), n_coverage_lt40=sum(r['coverage'] < 40 for r in hi),
                     excluded_and_lost=sum(r['excluded'] and r['coverage'] < 40 for r in hi),
                     excluded_full_coverage=sum(r['excluded'] and r['coverage'] == 40 for r in hi),
                     kept_but_lost=sum((not r['excluded']) and r['coverage'] < 40 for r in hi),
                     threshold=hi_sorted[0]['threshold'], ref_median=hi_sorted[0]['ref_median'], own_median=hi_sorted[0]['own_cell_median'])
out['excluded_cells_all'] = {f'{k}': c['n_excl'] for k, c in cells.items() if c['n_excl'] and k[0] != 'RAE'}
json.dump(out, open(f'{OUT}/reversal.json', 'w'), indent=1)
for r in hi_sorted: print(r['seed'], f"{r['selection_loss']:.5f} thr={r['threshold']:.5f} own_med={r['own_cell_median']:.5f} excl={r['excluded']} common={r['loss_common']:.5f} cov={r['coverage']} At={r['At_common']:.3f}")
print(json.dumps({k: v for k, v in out.items() if k != 'excluded_cells_all'}, indent=1)); print(out['excluded_cells_all'])
