"""Paper A driver: A1 (L-TMS core + eps sweep + robustness) and A2 (R-AE, ABS).
Usage: python scripts/run_A.py  (resumable; skips finished jobs)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
from src.runner import run_tms_job, pool_map, load

R = 'results/A'
os.makedirs(R, exist_ok=True)
WORKERS = 2

def geo(lo, k=7):
    return [float(f'{lo * 2 ** i:.6g}') for i in range(k)]

ARMS = {  # name: (base arm, rot, grid lo)
    'sgdm': ('sgdm', False, 0.05),
    'adam': ('adam', False, 5e-4),
    'adam_rotH': ('adam', True, 5e-4),
    'muon_polar': ('muon_polar', False, 2.5e-3),
    'signum': ('signum', False, 2.5e-4),
}
CFG = {
    'ltms': dict(model='ltms', n=40, m=10, S=0.99),
    'rae': dict(model='rae', n=40, m=10, S=0.99),
    'abs': dict(model='abs', n=40, m=20, S=0.99),
    'ltms_m20': dict(model='ltms', n=40, m=20, S=0.99),
    'ltms_S09': dict(model='ltms', n=40, m=10, S=0.9),
    'ltms_n80m20': dict(model='ltms', n=80, m=20, S=0.99),
}
CORE_ARMS = {'ltms': ['sgdm', 'adam', 'adam_rotH', 'muon_polar', 'signum'],
             'rae': ['sgdm', 'adam', 'adam_rotH', 'muon_polar'],
             'abs': ['sgdm', 'adam', 'adam_rotH', 'muon_polar']}
TUNE_SEEDS = {'ltms': list(range(8)), 'rae': list(range(4)), 'abs': list(range(4))}
EVAL_SEEDS = {'ltms': list(range(100, 132)), 'rae': list(range(100, 116)), 'abs': list(range(100, 116))}
MULT5 = [0.25, 0.5, 1, 2, 4]


def job(phase, cfgname, arm, lrs, seeds, data_seed, eps=1e-8, suffix=''):
    base, rot, _ = ARMS[arm]
    LR, SD = [], []
    for lr in lrs:
        for s in seeds:
            LR.append(lr); SD.append(s)
    os.makedirs(f'{R}/{phase}', exist_ok=True)
    return dict(out=f'{R}/{phase}/{cfgname}__{arm}{suffix}.jsonl', cfg=CFG[cfgname], name=arm, arm=base,
                rot=rot, eps=eps, lrs=LR, seeds=SD, data_seed=data_seed,
                tag=dict(phase=phase, config=cfgname), cost=CFG[cfgname]['m'] * CFG[cfgname]['n'] / 400)


def select(path, key='loss'):
    recs = load(path)
    by = {}
    for r in recs:
        v = r['logs'][-1][key]
        by.setdefault(r['lr'], []).append(v if np.isfinite(v) else np.inf)
    med = {lr: float(np.median(v)) for lr, v in by.items()}
    best = min(med, key=lambda l: med[l])
    return best, med


def main():
    # ---------------- phase 1: tuning (A1 core + A2) ----------------
    jobs = []
    for c, arms in CORE_ARMS.items():
        for a in arms:
            jobs.append(job('tune', c, a, geo(ARMS[a][2]), TUNE_SEEDS[c], data_seed=1))
    pool_map(run_tms_job, jobs, WORKERS)
    tp = f'{R}/tuned.json'
    if not os.path.exists(tp):
        tuned = {}
        for c, arms in CORE_ARMS.items():
            tuned[c] = {}
            for a in arms:
                best, med = select(f'{R}/tune/{c}__{a}.jsonl')
                tuned[c][a] = dict(lr=best, median_final_loss=med)
                tuned[c][a]['median_final_loss'] = {k: v for k, v in med.items()}
            tuned[c]['Lstar'] = 1.1 * max(tuned[c][a]['median_final_loss'][tuned[c][a]['lr']] for a in arms)
        json.dump(tuned, open(tp, 'w'), indent=1)
    tuned = json.load(open(tp))
    print(json.dumps({c: {a: v['lr'] if isinstance(v, dict) else v for a, v in d.items()} for c, d in tuned.items()}))

    # nu for eps sweep: median sqrt(v_hat) of W for Adam at tuned lr, seeds 0-3, t=2000
    np_path = f'{R}/eps_nu.json'
    if not os.path.exists(np_path):
        from src.tms import Cfg, train
        torch.set_num_threads(1)
        lr = tuned['ltms']['adam']['lr']
        _, _, _, opt = train(Cfg(**CFG['ltms'], T=2000), 'adam', [lr] * 4, [0, 1, 2, 3], data_seed=1,
                             return_opt=True)
        vh = opt.v[0] / (1 - 0.999 ** opt.t)
        nu = float(vh.sqrt().median())
        json.dump(dict(nu=nu, lr=lr), open(np_path, 'w'))
    nu = json.load(open(np_path))['nu']
    EPS = [1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    # ---------------- phase 2: eval core + eps tuning + robustness tuning ----------------
    jobs = []
    for c, arms in CORE_ARMS.items():
        for a in arms:
            lr0 = tuned[c][a]['lr']
            jobs.append(job('eval', c, a, [lr0 * m for m in MULT5], EVAL_SEEDS[c], data_seed=2))
    lrA = tuned['ltms']['adam']['lr']
    for e in EPS:
        base = lrA * max(1.0, e / nu)
        jobs.append(job('eps_tune', 'ltms', 'adam', [base * m for m in MULT5], list(range(8)), data_seed=1,
                        eps=e, suffix=f'__eps{e:g}'))
    for c in ['ltms_m20', 'ltms_S09', 'ltms_n80m20']:
        for a in ['sgdm', 'adam', 'adam_rotH', 'muon_polar']:
            lr0 = tuned['ltms'][a]['lr']
            jobs.append(job('rob_tune', c, a, [lr0 * m for m in MULT5], list(range(4)), data_seed=1))
    pool_map(run_tms_job, jobs, WORKERS)

    # ---------------- phase 3: eps eval + robustness eval ----------------
    t2 = f'{R}/tuned2.json'
    if not os.path.exists(t2):
        d = dict(eps={}, rob={})
        for e in EPS:
            best, med = select(f'{R}/eps_tune/ltms__adam__eps{e:g}.jsonl')
            d['eps'][f'{e:g}'] = dict(lr=best, median_final_loss=med)
        for c in ['ltms_m20', 'ltms_S09', 'ltms_n80m20']:
            d['rob'][c] = {}
            for a in ['sgdm', 'adam', 'adam_rotH', 'muon_polar']:
                best, med = select(f'{R}/rob_tune/{c}__{a}.jsonl')
                d['rob'][c][a] = dict(lr=best, median_final_loss=med)
        json.dump(d, open(t2, 'w'), indent=1)
    d = json.load(open(t2))
    jobs = []
    for e in EPS:
        jobs.append(job('eps_eval', 'ltms', 'adam', [d['eps'][f'{e:g}']['lr']], list(range(100, 132)),
                        data_seed=2, eps=e, suffix=f'__eps{e:g}'))
    for c in ['ltms_m20', 'ltms_S09', 'ltms_n80m20']:
        for a in ['sgdm', 'adam', 'adam_rotH', 'muon_polar']:
            lr0 = d['rob'][c][a]['lr']
            jobs.append(job('rob_eval', c, a, [lr0 * m for m in [0.5, 1, 2]], list(range(100, 116)), data_seed=2))
    pool_map(run_tms_job, jobs, WORKERS)
    print('ALL A DONE')


if __name__ == '__main__':
    main()
