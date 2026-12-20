"""POST-HOC EXPLORATORY (not pre-registered; see plans/DEVIATIONS.md). New seeds 200-215, data_seed=3.
E2: Adam eps sweep at fixed lrs 0.008 (anti-aligned regime) and 0.064 (aligned regime); lr scaled by max(1,eps/nu).
E4: training length: Adam lr in {0.016, 0.032} for T=24000 (cosine schedule over 24k) -> does the
    late drift towards alignment continue with time (lr x time) ?
E5: gradient noise: Adam lr 0.064 with B=4096 (8x less noise) vs B=512 (E2 eps=1e-8 run is the control).
E6: ReLU models at higher Adam lr: Adam and Adam-rotH at lr in {0.016, 0.064} for R-AE and ABS."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.run_A import job, R, CFG
from src.runner import pool_map, run_tms_job

nu = json.load(open(f'{R}/eps_nu.json'))['nu']
EPS = [1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
S = list(range(200, 216))
jobs = []
for lr0 in [0.008, 0.064]:
    for e in EPS:
        jobs.append(job('x_eps', 'ltms', 'adam', [lr0 * max(1.0, e / nu)], S, data_seed=3,
                        eps=e, suffix=f'__lr{lr0:g}__eps{e:g}'))
j = job('x_long', 'ltms', 'adam', [0.016, 0.032], S, data_seed=3)
j['cfg'] = dict(CFG['ltms'], T=24000); j['cost'] = 4
jobs.append(j)
j = job('x_batch', 'ltms', 'adam', [0.064], S, data_seed=3, suffix='__B4096')
j['cfg'] = dict(CFG['ltms'], B=4096); j['cost'] = 8
jobs.append(j)
for c in ['rae', 'abs']:
    for a in ['adam', 'adam_rotH']:
        jobs.append(job('x_relu_hilr', c, a, [0.016, 0.064], S, data_seed=3))
if __name__ == '__main__':
    pool_map(run_tms_job, jobs, 2)
    print('EXPLORE DONE')
