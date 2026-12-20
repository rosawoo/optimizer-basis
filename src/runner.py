"""Job runner: each job trains one K-stacked batch and appends JSONL records."""
import json, os, subprocess, time
import torch


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:
        return 'na'


def _init():
    torch.set_num_threads(1)


def run_tms_job(job):
    """job: dict(out, cfg(dict), arm, rot, eps, lrs, seeds, tag(dict))."""
    from .tms import Cfg, train
    _init()
    if os.path.exists(job['out']):
        return job['out']
    cfg = Cfg(**job['cfg'])
    t0 = time.time()
    logs, _, _ = train(cfg, job['arm'], job['lrs'], job['seeds'], data_seed=job.get('data_seed', 1),
                       rot=job.get('rot', False), eps=job.get('eps', 1e-8))
    wall = time.time() - t0
    gh = git_hash()
    tmp = job['out'] + '.tmp'
    with open(tmp, 'w') as f:
        for k, (lr, s) in enumerate(zip(job['lrs'], job['seeds'])):
            rec = dict(job.get('tag', {}), cfg=cfg.d(), arm=job['name'], base_arm=job['arm'],
                       rot=job.get('rot', False), eps=job.get('eps', 1e-8), lr=lr, seed=s,
                       logs=logs[k], wall=wall / len(job['lrs']), git=gh)
            f.write(json.dumps(rec) + '\n')
    os.replace(tmp, job['out'])
    print(f"done {job['out']} {wall:.0f}s", flush=True)
    return job['out']


def run_assoc_job(job):
    from .assoc import train
    _init()
    if os.path.exists(job['out']):
        return job['out']
    t0 = time.time()
    res = train(job['arm'], job['lrs'], job['seeds'], kind=job['kind'], N=job['N'], d=job.get('d', 64),
                alpha=job['alpha'], T=job['T'], data_seed=job.get('data_seed', 1),
                log_every=job.get('log_every', 250))
    wall = time.time() - t0
    gh = git_hash()
    tmp = job['out'] + '.tmp'
    with open(tmp, 'w') as f:
        for k, (lr, s) in enumerate(zip(job['lrs'], job['seeds'])):
            rec = dict(job.get('tag', {}), arm=job['arm'], lr=lr, seed=s, kind=job['kind'], N=job['N'],
                       alpha=job['alpha'], T=job['T'], wall=wall / len(job['lrs']), git=gh, **res[k])
            f.write(json.dumps(rec) + '\n')
    os.replace(tmp, job['out'])
    print(f"done {job['out']} {wall:.0f}s", flush=True)
    return job['out']


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def pool_map(fn, jobs, workers=2):
    import multiprocessing as mp
    jobs = sorted(jobs, key=lambda j: -len(j.get('lrs', [])) * j.get('cost', 1))
    with mp.get_context('fork').Pool(workers, initializer=_init, maxtasksperchild=1) as p:
        return p.map(fn, jobs, chunksize=1)
