"""Width-80 orientation test (exploratory, revision 8). Usage: python scripts/run_w80.py [workers]

Question: at n/m = 2, width 80, is high alignment reachable and stable under Adam, or does Adam fail to select it?
Sources (stored runs, seeds 9500-9507, n = 160, m = 80, S = 0.99, equal importance, data seed 31):
  r24   end of the 24k ratio-sweep run (results/ratio/n160m80__lr0.064.npz)
  l48   end of the 48k long run (results/long80/n160m80__T48000__s9500.npz)
For each source checkpoint (W*, b*): three orientations with identical Gram matrix and function,
  native  W*;   haar  Q W* (Q Haar, Generator(s + 66));   opt  Q* W*, Q* the best rotation found for the hard
  localization score (analysis/review/flmax.fl_max, 32 Haar restarts + identity, 300 steps; a lower bound on the optimum)
and two arms each, adam and rm (norm-matched tangent removal), state reset, v4.1 continuation recipe (peak 0.016,
warmup 200, cosine to 0.1 over 12k steps, B = 512, bias by Adam at the same rate; the source runs used 0.3x for the
bias), shared batches (Generator(s + 444_444)). Writes results/w80/{src}__s{seed}.npz with snapshots."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

SEEDS = list(range(9500, 9508))
SNAP = sorted({0, 10, 100, 250, 500, 1000, 2000, 3000, 4500, 6000, 9000, 12000})


def source(src, s):
    if src == 'r24':
        Z = np.load('results/ratio/n160m80__lr0.064.npz')
        it = list(Z['t']).index(24000)
    else:
        Z = np.load('results/long80/n160m80__T48000__s9500.npz')
        it = len(Z['t']) - 1
    k = list(Z['seed']).index(s)
    return Z['W'][it, k].astype(np.float64), Z['b'][it, k].astype(np.float64)


def run(job):
    from src.tms import Cfg, haar
    from src.ordinary import run_slots
    from analysis.review.flmax import fl_max
    torch.set_num_threads(1)
    src, s = job
    out = f'results/w80/{src}__s{s}.npz'
    if os.path.exists(out):
        return
    t0 = time.time()
    W, b = source(src, s)
    best, Qs = fl_max(W, restarts=32, steps=300, seed=s)
    Qh = haar(1, 80, torch.Generator().manual_seed(s + 66))[0].double().numpy()
    ors = dict(native=np.eye(80), haar=Qh, opt=Qs)
    slots = [(o, a) for o in ors for a in ['adam', 'rm']]
    K = len(slots)
    cfg = Cfg(model='ltms', n=160, m=80, S=0.99, imp=1.0, B=512)
    sl = dict(sidx=[0] * K, arm=[a for _, a in slots],
              W=torch.tensor(np.stack([ors[o] @ W for o, _ in slots]), dtype=torch.float32),
              b=torch.tensor(np.stack([b] * K), dtype=torch.float32),
              MW=torch.zeros(K, 80, 160), VW=torch.zeros(K, 80, 160), Mb=torch.zeros(K, 160, 1),
              Vb=torch.zeros(K, 160, 1), tbc=[0] * K, peak=[0.016] * K, off=[0] * K, Tsch=[12000] * K)
    G = lambda x: torch.Generator().manual_seed(int(x))
    res = run_slots(cfg, 1, sl, 12000, [G(s + 444_444)], [G(s + 555_555)], G(s + 777_777), set(SNAP))
    sn = res['snaps']
    np.savez_compressed(out, t=np.array(sn['t']), W=torch.stack(sn['W']).numpy(), b=torch.stack(sn['b']).numpy(),
                        Z=torch.stack(sn['Z']).numpy(), orient=np.array([o for o, _ in slots]),
                        arm=np.array([a for _, a in slots]), best_found=best, src_W=W, src_b=b, Qopt=Qs,
                        tsq=sn['acc'][-1]['tsq'].numpy(), lensq=sn['acc'][-1]['lensq'].numpy(), wall=time.time() - t0)
    print('done', out, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    from multiprocessing import Pool
    os.makedirs('results/w80', exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    jobs = [(src, s) for s in SEEDS for src in ['r24', 'l48']]
    with Pool(w, maxtasksperchild=1) as p:
        p.map(run, jobs, chunksize=1)
    print('W80 DONE', flush=True)
