"""Analysis for protocol v8 (plans/PROTOCOL_v8.md). Usage: python analysis/analyze_v8.py {pilot|final|v7rep}
Per slot of each fork job (start = fork step tf, end = 18k), on the v7 common probe (16,384 inputs, rng 424242):
  dA       change in normalized localization (exact f(m), adaptive represented set); dA_fix with the set frozen
  ds4      change in normalized fourth-power score
  pair     ||Y_arm - Y_adam||_F / ||Y_tf||_F at 18k, against the adam arm of the same fork
  loss, nfunc   probe loss and functional coverage at 18k; nfunc0 at the fork
  tshare   applied tangent share of the squared path, sum||T||^2/sum||step||^2 (and its square root)
  gram_proc, out_proc   largest one-step relative Gram / output discrepancy of the finite edit vs its proposal
  repro    max |W_adam(fork job) - W(uninterrupted run)| at 18k (bit-for-bit check; tf > 0 only)
Lineage = independent unit (one fork per lineage and tf). Paired bootstrap over lineages (10,000)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy import stats
from analysis.analyze_v7 import CONF, rep_of, A_of, s4_of, fwd, probe, boot

SESOI = {'C2': 0.05, 'C6': 0.05, 'C1': 0.01}


def rows_of(p, base_dir):
    Z = np.load(p)
    cid, s, tf = str(Z['cid']), int(Z['seed']), int(Z['tf'])
    n, m, S, _ = CONF[cid]
    X = probe(n, S)
    arms = [str(a) for a in Z['arm']]
    W, B = Z['W'].astype(np.float64), Z['b'].astype(np.float64)
    ka = arms.index('adam')
    Y0 = fwd(W[0, ka], B[0, ka], X)
    Ya = fwd(W[-1, ka], B[-1, ka], X)
    rep0 = rep_of(W[0, ka])
    I = (CONF[cid][3] ** np.arange(n))[:, None]
    repro = np.nan
    bp = f'{base_dir}/{cid}__Dbase__s{s}.npz'
    if tf and os.path.exists(bp):
        Bz = np.load(bp)
        it = list(Bz['t']).index(18000)
        repro = float(np.abs(Bz['W'][it, 0].astype(np.float64) - W[-1, ka]).max())
    out = []
    for k, a in enumerate(arms):
        W0, W1 = W[0, k], W[-1, k]
        Y1 = fwd(W1, B[-1, k], X)
        tsq, lsq = float(Z['acc_tsq'][-1, k]), float(Z['acc_lensq'][-1, k])
        out.append(dict(cid=cid, seed=s, tf=tf, arm=a, A0=A_of(W0, m), A1=A_of(W1, m),
                        dA=A_of(W1, m) - A_of(W0, m), dA_fix=A_of(W1, m, rep0) - A_of(W0, m, rep0),
                        ds4=s4_of(W1, m) - s4_of(W0, m),
                        pair=float(np.linalg.norm(Y1 - Ya) / np.linalg.norm(Y0)),
                        drift=float(np.linalg.norm(Y1 - Y0) / np.linalg.norm(Y0)),
                        loss=float((I * (Y1 - X) ** 2).sum(0).mean()),
                        nfunc=int(((np.abs(fwd(W1, B[-1, k], 0.7 * np.eye(n)).diagonal() - 0.7) < 0.35)).sum()),
                        nfunc0=int(((np.abs(fwd(W0, B[0, k], 0.7 * np.eye(n)).diagonal() - 0.7) < 0.35)).sum()),
                        tshare=tsq / max(lsq, 1e-300), tshare_root=np.sqrt(tsq / max(lsq, 1e-300)),
                        pathlen=float(Z['acc_len'][-1, k]),
                        gram_proc=float(Z['acc_gram_proc'][-1, k]) if 'acc_gram_proc' in Z.files else np.nan,
                        out_proc=float(Z['acc_out_proc'][-1, k]) if 'acc_out_proc' in Z.files else np.nan,
                        repro=repro if a == 'adam' else np.nan))
    return out


def contrast(df, cid, tf, a, b, col, rng):
    d = df[(df.cid == cid) & (df.tf == tf)].pivot(index='seed', columns='arm', values=col)
    if a not in d or b not in d:
        return None
    x = (d[a] - d[b]).dropna().values
    return boot(x, rng)


def main(phase):
    D = f'results/v8_{phase}'
    base_dir = {'pilot': 'results/v7_pilot', 'v7rep': 'results/v7_final'}.get(phase, D)
    rows = [r for p in sorted(glob.glob(f'{D}/*__F*__s*.npz')) for r in rows_of(p, base_dir)]
    df = pd.DataFrame(rows)
    df.to_csv(f'{D}/slots.csv', index=False)
    rng = np.random.default_rng(8)
    res = {}
    for cid in sorted(df.cid.unique()):
        for tf in sorted(df[df.cid == cid].tf.unique()):
            key = f'{cid}_tf{tf}'
            sub = df[(df.cid == cid) & (df.tf == tf)]
            res[key] = dict(means=sub.groupby('arm')[['dA', 'dA_fix', 'ds4', 'pair', 'drift', 'loss', 'nfunc',
                                                       'nfunc0', 'tshare', 'tshare_root', 'pathlen', 'gram_proc',
                                                       'out_proc', 'repro']].mean().round(5).to_dict('index'))
            for a in ['proc', 'rm', 'rm_u', 'rev', 'scalv', 'b1zero', 'sgdm']:
                c = contrast(df, cid, tf, 'adam', a, 'dA', rng)
                if c:
                    res[key][f'adam_minus_{a}'] = c
            for a in ['proc', 'rm']:
                d = sub.pivot(index='seed', columns='arm', values='pair')
                if a in d and 'adam_alt' in d:
                    res[key][f'pair_{a}_minus_alt'] = boot((d[a] - d['adam_alt']).values, rng)
    json.dump(res, open(f'{D}/analysis.json', 'w'), indent=1, default=float)
    return res


if __name__ == '__main__':
    r = main(sys.argv[1])
    for k, v in r.items():
        print(k)
        for a, mm in v['means'].items():
            print('  ', a, {x: mm[x] for x in ['dA', 'pair', 'nfunc', 'nfunc0', 'tshare', 'gram_proc', 'out_proc', 'repro']})
        for kk, c in v.items():
            if kk != 'means':
                print('  ', kk, round(c['mean'], 4), [round(z, 4) for z in c['ci95']], c['n_pos'], '/', c['n'])
