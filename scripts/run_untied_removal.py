"""Joint tangent removal in the untied model. Usage: python scripts/run_untied_removal.py {pilot|final|analyze_pilot|analyze_final} [workers]
pilot: seeds 9900-9901; final: seeds 9910-9925 (only after plans/PROTOCOL_v6b.md is committed).
Base: train_base (Adam 0.064, 6k steps, C2 shape n=40, m=20, S=0.99, imp 0.97, B=512), as in results/untied."""
import glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
PLAN = {'pilot': [9900, 9901], 'final': list(range(9910, 9926))}


def run(job):
    from src.tms import Cfg
    from src.untied import train_base
    from src.untied_removal import continue_removal
    torch.set_num_threads(1)
    if os.path.exists(job['out']):
        return
    cfg = Cfg(n=40, m=20, S=0.99, imp=0.97, B=512)
    t0 = time.time()
    base = train_base(cfg, [job['seed']])
    r = continue_removal(cfg, [job['seed']], base)
    np.savez_compressed(job['out'] + '.tmp.npz', t=np.array([s[0] for s in r['snaps']]),
                        E=np.stack([s[1][0].numpy() for s in r['snaps']]), D=np.stack([s[1][1].numpy() for s in r['snaps']]),
                        b=np.stack([s[1][2].numpy() for s in r['snaps']]), Zr=np.stack([s[2].numpy() for s in r['snaps']]),
                        arm=np.array(r['arm']), rot=np.array(r['rot']), seed=np.array(r['seed']), adam_slots=np.array(r['adam_slots']),
                        lenE=r['lenE'], lenD=r['lenD'], tan_share=r['tan_share'], resc=np.array(r['resc']), wall=time.time() - t0)
    os.replace(job['out'] + '.tmp.npz', job['out'])
    print(f"done {job['out']} {time.time() - t0:.0f}s", flush=True)


def A(X, f):
    nr = np.linalg.norm(X, axis=0); rep = nr > 0.5 * nr.max(); X2 = X ** 2
    return ((X2.max(0) / X2.sum(0))[rep].mean() - f) / (1 - f)


def analyze(phase):
    import pandas as pd
    from analysis.audit.geometry import f_exact
    f = f_exact(20)
    g = np.random.default_rng(424242)
    x = g.random((40, 16384)) * (g.random((40, 16384)) > 0.99)
    xt = np.random.default_rng(777).random((40, 16384)); xt = xt * (np.random.default_rng(778).random((40, 16384)) > 0.99)
    iw = 0.97 ** np.arange(40)
    rows = []
    for p in sorted(glob.glob(f'results/untied_rm_{phase}/s*.npz')):
        Z = np.load(p); arm = list(Z['arm']); rot = list(Z['rot'])
        T = len(Z['t']) - 1
        for k in range(len(arm)):
            E0, D0, b0 = [Z[q][0, k] for q in 'EDb']; E, D, b = [Z[q][T, k] for q in 'EDb']
            ka = [j for j in range(len(arm)) if arm[j] == 'adam' and rot[j] == rot[k]][0]
            Ea, Da, ba = [Z[q][T, ka] for q in 'EDb']
            y0 = np.maximum(D0 @ (E0 @ x) + b0, 0); y = np.maximum(D @ (E @ x) + b, 0); ya = np.maximum(Da @ (Ea @ x) + ba, 0)
            P0, P_, Pa = D0 @ E0, D @ E, Da @ Ea
            yt = np.maximum(D @ (E @ xt) + b, 0)
            sE, sD = np.linalg.svd(E, compute_uv=False), np.linalg.svd(D, compute_uv=False)
            r = dict(seed=int(Z['seed'][k]), arm=arm[k], copy=int(rot[k]),
                     dA_enc=A(E, f) - A(E0, f), dA_dec=A(D.T, f) - A(D0.T, f), A_enc0=A(E0, f), A_dec0=A(D0.T, f),
                     pair=float(np.linalg.norm(y - ya) / np.linalg.norm(y0)), pred=float(np.linalg.norm(y - y0) / np.linalg.norm(y0)),
                     prod=float(np.linalg.norm(P_ - P0) / np.linalg.norm(P0)), prod_pair=float(np.linalg.norm(P_ - Pa) / np.linalg.norm(P0)),
                     loss=float((iw * ((yt - xt) ** 2).mean(1)).sum()),
                     nfunc=int((np.maximum(np.diag(P_) + b.ravel(), 0) >= 0.5).sum()),
                     nE=float(np.linalg.norm(E)), nD=float(np.linalg.norm(D)), condE=float(sE[0] / sE[-1]), condD=float(sD[0] / sD[-1]),
                     lenE=float(Z['lenE'][k]), lenD=float(Z['lenD'][k]), tan_share=float(Z['tan_share'][k]),
                     resc_min=float(Z['resc'][k][0]), resc_mean=float(Z['resc'][k][1]), resc_max=float(Z['resc'][k][2]))
            if arm[k] == 'adam':
                j = list(Z['adam_slots']).index(k)
                Zr0, Zr = Z['Zr'][0, j], Z['Zr'][T, j]
                r['dA_enc_replay'] = A(Zr[:, :40], f) - A(Zr0[:, :40], f); r['dA_dec_replay'] = A(Zr[:, 40:], f) - A(Zr0[:, 40:], f)
                Er, Dr = Zr[:, :40], Zr[:, 40:].T
                r['replay_pair'] = float(np.linalg.norm(np.maximum(Dr @ (Er @ x) + b, 0) - y) / np.linalg.norm(y0))
            rows.append(r)
    d = pd.DataFrame(rows); os.makedirs(f'results/untied_rm_{phase}_analysis', exist_ok=True)
    d.to_csv(f'results/untied_rm_{phase}_analysis/copies.csv', index=False)
    s = d.groupby(['arm', 'seed']).mean(numeric_only=True).reset_index()
    s.to_csv(f'results/untied_rm_{phase}_analysis/seeds.csv', index=False)
    rng = np.random.default_rng(5)

    def ci(v):
        v = np.asarray(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        return dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v), n_pos=int((v > 0).sum()))
    out = {a: {k: ci(g2[k].values) for k in g2.columns if k not in ('arm', 'seed', 'copy') and g2[k].notna().all()} for a, g2 in s.groupby('arm')}
    ad = s[s.arm == 'adam'].set_index('seed')
    for a in s.arm.unique():
        if a == 'adam': continue
        o = s[s.arm == a].set_index('seed')
        out[f'adam_minus_{a}'] = {k: ci((ad[k] - o[k]).values) for k in ['dA_enc', 'dA_dec']}
    rm, alt = s[s.arm == 'tanrm_n'].set_index('seed'), s[s.arm == 'adam_alt'].set_index('seed')
    out['functional_F'] = ci((rm['pair'] - alt['pair']).values)
    out['product_F'] = ci((rm['prod_pair'] - alt['prod_pair']).values)
    json.dump(out, open(f'results/untied_rm_{phase}_analysis/summary.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    if phase.startswith('analyze'):
        o = analyze(phase.split('_')[1])
        for k, v in o.items():
            print(k, {kk: round(vv['mean'], 4) for kk, vv in v.items() if kk in ('dA_enc', 'dA_dec', 'pair', 'pred', 'prod', 'prod_pair', 'loss', 'nfunc', 'tan_share', 'lenE', 'lenD', 'dA_enc_replay', 'dA_dec_replay', 'replay_pair', 'mean')} if 'mean' not in v else round(v['mean'], 4))
        sys.exit()
    if phase == 'final':
        assert os.path.exists('plans/PROTOCOL_v6b.md')
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(f'results/untied_rm_{phase}', exist_ok=True)
    J = [dict(seed=s, out=f'results/untied_rm_{phase}/s{s}.npz') for s in PLAN[phase]]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('UNTIED RM DONE', phase, flush=True)
