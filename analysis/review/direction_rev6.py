"""Rev6 directional reanalysis (exploratory on the v5 checkpoints; confirmatory only under plans/PROTOCOL_v6.md).
Usage: python analysis/review/direction_rev6.py {pilot|v5seeds|confirm}
Inputs: results/rev6_dir_{phase}/*.npz (src/direction_rev6.py). Outputs: results/rev6_dir_{phase}_analysis/.

Every predictor is an orbit tangent Omega W at the snapshot state W0 (bias frozen), in the Frobenius metric on W, with
the sign that the hypothesis predicts for Adam's motion:
  L     ascent of hard FL (fixed represented set)             geometry only
  L4    ascent of s4 = mean_i sum_j u_ji^4                     geometry only (unweighted fourth power)
  SM    ascent of smooth max mean_i (1/tau) log sum_j exp(tau u_ji^2), tau fixed on pilot checkpoints
  V     recent rotational velocity (sum of Omega_t over the WIN updates before the snapshot) W0      history
  P     descent of Phi_GN = sum_ij sqrt(diag(B^GN_i)_j)                          (v5 primary; curvature)
  Pex   descent of Phi with exact blocks, clipped at 0 (derivative 0 on clipped entries), v5 sensitivity
  Pexf  descent of Phi with exact blocks floored at 1e-3 * max diagonal (derivative 0 below the floor)
  F     descent of the fitted axial proxy sum_ij sqrt(a_i + c_i u_ji^2), (a_i, c_i) least squares on B^GN_i  curvature-informed
  W4    ascent of sum_i c_i^2 sum_j u_ji^4 (weighted fourth power; the sum-of-squares identity's weights)  curvature-informed
Target: T_win = (sum_t Omega_t) W0 over the next WIN updates (v5's statistic); also (R_prod - I) W0 and (R_proc - I) W0.
Unit: checkpoint (mean over 2 Haar starts x 5 snapshots). Intervals: 10,000-resample checkpoint bootstrap (95%)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
from scipy.linalg import logm
from src.direction_v5 import blocks, probe, phi, grad_phi, grad_fl, grad_s4, tangent_of, rep_of, fl, s4
CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
TAU_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]
FLOOR_REL = 1e-3


def unit_cols(W, rep):
    return W[:, rep] / np.linalg.norm(W[:, rep], axis=0)


def skew(G):
    return 0.5 * (G - G.T)


def grad_sm(W, rep, tau):
    U = unit_cols(W, rep)
    Z = tau * U ** 2
    p = np.exp(Z - Z.max(0)); p /= p.sum(0)
    return skew(2 * (p * U) @ U.T / U.shape[1])


def fit_axial(Bs, W, rep):
    """B_i ~ a_i I + c_i u_i u_i^T (least squares in Frobenius norm); returns a, c, relative residual per column."""
    m = W.shape[0]
    U = W / np.linalg.norm(W, axis=0).clip(1e-300)
    trB = np.einsum('ijj->i', Bs)
    uBu = np.einsum('ji,ijk,ki->i', U, Bs, U)
    # normal equations: [m 1; 1 1] [a c]^T = [trB uBu]^T
    a = (trB - uBu) / (m - 1)
    c = uBu - a
    fit = a[:, None, None] * np.eye(m)[None] + c[:, None, None] * np.einsum('ji,ki->ijk', U, U)
    res = np.linalg.norm(Bs - fit, axis=(1, 2)) / np.linalg.norm(Bs, axis=(1, 2)).clip(1e-300)
    return a, c, res, U


def grad_fit(a, c, U, rep, floor):
    """Orbit gradient of sum_{i in rep} sum_j sqrt(max(a_i + c_i u_ji^2, floor)); rotating W rotates u_i."""
    Ur = U[:, rep]; ar, cr = a[rep], c[rep]
    d = ar[None, :] + cr[None, :] * Ur ** 2
    w = np.where(d > floor, cr[None, :] / np.sqrt(np.maximum(d, floor)), 0.0)
    return skew((w * Ur) @ Ur.T)            # d/dOmega of sum sqrt(d): (c u_j / sqrt d) * (Omega u)_j


def grad_w4(c, U, rep):
    Ur = U[:, rep]; w = c[rep] ** 2
    return skew(4 * (w[None, :] * Ur ** 3) @ Ur.T)


def grad_phi_floor(Bs, floor):
    d = np.einsum('ijj->ij', Bs)
    s = np.where(d > floor, 1.0 / np.sqrt(np.maximum(d, floor)), 0.0)
    return skew(np.einsum('ij,ilj->jl', s, Bs))


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a * b).sum() / (na * nb)) if na > 1e-12 and nb > 1e-12 else float('nan')


def proj_off(v, basis):
    Q, _ = np.linalg.qr(np.stack([x.ravel() for x in basis], 1))
    r = v.ravel() - Q @ (Q.T @ v.ravel())
    return r.reshape(v.shape)


def windows(phase, tau=None):
    """Yields one dict per (checkpoint, start, snapshot) with all predictor tangents and the targets."""
    for f in sorted(glob.glob(f'results/rev6_dir_{phase}/*.npz')):
        cid, seed = os.path.basename(f)[:-4].split('__s')
        n, m, S, imp = CONF[cid]
        X = probe(n, S)
        z = np.load(f)
        slots = list(z['slots'])
        for i, t in enumerate(z['snaps']):
            for k, arm in enumerate(slots):
                W0 = z['W0'][i, k]; Tw = z['Om_sum'][i, k] @ W0
                if arm != 'adam':
                    yield dict(cid=cid, seed=int(seed), start=k, t=int(t), arm=arm, nTwin=float(np.linalg.norm(Tw))); continue
                b0 = z['b0'][i, k].ravel()
                rep = rep_of(W0)
                Bex, Bgn, _ = blocks(W0, b0, X, imp)
                dg = np.einsum('ijj->ij', Bex)
                a, c, res, U = fit_axial(Bgn, W0, rep)
                fl_floor = FLOOR_REL * max(np.einsum('ijj->ij', Bgn).max(), 1e-300)
                G = dict(L=grad_fl(W0, rep), L4=grad_s4(W0, rep),
                         P=-grad_phi(Bgn), Pex=-grad_phi(Bex),
                         Pexf=-grad_phi_floor(Bex, FLOOR_REL * dg.max()),
                         F=-grad_fit(a, c, U, rep, fl_floor), W4=grad_w4(c, U, rep))
                for tt in (TAU_GRID if tau is None else [tau]):
                    G[f'SM{tt:g}'] = grad_sm(W0, rep, tt)
                D = {k_: tangent_of(W0, g)[0] for k_, g in G.items()}
                D['V'] = z['Om_past'][i, k] @ W0
                Rp, Rq = z['R_prod'][i, k], z['R_proc'][i, k]
                yield dict(cid=cid, seed=int(seed), start=k, t=int(t), arm=arm, W0=W0, rep=rep, D=D,
                           T_sum=Tw, T_prod=(Rp - np.eye(m)) @ W0, T_proc=(Rq - np.eye(m)) @ W0,
                           Om_sum=z['Om_sum'][i, k], R_prod=Rp, R_proc=Rq, Bgn=Bgn, W_end=z['W_end'][i, k], b0=b0, X=X, imp=imp,
                           fit_res=float(np.median(res[rep])), nneg_ex=int((dg < 0).sum()), negmass_ex=float(-dg[dg < 0].sum()))


def boot(x, nb=10000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    g = np.random.default_rng(seed)
    bs = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(x)),
                n_pos=int((x > 0).sum()))


def analyze(phase, tau, train_store=None):
    OUT = f'results/rev6_dir_{phase}_analysis'; os.makedirs(OUT, exist_ok=True)
    rows, scal = [], []
    store = []          # unit vectors for held-out prediction
    for w in windows(phase, tau):
        if w['arm'] != 'adam':
            scal.append(w); continue
        D, T = w['D'], w['T_sum']
        r = dict(cid=w['cid'], seed=w['seed'], start=w['start'], t=w['t'], fit_res=w['fit_res'],
                 nneg_ex=w['nneg_ex'], negmass_ex=w['negmass_ex'], nTwin=float(np.linalg.norm(T)))
        names = list(D)
        for k in names:
            r[f'cos_{k}'] = cos(T, D[k])
            r[f'cosprod_{k}'] = cos(w['T_prod'], D[k]); r[f'cosproc_{k}'] = cos(w['T_proc'], D[k])
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                r[f'pc_{a}_{b}'] = cos(D[a], D[b])
        geo = [D['L'], D['L4'], D[f'SM{tau:g}']]
        for tag, basis in [('geo', geo), ('geoV', geo + [D['V']])]:
            res = proj_off(D['P'], basis)
            r[f'Pres_frac_{tag}'] = float(np.linalg.norm(res) / np.linalg.norm(D['P']))
            r[f'Pres_cos_{tag}'] = cos(T, res)
        # finite rotations: generator of the ordered product, angular errors, Phi changes on frozen blocks
        Lg = np.real(logm(w['R_prod'])); Lg = skew(Lg)
        th = np.abs(np.angle(np.linalg.eigvals(w['R_prod']))).max()
        r['max_angle_prod'] = float(th)
        r['gen_relerr_sum_vs_prod'] = float(np.linalg.norm(Lg - w['Om_sum']) / max(np.linalg.norm(w['Om_sum']), 1e-300))
        r['cos_Tsum_Tprod'] = cos(T, w['T_prod']); r['cos_Tsum_Tproc'] = cos(T, w['T_proc'])
        r['relerr_Tprod_Tproc'] = float(np.linalg.norm(w['T_prod'] - w['T_proc']) / max(np.linalg.norm(w['T_prod']), 1e-300))
        ph0 = phi(w['Bgn'])[0]
        for tag, R in [('sum', None), ('prod', w['R_prod']), ('proc', w['R_proc'])]:
            if R is None:
                from src.direction_v5 import expm_skew
                R = expm_skew(w['Om_sum'])
            r[f'dphi_{tag}'] = phi(w['Bgn'], R)[0] - ph0
            r[f'dphi_{tag}_rev'] = phi(w['Bgn'], R.T)[0] - ph0
        Bend, Bgn_end, _ = blocks(w['W_end'], w['b0'], w['X'], w['imp'])
        r['dphi_traj'] = phi(Bgn_end)[0] - ph0               # actual change along the trajectory (bias frozen at b0)
        r['dFL_win'] = fl(w['W_end'], w['rep']) - fl(w['W0'], w['rep'])
        rows.append(r)
        store.append(dict(cid=w['cid'], seed=w['seed'], T=T / max(np.linalg.norm(T), 1e-300),
                          X={k: D[k] / max(np.linalg.norm(D[k]), 1e-300) for k in ['L', 'L4', f'SM{tau:g}', 'V', 'P', 'F', 'W4']}))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/windows.csv', index=False)
    ck = df.groupby(['cid', 'seed']).mean(numeric_only=True).reset_index()
    ck.to_csv(f'{OUT}/checkpoints.csv', index=False)
    summ = {}
    preds = ['L', 'L4', f'SM{tau:g}', 'V', 'P', 'Pex', 'Pexf', 'F', 'W4']
    for cid in ['C2', 'C6', 'C1']:
        c = ck[ck.cid == cid]; s = {}
        for p in preds:
            s[f'cos_{p}'] = boot(c[f'cos_{p}'])
            if p != 'P':
                s[f'P_minus_{p}'] = boot(c['cos_P'] - c[f'cos_{p}'])
            for tg in ('prod', 'proc'):
                s[f'cos{tg}_{p}'] = float(c[f'cos{tg}_{p}'].mean())
        for k in ['Pres_frac_geo', 'Pres_cos_geo', 'Pres_frac_geoV', 'Pres_cos_geoV', 'fit_res', 'max_angle_prod',
                  'gen_relerr_sum_vs_prod', 'cos_Tsum_Tprod', 'cos_Tsum_Tproc', 'relerr_Tprod_Tproc',
                  'dphi_sum', 'dphi_prod', 'dphi_proc', 'dphi_sum_rev', 'dphi_traj', 'nneg_ex']:
            s[k] = boot(c[k])
        s['pairwise'] = {k: float(c[k].mean()) for k in c.columns if k.startswith('pc_')}
        s['excluding_7312'] = {k: boot(c[c.seed != 7312][f'cos_{k}']) for k in ['P', 'L4', 'L']} if cid == 'C6' else None
        s['ordering'] = {tg: sorted(preds, key=lambda p: -c[f'{"cos" if tg == "sum" else "cos" + tg}_{p}'].mean())
                         for tg in ('sum', 'prod', 'proc')}
        s['heldout'] = heldout([x for x in store if x['cid'] == cid], tau)
        if train_store is not None:
            s['transfer'] = transfer(train_store[cid], [x for x in store if x['cid'] == cid], tau)
        summ[cid] = s
    summ['scalar_max_nTwin'] = float(max(w['nTwin'] for w in scal)) if scal else None
    summ['tau'] = tau
    json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
    import pickle
    pickle.dump({cid: [x for x in store if x['cid'] == cid] for cid in ['C2', 'C6', 'C1']}, open(f'{OUT}/store.pkl', 'wb'))
    return summ


MODELS = lambda tau: {'geoV': ['L', 'L4', f'SM{tau:g}', 'V'], 'geoV+P': ['L', 'L4', f'SM{tau:g}', 'V', 'P']}


def transfer(train, test, tau):
    """Fit coefficients on every training window, score each test checkpoint (protocol v6 primary)."""
    res = {}
    for mname, fs in MODELS(tau).items():
        A = np.concatenate([np.stack([x['X'][f].ravel() for f in fs], 1) for x in train])
        y = np.concatenate([x['T'].ravel() for x in train])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        per = {}
        for x in test:
            per.setdefault(x['seed'], []).append(cos(sum(bb * x['X'][f] for bb, f in zip(beta, fs)), x['T']))
        res[mname] = dict(beta=[float(v) for v in beta], per={int(k): float(np.mean(v)) for k, v in per.items()})
    d = np.array([res['geoV+P']['per'][k] - res['geoV']['per'][k] for k in sorted(res['geoV']['per'])])
    res['diff'] = boot(d); res['diff_values'] = [float(v) for v in d]
    from scipy import stats
    res['diff_t'] = dict(t=float(stats.ttest_1samp(d, 0, alternative='greater').statistic),
                         p=float(stats.ttest_1samp(d, 0, alternative='greater').pvalue), sd=float(d.std(ddof=1)))
    return res


def heldout(store, tau):
    """Leave-one-checkpoint-out linear prediction of the unit target from unit predictors (all windows of a
    checkpoint in the same fold). Score: held-out cosine per window, averaged per checkpoint."""
    models = {'L4': ['L4'], 'P': ['P'], 'geo': ['L', 'L4', f'SM{tau:g}'], 'geoV': ['L', 'L4', f'SM{tau:g}', 'V'],
              'geoV+P': ['L', 'L4', f'SM{tau:g}', 'V', 'P'], 'geoV+F+W4': ['L', 'L4', f'SM{tau:g}', 'V', 'F', 'W4'],
              'geoV+P+F+W4': ['L', 'L4', f'SM{tau:g}', 'V', 'P', 'F', 'W4']}
    seeds = sorted(set(x['seed'] for x in store))
    out = {}
    per = {mname: [] for mname in models}
    for s in seeds:
        tr = [x for x in store if x['seed'] != s]; te = [x for x in store if x['seed'] == s]
        for mname, fs in models.items():
            A = np.concatenate([np.stack([x['X'][f].ravel() for f in fs], 1) for x in tr])
            y = np.concatenate([x['T'].ravel() for x in tr])
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            per[mname].append(np.mean([cos(sum(bb * x['X'][f] for bb, f in zip(beta, fs)), x['T']) for x in te]))
    for mname in models:
        out[mname] = boot(per[mname])
    out['per_checkpoint'] = {k: [float(v) for v in vals] for k, vals in per.items()}
    out['seeds'] = seeds
    out['geoV+P_minus_geoV'] = boot(np.array(per['geoV+P']) - np.array(per['geoV']))
    out['geoV+F+W4_minus_geoV'] = boot(np.array(per['geoV+F+W4']) - np.array(per['geoV']))
    out['P_minus_L4'] = boot(np.array(per['P']) - np.array(per['L4']))
    return out


def choose_tau():
    """Temperature of the smooth max: the grid value with the highest mean cosine with T_win on the pilot checkpoints."""
    sc = {t: [] for t in TAU_GRID}
    for w in windows('pilot'):
        if w['arm'] == 'adam':
            for t in TAU_GRID:
                sc[t].append(cos(w['T_sum'], w['D'][f'SM{t:g}']))
    m = {t: float(np.mean(v)) for t, v in sc.items()}
    json.dump(m, open('results/rev6_dir_pilot_tau.json', 'w'), indent=1)
    return max(m, key=m.get), m


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'pilot':
        print(choose_tau())
    else:
        tau = max(json.load(open('results/rev6_dir_pilot_tau.json')).items(), key=lambda kv: kv[1])[0]
        train = None
        if phase == 'confirm':
            import pickle
            train = pickle.load(open('results/rev6_dir_v5seeds_analysis/store.pkl', 'rb'))
        s = analyze(phase, float(tau), train)
        for cid in ['C2', 'C6', 'C1']:
            print(cid, {k: round(v['mean'], 3) for k, v in s[cid].items() if isinstance(v, dict) and 'mean' in v})
            print('  heldout', {k: (round(v['mean'], 3), round(v['lo'], 3), round(v['hi'], 3)) for k, v in s[cid]['heldout'].items() if isinstance(v, dict) and 'mean' in v})
