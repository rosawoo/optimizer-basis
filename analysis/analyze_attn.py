"""Analysis of the attention value-space experiment (plans/PROTOCOL_v8attn.md).
Usage: python analysis/analyze_attn.py TAG     (reads results/attn_TAG/seed*.json; writes results/attn_TAG/summary.json,
per_seed.csv, per_head.csv and fig_attn.{pdf,png})
       python analysis/analyze_attn.py final   (final_s1 + final_s2 -> results/attn_final/: primary decisions with Holm,
summary.json, per-seed CSVs and the combined figure fig_attn_final.{pdf,png})"""
import glob, json, math, os, sys
import numpy as np

ARMS = ['adam', 'adam_ind', 'rm', 'rev', 'proc', 'scalv_n']
B_BOOT = 20000


def boot_ci(x, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float('nan')] * 2
    g = np.random.default_rng(seed)
    m = g.choice(x, (B_BOOT, len(x)), replace=True).mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def ttest1(x):
    from scipy import stats
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2 or x.std() == 0:
        return float('nan')
    return float(stats.ttest_1samp(x, 0, alternative='greater').pvalue)


def signtest(x):
    from scipy import stats
    x = np.asarray(x, float); x = x[np.isfinite(x) & (x != 0)]
    if len(x) == 0:
        return float('nan')
    return float(stats.binomtest(int((x > 0).sum()), len(x), 0.5, alternative='greater').pvalue)


def desc(x):
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    return dict(n=int(len(xf)), mean=float(xf.mean()) if len(xf) else float('nan'),
                sd=float(xf.std(ddof=1)) if len(xf) > 1 else float('nan'), ci95=boot_ci(xf),
                p_t_greater=ttest1(xf), p_sign_greater=signtest(xf), n_pos=int((xf > 0).sum()), values=[float(v) for v in x])


def head_mean(d, sel, key):
    v = [d[f'{l}.{h}'].get(key, np.nan) for (l, h) in sel]
    v = [np.nan if x is None else x for x in v]
    return float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else float('nan')


def load(tag):
    out = []
    for p in sorted(glob.glob(f'results/attn_{tag}/seed*.json')):
        out.append(json.load(open(p)))
    return out


def analyze(tag):
    R = load(tag)
    ok = [r for r in R if r.get('status') == 'ok']
    S = dict(tag=tag, seeds=[r['seed'] for r in R], ok=[r['seed'] for r in ok],
             not_learned=[r['seed'] for r in R if r.get('status') != 'ok'], forks={})
    rows, hrows = [], []
    for fk in ['late', 'early']:
        F = {}
        per = {k: [] for k in ['P1_adam_minus_rm', 'adam_minus_rev', 'adam_minus_proc', 'adam_minus_scalv_n',
                               'adam_minus_adam_ind', 'P2_K90_replay0_minus_adam', 'K90_replayF_minus_adam',
                               'K50_replay0_minus_adam', 'R1_adam_minus_replay0', 'K90_rm_minus_adam',
                               'K90sub_replay0_minus_adam', 'probe_adam_minus_rm',
                               'dloc_adam', 'dloc_rm', 'dloc_rev', 'dloc_proc', 'dloc_scalv_n', 'dloc_adam_ind',
                               'loc_replay0_end_minus_adam']}
        cover = []
        for r in ok:
            f = r['forks'][fk]
            sel = [tuple(x) for x in f['selected']]
            end, st = f['end'], f['start']['adam']
            if not sel:
                cover.append(dict(seed=r['seed'], n_sel=0))
                for k in per:
                    per[k].append(np.nan)
                continue
            L = {a: head_mean(end[a], sel, 'loc') for a in ARMS + ['replayF', 'replay0']}
            L0 = head_mean(st, sel, 'loc')
            K = lambda a, key: head_mean(end[a], sel, key)
            per['P1_adam_minus_rm'].append(L['adam'] - L['rm'])
            for a in ['rev', 'proc', 'scalv_n', 'adam_ind']:
                per[f'adam_minus_{a}'].append(L['adam'] - L[a])
            for a in ARMS:
                per[f'dloc_{a}'].append(L[a] - L0)
            per['loc_replay0_end_minus_adam'].append(L['replay0'] - L['adam'])
            # K statistics: heads where both models have a defined K
            def kdiff(a, b, key):
                v = []
                for (l, h) in sel:
                    x, y = end[a][f'{l}.{h}'].get(key), end[b][f'{l}.{h}'].get(key)
                    if x is not None and y is not None:
                        v.append(x - y)
                return float(np.mean(v)) if v else np.nan
            per['P2_K90_replay0_minus_adam'].append(kdiff('replay0', 'adam', 'K90'))
            per['K90_replayF_minus_adam'].append(kdiff('replayF', 'adam', 'K90'))
            per['K50_replay0_minus_adam'].append(kdiff('replay0', 'adam', 'K50'))
            per['R1_adam_minus_replay0'].append(kdiff('adam', 'replay0', 'R1'))
            per['K90_rm_minus_adam'].append(kdiff('rm', 'adam', 'K90'))
            per['K90sub_replay0_minus_adam'].append(kdiff('replay0', 'adam', 'K90_sub'))
            per['probe_adam_minus_rm'].append(K('adam', 'probe') - K('rm', 'probe'))
            last = f['snaps'][-1]
            row = dict(seed=r['seed'], fork=fk, t_fork=f['t'], n_sel=len(sel), sel=';'.join(f'{l}.{h}' for l, h in sel),
                       loc_fork=L0, **{f'loc_end_{a}': L[a] for a in L},
                       **{f'K90_{a}': K(a, 'K90') for a in ARMS + ['replay0', 'replayF']},
                       **{f'K90sub_{a}': K(a, 'K90_sub') for a in ARMS + ['replay0']},
                       **{f'R1_{a}': K(a, 'R1') for a in ARMS + ['replay0']},
                       **{f'full_ev_{a}': K(a, 'full_ev') for a in ARMS + ['replay0']},
                       **{f'probe_{a}': K(a, 'probe') for a in ARMS},
                       **{f'val_loss_{a}': last[a]['val_loss'] for a in ARMS},
                       **{f'val_acc_{a}': last[a]['val_acc'] for a in ARMS},
                       **{f'test_acc_{a}': last[a]['test_acc'] for a in ARMS},
                       **{f'dis_rel_{a}': last[a].get('dis_rel', 0.0) for a in ARMS},
                       **{f'dis_argmax_{a}': last[a].get('dis_argmax', 0.0) for a in ARMS},
                       **{f'rotshare_{a}': float(np.mean([last['rot_share'][a][l * r['cfg']['H'] + h] for l, h in sel])) for a in ARMS},
                       rotshare_adam_allheads=float(np.mean(last['rot_share']['adam'])),
                       replay_fid0=f['replay_fid']['replay0'], replay_fidF=f['replay_fid']['replayF'],
                       seconds=f['seconds'])
            rows.append(row)
            for (l, h) in [(l, h) for l in range(r['cfg']['L']) for h in range(r['cfg']['H'])]:
                for a in ARMS + ['replay0', 'replayF']:
                    d = end[a][f'{l}.{h}']
                    hrows.append(dict(seed=r['seed'], fork=fk, head=f'{l}.{h}', selected=(l, h) in sel, arm=a,
                                      loc=d['loc'], probe=d['probe'], full_cal=d['full_cal'], full_ev=d['full_ev'],
                                      K50=d.get('K50'), K90=d.get('K90'), R1=d.get('R1'), K90_sub=d.get('K90_sub'),
                                      loc_fork=st[f'{l}.{h}']['loc'], full_cal_fork=st[f'{l}.{h}']['full_cal']))
        F = {k: desc(v) for k, v in per.items()}
        S['forks'][fk] = F
    S['rows'] = rows
    return S, rows, hrows, ok


def figure(tag, ok, S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 15, 'axes.labelsize': 14, 'legend.fontsize': 11})
    col = dict(adam='#1f4e9c', adam_ind='#7fa6e0', rm='#d1495b', rev='#edae49', proc='#8a5a9e', scalv_n='#2e933c',
               replay0='#444444')
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    # (a) localization trajectory, late fork, selected heads, all seeds
    a = ax[0, 0]
    for arm in ['adam', 'adam_ind', 'rm', 'rev', 'proc', 'scalv_n', 'replay0']:
        allx = []
        for r in ok:
            f = r['forks']['late']; sel = [tuple(x) for x in f['selected']]
            if not sel:
                continue
            ts = np.array([s['t'] - f['t'] for s in f['snaps']])
            y = np.array([np.mean([s[arm]['loc'][l][h] for l, h in sel]) for s in f['snaps']])
            a.plot(ts, y, color=col[arm], alpha=0.25, lw=1)
            allx.append((ts, y))
        if allx:
            n = min(len(t) for t, _ in allx)
            a.plot(allx[0][0][:n], np.mean([y[:n] for _, y in allx], 0), color=col[arm], lw=3,
                   ls='--' if arm == 'replay0' else '-', label=arm)
    a.set_xlabel('steps after late fork'); a.set_ylabel('normalized localization (selected heads)')
    a.set_title('(a) value-space localization, late fork'); a.legend(ncol=2)
    # (b) per-seed paired contrasts at the end (both forks)
    a = ax[0, 1]
    keys = ['P1_adam_minus_rm', 'adam_minus_rev', 'adam_minus_proc', 'adam_minus_scalv_n', 'adam_minus_adam_ind']
    labs = ['Adam - removal', 'Adam - reversal', 'Adam - Procrustes', 'Adam - scalar-v', 'Adam - indep. stream']
    for j, fk in enumerate(['late', 'early']):
        for i, k in enumerate(keys):
            v = np.array(S['forks'][fk][k]['values']); xs = i + (j - 0.5) * 0.35
            a.scatter(np.full(len(v), xs) + np.random.default_rng(i).uniform(-0.05, 0.05, len(v)), v,
                      color='k' if fk == 'late' else 'gray', s=25, zorder=3)
            ci = S['forks'][fk][k]['ci95']; m = S['forks'][fk][k]['mean']
            a.errorbar([xs], [m], yerr=[[m - ci[0]], [ci[1] - m]], fmt='s', color='C3' if fk == 'late' else 'C1',
                       ms=9, capsize=5, zorder=4, label=f'{fk} fork mean, 95% CI' if i == 0 else None)
    a.axhline(0, color='k', lw=0.8)
    a.set_xticks(range(len(keys))); a.set_xticklabels(labs, rotation=25, ha='right')
    a.set_ylabel('end localization difference'); a.set_title('(b) paired contrasts per seed'); a.legend()
    # (c) patching curves at the end (late fork), mean over seeds and selected heads
    a = ax[1, 0]
    for arm, ls, key in [('adam', '-', 'curve'), ('replay0', '--', 'curve'), ('rm', '-', 'curve'),
                         ('adam', ':', 'curve_sub')]:
        cs = []
        for r in ok:
            f = r['forks']['late']
            for l, h in [tuple(x) for x in f['selected']]:
                d = f['end'][arm][f'{l}.{h}']
                if key in d:
                    cs.append(d[key])
        if cs:
            c = np.mean(cs, 0)
            lab = {'curve': f'{arm}: coordinates', 'curve_sub': f'{arm}: transported subspace'}[key]
            a.plot(np.arange(1, len(c) + 1), c, ls=ls, lw=3, color=col[arm] if key == 'curve' else 'k', label=lab)
    a.axhline(0.9, color='gray', lw=0.8)
    a.set_xlabel('k patched dimensions'); a.set_ylabel('recovery / full-head recovery')
    a.set_title('(c) activation patching (held-out pairs)'); a.legend()
    # (d) function change vs independent stream
    a = ax[1, 1]
    rows = [r for r in S['rows'] if r['fork'] == 'late']
    for i, arm in enumerate(['adam_ind', 'rm', 'rev', 'proc', 'scalv_n']):
        v = [r[f'dis_rel_{arm}'] for r in rows]
        a.scatter(np.full(len(v), i), v, color=col[arm], s=40)
        a.scatter([i], [np.mean(v)], marker='_', s=600, color='k')
    a.set_xticks(range(5)); a.set_xticklabels(['indep. stream', 'removal', 'reversal', 'Procrustes', 'scalar-v'], rotation=25, ha='right')
    a.set_ylabel('relative logit difference to Adam (end)'); a.set_title('(d) function change, late fork')
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(f'results/attn_{tag}/fig_attn.{ext}', dpi=150)


def decide(d, sesoi):
    lo, hi = d['ci95']
    if lo > sesoi and d.get('p_holm', d['p_t_greater']) < 0.05:
        return 'supported'
    if lo > -sesoi and hi < sesoi:
        return 'absent at the resolution of interest'
    return 'inconclusive'


def final():
    import csv
    os.makedirs('results/attn_final', exist_ok=True)
    out = dict(settings={})
    oks = {}
    for st in ['s1', 's2']:
        tag = f'final_{st}'
        if not glob.glob(f'results/attn_{tag}/seed*.json'):
            continue
        S, rows, hrows, ok = analyze(tag)
        oks[st] = (S, ok)
        for name, rr in [(f'per_seed_{st}.csv', rows), (f'per_head_{st}.csv', hrows)]:
            if rr:
                with open(f'results/attn_final/{name}', 'w', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)
        out['settings'][st] = {k: v for k, v in S.items() if k != 'rows'}
    # primary decisions (s1, late fork; Holm over P1 and P2)
    if 's1' in out['settings']:
        F = out['settings']['s1']['forks']['late']
        P = [('P1_adam_minus_rm', 0.05), ('P2_K90_replay0_minus_adam', 1.0)]
        ps = [F[k]['p_t_greater'] for k, _ in P]
        order = np.argsort([p if np.isfinite(p) else 1.0 for p in ps])
        holm, run = {}, 0.0
        for i, j in enumerate(order):
            p = ps[j] if np.isfinite(ps[j]) else 1.0
            run = max(run, min(1.0, (len(P) - i) * p)); holm[P[j][0]] = run
        out['primary'] = {}
        for k, ses in P:
            d = dict(F[k]); d['p_holm'] = holm[k]; d['sesoi'] = ses; d['decision'] = decide(d, ses)
            out['primary'][k] = {kk: vv for kk, vv in d.items()}
        out['secondary_decisions'] = {f'{st}.{fk}.{k}': decide(out['settings'][st]['forks'][fk][k], ses)
                                      for st in out['settings'] for fk in ['late', 'early'] for k, ses in P}
    json.dump(out, open('results/attn_final/summary.json', 'w'), indent=1)
    for k, v in out.get('primary', {}).items():
        print(f"PRIMARY {k}: mean {v['mean']:+.5f} CI [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] p_t {v['p_t_greater']:.3f} "
              f"Holm {v['p_holm']:.3f} n {v['n']} -> {v['decision']}")
    for k, v in out.get('secondary_decisions', {}).items():
        print('  secondary', k, v)
    if oks:
        figure_final(oks)
    return out


def figure_final(oks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 15, 'axes.labelsize': 14, 'legend.fontsize': 11,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12})
    col = dict(adam='#1f4e9c', adam_ind='#7fa6e0', rm='#d1495b', rev='#edae49', proc='#8a5a9e', scalv_n='#2e933c',
               replay0='#444444')
    lab = dict(adam='Adam', adam_ind='Adam, indep. stream', rm='removal', rev='reversal', proc='Procrustes',
               scalv_n='scalar-v Adam', replay0='aligned replay (offline)')
    fig, ax = plt.subplots(2, 3, figsize=(21, 12))
    S1, ok1 = oks['s1']
    # (a) trajectories s1, early fork (most movement), selected heads
    for j, fk in enumerate(['early', 'late']):
        a = ax[0, j]
        for arm in ['adam', 'adam_ind', 'rm', 'rev', 'proc', 'scalv_n', 'replay0']:
            ys = []
            for r in ok1:
                f = r['forks'][fk]; sel = [tuple(x) for x in f['selected']]
                if not sel:
                    continue
                ts = np.array([s['t'] for s in f['snaps']])
                y = np.array([np.mean([s[arm]['loc'][l][h] for l, h in sel]) for s in f['snaps']])
                a.plot(ts, y, color=col[arm], alpha=0.18, lw=1)
                ys.append(y)
            if ys:
                n = min(len(y) for y in ys)
                a.plot(ts[:n], np.mean([y[:n] for y in ys], 0), color=col[arm], lw=3,
                       ls='--' if arm == 'replay0' else '-', label=lab[arm])
        a.axhline(0, color='k', lw=0.8)
        a.set_ylim(-0.12, 0.12)
        a.set_xlabel('training step'); a.set_ylabel('normalized localization\n(selected heads; 0 = Haar)')
        a.set_title(f'({"ab"[j]}) s1, {fk} fork: value-space localization')
        if j == 0:
            a.legend(ncol=2, loc='upper right')
    # (c) paired contrasts per seed, both settings, late and early
    a = ax[0, 2]
    keys = ['P1_adam_minus_rm', 'adam_minus_rev', 'adam_minus_proc', 'adam_minus_scalv_n', 'adam_minus_adam_ind']
    labs = ['Adam - removal', 'Adam - reversal', 'Adam - Procrustes', 'Adam - scalar-v', 'Adam - indep.']
    combos = [(st, fk) for st in oks for fk in ['late', 'early']]
    mk = {('s1', 'late'): ('o', 'C3'), ('s1', 'early'): ('s', 'C1'), ('s2', 'late'): ('^', 'C0'), ('s2', 'early'): ('D', 'C2')}
    for c, (st, fk) in enumerate(combos):
        F = oks[st][0]['forks'][fk]
        for i, k in enumerate(keys):
            v = np.array(F[k]['values']); xs = i + (c - 1.5) * 0.18
            a.scatter(np.full(len(v), xs), v, marker=mk[(st, fk)][0], color=mk[(st, fk)][1], s=22, alpha=0.6)
            m, ci = F[k]['mean'], F[k]['ci95']
            a.errorbar([xs], [m], yerr=[[m - ci[0]], [ci[1] - m]], fmt=mk[(st, fk)][0], color='k', ms=7, capsize=4,
                       mfc=mk[(st, fk)][1], label=f'{st}, {fk} fork' if i == 0 else None)
    a.axhspan(-0.05, 0.05, color='gray', alpha=0.15, label='SESOI +-0.05')
    a.axhline(0, color='k', lw=0.8)
    a.set_xticks(range(len(keys))); a.set_xticklabels(labs, rotation=25, ha='right')
    a.set_ylabel('localization difference at step 4000'); a.set_title('(c) paired contrasts, every seed'); a.legend(fontsize=10)
    # (d) patching curves s1 at step 4000
    a = ax[1, 0]
    for arm, ls, key, cc in [('adam', '-', 'curve', col['adam']), ('replay0', '--', 'curve', col['replay0']),
                             ('rm', ':', 'curve', col['rm']), ('adam', '-.', 'curve_sub', 'k')]:
        cs = []
        for r in ok1:
            f = r['forks']['late']
            for l, h in [tuple(x) for x in f['selected']]:
                d = f['end'][arm][f'{l}.{h}']
                if key in d:
                    cs.append(d[key])
        if cs:
            cs = np.array(cs); c = cs.mean(0)
            a.plot(np.arange(1, len(c) + 1), c, ls=ls, lw=3, color=cc,
                   label=f'{lab[arm]}: ' + ('coordinates (greedy)' if key == 'curve' else 'transported subspace'))
    a.axhline(0.9, color='gray', lw=0.8); a.axhline(0.5, color='gray', lw=0.8)
    a.set_xlabel('k patched dimensions of the head value space'); a.set_ylabel('recovery / full-head recovery')
    a.set_title('(d) s1 activation patching at step 4000 (held-out pairs)'); a.legend(fontsize=10)
    # (e) function change relative to Adam
    a = ax[1, 1]
    arms = ['adam_ind', 'rm', 'rev', 'proc', 'scalv_n']
    for c, (st, fk) in enumerate(combos):
        rows = [r for r in oks[st][0]['rows'] if r['fork'] == fk]
        for i, arm in enumerate(arms):
            v = np.array([r[f'dis_rel_{arm}'] for r in rows])
            a.scatter(np.full(len(v), i + (c - 1.5) * 0.18), np.maximum(v, 1e-7), marker=mk[(st, fk)][0],
                      color=mk[(st, fk)][1], s=30, label=f'{st}, {fk} fork' if i == 0 else None)
    a.set_yscale('log')
    a.set_xticks(range(len(arms))); a.set_xticklabels([lab[x] for x in arms], rotation=25, ha='right')
    a.set_ylabel('relative L2 logit difference to Adam (step 4000)'); a.set_title('(e) function change vs Adam'); a.legend(fontsize=10)
    # (f) rotation share per head
    a = ax[1, 2]
    for c, st in enumerate(oks):
        ok = oks[st][1]
        for fk, m in [('late', 'o'), ('early', 's')]:
            vals_sel, vals_un = [], []
            for r in ok:
                f = r['forks'][fk]; last = f['snaps'][-1]; H = r['cfg']['H']
                sel = [tuple(x) for x in f['selected']]
                for i, v in enumerate(last['rot_share']['adam']):
                    (vals_sel if (i // H, i % H) in sel else vals_un).append(v)
            x0 = c * 2 + (0 if fk == 'late' else 1)
            a.scatter(np.full(len(vals_un), x0 - 0.12), vals_un, marker=m, color='gray', s=18, alpha=0.6,
                      label='other heads' if (c, fk) == (0, 'late') else None)
            a.scatter(np.full(len(vals_sel), x0 + 0.12), vals_sel, marker=m, color='C3', s=24,
                      label='selected heads' if (c, fk) == (0, 'late') else None)
    a.set_xticks(range(2 * len(oks))); a.set_xticklabels([f'{st}\n{fk}' for st in oks for fk in ['late', 'early']])
    a.set_ylabel('rotation share  sum||T||^2 / sum||dB||^2'); a.set_title('(f) tangent share of Adam\'s head-block steps')
    a.legend(fontsize=10)
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(f'results/attn_final/fig_attn_final.{ext}', dpi=130)


if __name__ == '__main__':
    tag = sys.argv[1]
    if tag == 'final':
        final(); sys.exit(0)
    S, rows, hrows, ok = analyze(tag)
    import csv
    for name, rr in [('per_seed.csv', rows), ('per_head.csv', hrows)]:
        if rr:
            with open(f'results/attn_{tag}/{name}', 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)
    json.dump({k: v for k, v in S.items() if k != 'rows'}, open(f'results/attn_{tag}/summary.json', 'w'), indent=1)
    for fk in S['forks']:
        print(f'== {fk} fork')
        for k, v in S['forks'][fk].items():
            print(f"  {k:32s} n={v['n']:2d} mean={v['mean']:+.4f} sd={v['sd']:.4f} CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
                  f"p_t={v['p_t_greater']:.4f} pos={v['n_pos']}")
    if ok:
        figure(tag, ok, S)
