"""Figures for the revised manuscript. Usage: python analysis/figs_revised.py [names...]
Representative runs are chosen by a fixed rule: within a cell, the seed whose Ã is the lower
median (sorted index (n-1)//2)."""
import json, os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import rep_norm

OUT = 'paper/figs'
BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#8c8c8c'
TXT = '#191919'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#666666', 'axes.labelcolor': TXT,
                     'text.color': TXT, 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
CMAP = 'RdBu_r'


def median_seed(g, col='At'):
    g = g.sort_values(col)
    return g.iloc[(len(g) - 1) // 2]


def order_features(W):
    """Order features by dominant neuron, then sign (for display only)."""
    dom = np.argmax(W ** 2, 0)
    sg = np.sign(W[dom, np.arange(W.shape[1])])
    return np.lexsort((-sg, dom))


def heat(ax, M, title, sym=True, vmax=None):
    v = vmax or np.abs(M).max()
    im = ax.imshow(M, cmap=CMAP, norm=TwoSlopeNorm(0, -v, v), aspect='auto', interpolation='nearest')
    ax.set_title(title, loc='left')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color('#bbbbbb')
    return im


def gram(W):
    nr = np.linalg.norm(W, axis=0)
    return (W.T @ W) / np.outer(nr, nr)


def load_W(job, seed, lr):
    Z = np.load(f'results/confirm/{job}__W.npz')
    k = [i for i in range(len(Z['seed'])) if Z['seed'][i] == seed and abs(Z['lr'][i] - lr) < 1e-12][0]
    return Z['W'][k].astype(float), Z['b'][k].astype(float)


def fig_c2_scatter():
    d = pd.read_csv('results/audit/confirm_runs.csv')
    c = d[(d.cid == 'C2') & (d.arm.isin(['adam', 'adam_rotH']))]
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.5), sharey=True)
    for ax, arm, ttl in [(axs[0], 'adam', 'C2, Adam (all 108 runs)'), (axs[1], 'adam_rotH', 'C2, rotated-frame Adam (12 runs)')]:
        g = c[c.arm == arm]
        sc = ax.scatter(g.loss_common, g.At, c=g.nfunc, cmap='viridis_r', vmin=32, vmax=40, s=26,
                        edgecolors=np.where(g.excluded, '#d03030', 'white'), linewidths=np.where(g.excluded, 1.2, 0.4))
        ax.set_xscale('log')
        ax.set_xlabel('loss on common probe set')
        ax.set_title(ttl, loc='left')
        ax.axhline(0, color=GREY, lw=0.8, zorder=0)
        if arm == 'adam':
            thr = 3 * d[(d.cid == 'C2') & (d.arm == 'adam') & (d.lr == 0.004) & (d['T'] == 24000)].loss_logged.median()
    axs[0].set_ylabel('normalized alignment $\\tilde A$')
    cb = fig.colorbar(sc, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label('functionally represented\nfeatures (of 40)')
    axs[0].text(0.98, 0.04, 'red ring: excluded by the\npreregistered 3$\\times$-median rule', transform=axs[0].transAxes,
                va='bottom', ha='right', fontsize=7.5, color='#d03030')
    fig.savefig(f'{OUT}/fig_c2_scatter.pdf'); fig.savefig(f'{OUT}/fig_c2_scatter.png', dpi=200)


def fig_geometry():
    d = pd.read_csv('results/audit/confirm_runs.csv')
    A = d[(d.arm == 'adam') & (d.B == 512)]
    panels = [('C1', 0.004, 1500), ('C1', 0.064, 24000), ('C6', 0.004, 1500), ('C6', 0.064, 24000)]
    fig, axs = plt.subplots(2, 4, figsize=(6.75, 3.6), gridspec_kw=dict(height_ratios=[1, 1.35], hspace=0.45))
    for j, (c, lr, T) in enumerate(panels):
        r = median_seed(A[(A.cid == c) & (A.lr == lr) & (A['T'] == T)])
        W, b = load_W(f'{c}__adam__T{T}', r.seed, lr)
        o = order_features(W)
        W = W[:, o] / np.abs(W).max()
        heat(axs[0, j], W, f'{c}: $\\eta$={lr}, T={T/1000:g}k\n$\\tilde A$={r.At:+.2f}', vmax=1)
        axs[0, j].set_xlabel(f'features ({W.shape[1]})', fontsize=7.5)
        if j == 0:
            axs[0, j].set_ylabel('neurons', fontsize=8)
        heat(axs[1, j], gram(W), f'antipodal pairs: {int(r.antipodal_pairs)}', vmax=1)
        axs[1, j].title.set_fontsize(8)
        axs[1, j].set_aspect('equal')
        if j == 0:
            axs[1, j].set_ylabel('cos(W$_{:,i}$, W$_{:,k}$)', fontsize=8)
    fig.savefig(f'{OUT}/fig_geometry.pdf'); fig.savefig(f'{OUT}/fig_geometry.png', dpi=200)




def _ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(1)
    b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)


def fig_opening():
    """Same function, different neurons: C2 checkpoint W*, a Haar copy QW*, predictions, and QW* after Adam."""
    from analysis.audit.geometry import at_exact, sample
    d = pd.read_csv('results/intervene_final/geometry.csv')
    e = 0.016
    g = d[(d.cid == 'C2') & (d.eta_c == e)]
    T = g.t.max()
    # representative seed: lower-median rise of the reset_H1 copy
    rs = g[(g.arm == 'reset_H1')].pivot_table(index='seed', columns='t', values='At')
    rise = (rs[T] - rs[0]).sort_values()
    seed = rise.index[(len(rise) - 1) // 2]
    Z = np.load(f'results/intervene_final/C2__s{seed - (seed - 7100) % 2}__eta{e:g}__snaps.npz')
    k0 = [i for i in range(len(Z['arm'])) if Z['seed'][i] == seed and Z['arm'][i] == 'reset_I'][0]
    k1 = [i for i in range(len(Z['arm'])) if Z['seed'][i] == seed and Z['arm'][i] == 'reset_H1'][0]
    W0, b0 = Z['W'][0, k0].astype(float), Z['b'][0, k0].astype(float)
    W1, b1 = Z['W'][0, k1].astype(float), Z['b'][0, k1].astype(float)
    W1T = Z['W'][-1, k1].astype(float)
    o = order_features(W0)
    x = sample(40, 0.99, 4000, np.random.default_rng(5))
    y0 = np.maximum(W0.T @ W0 @ x + b0, 0); y1 = np.maximum(W1.T @ W1 @ x + b1, 0)
    fig = plt.figure(figsize=(6.75, 2.15))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.78, 1], wspace=0.42)
    v = np.abs(W0).max()
    ax = fig.add_subplot(gs[0]); heat(ax, W0[:, o], f'(a) checkpoint W*\n$\\tilde A$={at_exact(W0):+.2f}', vmax=v)
    ax.set_ylabel('20 neurons'); ax.set_xlabel('40 features')
    ax = fig.add_subplot(gs[1]); heat(ax, W1[:, o], f'(b) Haar copy QW*\n$\\tilde A$={at_exact(W1):+.2f}', vmax=v)
    ax.set_xlabel('40 features')
    ax = fig.add_subplot(gs[2])
    m = (y0 > 1e-3) | (y1 > 1e-3)
    ax.scatter(y0[m], y1[m], s=3, color=BLUE, alpha=0.5, lw=0)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8)
    ax.set_title(f'(c) outputs agree\nmax diff {np.abs(y0 - y1).max():.0e}', loc='left')
    ax.set_xlabel('$\\hat x$ from W*'); ax.set_ylabel('$\\hat x$ from QW*')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    # (d): same feature order as (a), (b); neurons reordered for display by the mean position of the
    # features they dominate (a relabelling of rows, which does not change any localization score)
    b1T = Z['b'][-1, k1].astype(float)
    y1T = np.maximum(W1T.T @ W1T @ x + b1T, 0)
    D = W1T[:, o]
    dom = np.argmax(D ** 2, 0)
    pos = np.array([np.mean(np.where(dom == j)[0]) if (dom == j).any() else 1e9 for j in range(D.shape[0])])
    ax = fig.add_subplot(gs[3]); heat(ax, D[np.argsort(pos)],
        f'(d) (b) after 12k Adam steps\n$\\tilde A$={at_exact(W1T):+.2f}; outputs moved {np.linalg.norm(y1T - y1) / np.linalg.norm(y1):.0%}', vmax=v)
    ax.set_xlabel('40 features (order of a, b)')
    fig.savefig(f'{OUT}/fig_opening.pdf'); fig.savefig(f'{OUT}/fig_opening.png', dpi=200)
    print('opening seed', seed)


def fig_intervene():
    d = pd.read_csv('results/intervene_final/geometry.csv')
    fig, axs = plt.subplots(2, 4, figsize=(6.75, 3.5), gridspec_kw=dict(wspace=0.38, hspace=0.55))
    arms = [('reset_I', 'Adam, unrotated (restart)', BLUE, '-'), ('reset_H', 'Adam, 4 Haar copies', ORANGE, '-'),
            ('sgd_H1', 'SGD-m, Haar copy', AQUA, '-'), ('cont', 'Adam, no restart', GREY, ':')]
    for i, c in enumerate(['C1', 'C2']):
        for j, e in enumerate([0.004, 0.016, 0.064]):
            ax = axs[i, j]
            g = d[(d.cid == c) & (d.eta_c == e)].copy()
            g['armg'] = np.where(g.arm.str.startswith('reset_H'), 'reset_H', g.arm)
            for a, lab, col, ls in arms:
                h = g[g.armg == a].groupby(['seed', 't']).At.mean().reset_index()
                st = h.groupby('t').At.apply(lambda s: _ci(s.values)).apply(pd.Series)
                ax.plot(st.index / 1000, st[0], color=col, ls=ls, lw=1.6, label=lab)
                ax.fill_between(st.index / 1000, st[1], st[2], color=col, alpha=0.2, lw=0)
            ax.axhline(0, color='#bbbbbb', lw=0.7, zorder=0)
            ax.set_title(f'{c}, $\\eta_c$={e}' + ('$^\\ast$' if e == 0.016 else ''), loc='left')
            ax.set_ylim(-0.05, 1.0 if c == 'C2' else 0.17)
            if j == 0:
                ax.set_ylabel('$\\tilde A$')
            if i == 1:
                ax.set_xlabel('continuation step (k)')
        # geometry panel: raw change vs Procrustes residual of Haar copies, per eta
        ax = axs[i, 3]
        f = d[(d.cid == c) & (d.t == d.t.max())]
        xs = np.arange(3)
        for off, col, lab, sel, key in [(-0.25, ORANGE, 'raw $\\|W_T-W_0\\|$', 'reset_H', 'W_raw_rel'),
                                        (0.0, BLUE, 'Procrustes residual', 'reset_H', 'procrustes_rel'),
                                        (0.25, AQUA, 'Procrustes, SGD-m', 'sgd_H1', 'procrustes_rel')]:
            vals = [f[(f.eta_c == e) & (f.arm.str.startswith(sel))].groupby('seed')[key].mean().mean() for e in [0.004, 0.016, 0.064]]
            ax.bar(xs + off, vals, width=0.24, color=col, label=lab)
        ax.set_xticks(xs); ax.set_xticklabels(['.004', '.016', '.064'])
        ax.set_title(f'{c}: change / $\\|W_0\\|$', loc='left')
        if i == 1:
            ax.set_xlabel('$\\eta_c$')
    axs[0, 0].legend(loc='upper left', bbox_to_anchor=(0.0, 1.62), ncol=4, frameon=False, fontsize=7.5)
    axs[0, 3].legend(loc='upper left', frameon=False, fontsize=6.5)
    fig.savefig(f'{OUT}/fig_intervene.pdf'); fig.savefig(f'{OUT}/fig_intervene.png', dpi=200)


def fig_reversal():
    d = pd.read_csv('results/audit/confirm_runs.csv')
    A = d[(d.arm == 'adam') & (d.B == 512)]
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.35), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.3))
    ax = axs[0]
    order = ['C1', 'C3', 'C4', 'C5', 'C2', 'C6']
    lab = {'C1': 'C1\n40/10', 'C3': 'C3\n80/20', 'C4': 'C4\n40/10\nS=.95', 'C5': 'C5\n40/10\nunif.', 'C2': 'C2\n40/20', 'C6': 'C6\n40/20\nS=.95,unif.'}
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        for (lr, T, col, off, nm) in [(0.004, 1500, BLUE, -0.15, '$\\eta$=0.004, T=1.5k'), (0.064, 24000, ORANGE, 0.15, '$\\eta$=0.064, T=24k')]:
            g = A[(A.cid == c) & (A.lr == lr) & (A['T'] == T)]
            ax.scatter(i + off + rng.uniform(-0.05, 0.05, len(g)), g.At, s=9, color=col, alpha=0.45, lw=0,
                       marker='o')
            ex = g[g.excluded]
            if len(ex):
                ax.scatter(i + off + rng.uniform(-0.05, 0.05, len(ex)), ex.At, s=16, facecolors='none', edgecolors='#d03030', lw=0.8)
            m, lo, hi = _ci(g.At.values)
            ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], color=col, marker='_', ms=10, lw=1.6, capsize=0,
                        label=nm if i == 0 else None)
    ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.axvspan(3.5, 5.5, color='#f2f2f2', zorder=-1, lw=0)
    ax.text(1.5, 1.02, 'n/m = 4', ha='center', fontsize=8); ax.text(4.5, 1.02, 'n/m = 2', ha='center', fontsize=8)
    ax.set_xticks(range(6)); ax.set_xticklabels([lab[c] for c in order], fontsize=7)
    ax.set_ylabel('$\\tilde A$ (final)'); ax.set_ylim(-0.2, 1.08)
    ax.set_title('(a) sign reversal, Study 2 (12 seeds per cell)', loc='left')
    ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=7.5)
    ax = axs[1]
    w = json.load(open('results/width/analysis.json'))
    for ratio, col, mk in [(2.0, ORANGE, 'o'), (4.0, BLUE, 's')]:
        ks = sorted([k for k, v in w.items() if v['ratio'] == ratio and '|0.064|' in k], key=lambda k: w[k]['m'])
        ms = [w[k]['m'] for k in ks]
        ax.errorbar(ms, [w[k]['At'] for k in ks], yerr=np.array([[w[k]['At'] - w[k]['ci95'][0], w[k]['ci95'][1] - w[k]['At']] for k in ks]).T,
                    color=col, marker=mk, ms=5, lw=1.6, label=f'n/m = {ratio:g}')
    ax.set_xscale('log', base=2); ax.set_xticks([10, 20, 40]); ax.set_xticklabels(['10', '20', '40'])
    ax.set_xlabel('hidden width m'); ax.set_ylim(-0.2, 1.08); ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_title('(b) ratio vs width ($\\eta$=0.064, T=24k)', loc='left')
    ax.legend(frameon=False, loc='center right')
    fig.savefig(f'{OUT}/fig_reversal.pdf'); fig.savefig(f'{OUT}/fig_reversal.png', dpi=200)


def fig_noise():
    d = pd.read_csv('results/noise_final/runs.csv')
    recs = [json.loads(l) for f in sorted(glob.glob('results/noise_final/*.jsonl')) for l in open(f)]
    fu = None
    if os.path.exists('results/noise_followup/runs.csv'):
        fu = pd.read_csv('results/noise_followup/runs.csv')
    fig, axs = plt.subplots(1, 4, figsize=(6.75, 2.2), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1, 1.25, 1.25]))
    for j, c in enumerate(['C1', 'C2']):
        ax = axs[j]
        for lr, col in [(0.064, ORANGE), (0.004, BLUE)]:
            g = d[(d.cid == c) & (d.lr == lr) & d.arm.isin(['lam0', 'lam0.5', 'lam1'])]
            piv = g.pivot_table(index='seed', columns='arm', values='At')[['lam0', 'lam0.5', 'lam1']]
            for _, r in piv.iterrows():
                ax.plot([0, 0.5, 1], r.values, color=col, alpha=0.18, lw=0.7)
            st = [_ci(piv[a].values) for a in piv.columns]
            ax.errorbar([0, 0.5, 1], [x[0] for x in st], yerr=np.array([[x[0] - x[1], x[2] - x[0]] for x in st]).T,
                        color=col, marker='o', ms=4, lw=1.8, label=f'$\\eta$={lr}')
        ax.axhline(0, color=GREY, lw=0.8, zorder=0)
        ax.set_xticks([0, 0.5, 1]); ax.set_xlabel('noise scale $\\lambda$')
        ax.set_title(f'({"ab"[j]}) {c}', loc='left')
        if j == 0:
            ax.set_ylabel('$\\tilde A$ (final)'); ax.legend(frameon=False, fontsize=7, loc='upper left')
    ax = axs[2]
    arms = [('lam0', '$\\lambda$=0', BLUE, '-'), ('lam0.5', '$\\lambda$=0.5', AQUA, '-'), ('lam1', '$\\lambda$=1', ORANGE, '-'),
            ('branch_lam0', '$\\lambda$: 1$\\to$0 at 3k', BLUE, ':'), ('online', 'fresh data', GREY, '--')]
    for a, lab, col, ls in arms:
        rs = [r for r in recs if r['cid'] == 'C2' and r['lr'] == 0.064 and r['arm'] == a]
        t = np.array([x['t'] for x in rs[0]['logs']])
        Y = np.array([[x['At'] for x in r['logs']] for r in rs])
        ax.plot(t / 1000, Y.mean(0), color=col, ls=ls, lw=1.6, label=lab)
    ax.axvline(3, color='#cccccc', lw=0.7, zorder=0)
    ax.set_xlabel('step (k)'); ax.set_title('(c) C2, $\\eta$=0.064', loc='left')
    ax.set_ylim(-0.08, 0.95)
    ax.legend(frameon=False, fontsize=6.0, loc='upper left', ncol=2, columnspacing=0.6, handlelength=1.4)
    ax = axs[3]
    for c, mk in [('C1', 's'), ('C2', 'o')]:
        for a, col in [('lam0', BLUE), ('lam1', ORANGE)]:
            g = d[(d.cid == c) & (d.arm == a)]
            ax.scatter(g.upd_mean, g.At, s=8, color=col, marker=mk, alpha=0.5, lw=0)
            if fu is not None:
                h = fu[(fu.cid == c) & (fu.arm == a) & (fu.lr == 0.128)]
                ax.scatter(h.upd_mean, h.At, s=12, facecolors='none', edgecolors=col, marker=mk, lw=0.7)
    ax.set_xscale('log'); ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_xlabel('mean $\\|\\Delta W\\|$ per step'); ax.set_title('(d) alignment vs step size', loc='left')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker='o', ls='', label='$\\lambda$=0'),
                       Line2D([], [], color=ORANGE, marker='o', ls='', label='$\\lambda$=1'),
                       Line2D([], [], color=GREY, marker='o', mfc='none', ls='', label='$\\eta$=0.128 (expl.)')],
              frameon=False, fontsize=6.3, loc='upper left')
    fig.savefig(f'{OUT}/fig_noise.pdf'); fig.savefig(f'{OUT}/fig_noise.png', dpi=200)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or ['c2_scatter', 'geometry']
    for n in names:
        globals()[f'fig_{n}']()
        print('wrote', n)
