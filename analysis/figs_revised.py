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
    b1T = Z['b'][-1, k1].astype(float)
    y1T = np.maximum(W1T.T @ W1T @ x + b1T, 0)
    fig = plt.figure(figsize=(6.75, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.85, 1], wspace=0.45)
    v = np.abs(W0).max()
    T1 = dict(fontsize=10, loc='left', pad=4)

    def title(ax, head, sub):
        ax.set_title(head, **T1)
        ax.text(0, 1.005, sub, transform=ax.transAxes, fontsize=9, color='#444444', va='bottom')

    ax = fig.add_subplot(gs[0]); heat(ax, W0[:, o], '', vmax=v)
    ax.set_title('(a) Trained\n', **T1); ax.text(0, 1.01, f'alignment {at_exact(W0):+.2f}'.replace('-', '\u2212'), transform=ax.transAxes, fontsize=9, color='#444444', va='bottom')
    ax.set_ylabel('20 neurons'); ax.set_xlabel('40 features')
    ax = fig.add_subplot(gs[1]); heat(ax, W1[:, o], '', vmax=v)
    ax.set_title('(b) (a), rotated\n', **T1); ax.text(0, 1.01, f'alignment {at_exact(W1):+.2f}'.replace('-', '\u2212'), transform=ax.transAxes, fontsize=9, color='#444444', va='bottom')
    ax.set_xlabel('40 features')
    ax = fig.add_subplot(gs[2])
    m = (y0 > 1e-3) | (y1 > 1e-3)
    ax.scatter(y0[m], y1[m], s=3, color=BLUE, alpha=0.5, lw=0)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8)
    ax.set_title('(c) Outputs\n', **T1); ax.text(0, 1.01, 'identical', transform=ax.transAxes, fontsize=9, color='#444444', va='bottom')
    ax.set_xlabel('output of (a)'); ax.set_ylabel('output of (b)', labelpad=0)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    # (d): same feature order as (a), (b); neurons reordered for display by the mean position of the
    # features they dominate (a relabelling of rows, which does not change any localization score)
    D = W1T[:, o]
    dom = np.argmax(D ** 2, 0)
    pos = np.array([np.mean(np.where(dom == j)[0]) if (dom == j).any() else 1e9 for j in range(D.shape[0])])
    ax = fig.add_subplot(gs[3]); im = heat(ax, D[np.argsort(pos)], '', vmax=v)
    ax.set_title('(d) (b), trained more\n', **T1); ax.text(0, 1.01, f'alignment {at_exact(W1T):+.2f}'.replace('-', '\u2212'), transform=ax.transAxes, fontsize=9, color='#444444', va='bottom')
    ax.set_xlabel('40 features')
    cax = ax.inset_axes([1.05, 0.0, 0.05, 1.0]); cb = fig.colorbar(im, cax=cax, ticks=[-v, 0, v])
    cb.ax.set_yticklabels(['\u2212', '0', '+']); cb.ax.tick_params(labelsize=9, length=0); cb.outline.set_visible(False)
    print('opening: outputs moved', np.linalg.norm(y1T - y1) / np.linalg.norm(y1))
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


def fig_intervene_main():
    """Primary continuation rate only (eta_c = 0.016), plus the exact Procrustes decomposition."""
    d = pd.read_csv('results/intervene_final/geometry.csv')
    pdc = pd.read_csv('results/review/procrustes_decomp.csv')
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.15), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.2]))
    arms = [('reset_I', 'Adam, original orientation', BLUE, '-'), ('reset_H', 'Adam, rotated copies', ORANGE, '-'),
            ('sgd_H1', 'SGD-m, rotated copy', AQUA, '-')]
    T1 = dict(fontsize=10, loc='left', pad=4)
    sub = dict(fontsize=9, color='#444444', va='bottom')
    for j, c in enumerate(['C2', 'C1']):
        ax = axs[j]
        g = d[(d.cid == c) & (d.eta_c == 0.016)].copy()
        g['armg'] = np.where(g.arm.str.startswith('reset_H'), 'reset_H', g.arm)
        for a, lab, col, ls in arms:
            h = g[g.armg == a].groupby(['seed', 't']).At.mean().reset_index()
            st = h.groupby('t').At.apply(lambda s: _ci(s.values)).apply(pd.Series)
            ax.plot(st.index / 1000, st[0], color=col, ls=ls, lw=2, label=lab)
            ax.fill_between(st.index / 1000, st[1], st[2], color=col, alpha=0.2, lw=0)
        ax.axhline(0, color='#bbbbbb', lw=0.7, zorder=0)
        ax.set_title(f'({"ab"[j]}) {c}\n', **T1)
        ax.text(0, 1.01, 'two features per neuron' if c == 'C2' else 'four features per neuron',
                transform=ax.transAxes, **sub)
        ax.set_xlabel('further training steps (k)')
        if j == 0:
            ax.set_ylabel('alignment $\\tilde A$')
        ax.set_ylim(-0.05, 0.9 if c == 'C2' else 0.15)
        if c == 'C1':
            ax.set_yticks([-0.05, 0, 0.05, 0.10, 0.15])
    axs[0].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.0, 1.38), ncol=3,
                  handlelength=1.5, columnspacing=1.2)
    ax = axs[2]
    f = pdc[(pdc.t == pdc.t.max()) & pdc.arm.str.startswith('reset_H')]
    f = f.groupby(['cid', 'eta_c', 'seed'])[['rot_part', 'remainder']].mean().reset_index()
    xs, labels = [], []
    for gi, c in enumerate(['C1', 'C2']):
        for k, e in enumerate([0.004, 0.016, 0.064]):
            x = gi * 3.6 + k
            g = f[(f.cid == c) & (f.eta_c == e)]
            r, q = g.rot_part.mean(), g.remainder.mean()
            ax.bar(x, r, width=0.75, color=ORANGE, label='reproduced' if x == 0 else None)
            ax.bar(x, q, width=0.75, bottom=r if q >= 0 else 0, color=GREY, label='not reproduced' if x == 0 else None)
            xs.append(x); labels.append(('4', '16*', '64')[k])
        ax.text(gi * 3.6 + 1, -0.23, c, transform=ax.get_xaxis_transform(), ha='center', fontsize=9.5)
    ax.axhline(0, color='#888888', lw=0.7)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel('gain of rotated copies')
    ax.set_title('(c) Gain reproduced\n', **T1)
    ax.text(0, 1.01, 'by rotating the start', transform=ax.transAxes, **sub)
    ax.text(0.5, -0.37, 'learning rate ($\\times10^{-3}$)', transform=ax.transAxes, ha='center', fontsize=7.5, color='#444444')
    ax.legend(frameon=False, fontsize=8, loc='upper left', handlelength=1)
    fig.savefig(f'{OUT}/fig_intervene_main.pdf'); fig.savefig(f'{OUT}/fig_intervene_main.png', dpi=200)


def fig_mechanism():
    t = pd.read_csv('results/mechanism/trajectories.csv')
    s = pd.read_csv('results/mechanism/summary.csv')
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.25), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1.15]))
    for j, c in enumerate(['C2', 'C1']):
        ax = axs[j]
        g = t[(t.cid == c) & (t.cell == 'high') & (t.arm == 'adam')]
        for col_, lab, col in [('cum_rot', 'rotational part', ORANGE), ('cum_geom', 'non-rotational part', GREY),
                               ('A', '$\\tilde A$ (net)', BLUE)]:
            h = g.groupby(['seed', 't'])[col_].mean().reset_index()
            st = h.groupby('t')[col_].apply(lambda v: _ci(v.values)).apply(pd.Series)
            base = 0 if col_ == 'A' else 0
            ax.plot(st.index / 1000, st[0], color=col, lw=1.8, label=lab)
            ax.fill_between(st.index / 1000, st[1], st[2], color=col, alpha=0.2, lw=0)
        ax.axhline(0, color='#bbbbbb', lw=0.7, zorder=0)
        ax.set_xlabel('step (k)')
        ax.set_title(f'({"ab"[j]}) {c}, $\\eta$=0.064, T=24k', loc='left')
        if j == 0:
            ax.set_ylabel('cumulative $\\Delta\\tilde A$'); ax.legend(frameon=False, fontsize=6.8, loc='lower left')
    ax = axs[2]
    arms = [('adam_init0.25', '¼'), ('adam', '1'), ('adam_init4', '4'), ('sgd', 'S')]
    pos = []
    for gi, c in enumerate(['C1', 'C2']):
        for i, (a, lab) in enumerate(arms):
            x = gi * 4.6 + i
            g = s[(s.cid == c) & (s.cell == 'low') & (s.arm == a)]
            r, q = g.rot.mean(), g.geom.mean()
            ax.bar(x, r, width=0.72, color=ORANGE)
            ax.bar(x, q, width=0.72, bottom=r if (q >= 0) == (r >= 0) else 0, color=GREY)
            ax.plot(x, g.AT.mean() - g.A0.mean(), marker='_', color=BLUE, ms=11, mew=2.2)
            pos.append((x, lab))
        ax.text(gi * 4.6 + 1.5, 0.19, c, ha='center', fontsize=8)
    ax.axhline(0, color='#888888', lw=0.7)
    ax.set_xticks([p_[0] for p_ in pos]); ax.set_xticklabels([p_[1] for p_ in pos], fontsize=7)
    ax.set_xlabel('Adam init. scale; S = SGD-m', fontsize=7.5)
    ax.set_ylim(-0.2, 0.21)
    ax.set_title('(c) $\\eta$=0.004, T=1.5k', loc='left')
    ax.set_ylabel('$\\Delta\\tilde A$')
    fig.savefig(f'{OUT}/fig_mechanism.pdf'); fig.savefig(f'{OUT}/fig_mechanism.png', dpi=200)


def fig_noise2():
    d = pd.read_csv('results/noise_final/runs.csv')
    mm = pd.read_csv('results/noise_matched_final/runs.csv')
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.45), gridspec_kw=dict(wspace=0.42, width_ratios=[0.9, 1.55, 1.15]))
    ax = axs[0]
    for c, mk in [('C1', 's'), ('C2', 'o')]:
        g = d[(d.cid == c) & (d.lr == 0.064) & d.arm.isin(['lam0', 'lam0.5', 'lam1'])]
        piv = g.pivot_table(index='seed', columns='arm', values='At')[['lam0', 'lam0.5', 'lam1']]
        st = [_ci(piv[a].values) for a in piv.columns]
        ax.errorbar([0, 0.5, 1], [x[0] for x in st], yerr=np.array([[x[0] - x[1], x[2] - x[0]] for x in st]).T,
                    color=ORANGE if c == 'C2' else BLUE, marker=mk, ms=4, lw=1.8, label=c)
    ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_xticks([0, 0.5, 1]); ax.set_xlabel('noise scale $\\lambda$'); ax.set_ylabel('$\\tilde A$ (final)')
    ax.set_title('(a) $\\eta$=0.064, 16 seeds', loc='left'); ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    arms = [('lam0', 'full'), ('lam1_mag0', 'noisy\nsmall\nsteps'), ('iso1', 'iso-\ntropic'),
            ('lam0_mag1', 'full\nlarge\nsteps'), ('lam1', 'noisy')]
    for j, (c, col) in enumerate([('C1', BLUE), ('C2', ORANGE)]):
        piv = mm[mm.cid == c].pivot_table(index='seed', columns='arm', values='At')
        for i, (a, lab) in enumerate(arms):
            m_, lo, hi = _ci(piv[a].values)
            ax.bar(i + (j - 0.5) * 0.38, m_, width=0.36, color=col, label=c if i == 0 else None)
            ax.errorbar(i + (j - 0.5) * 0.38, m_, yerr=[[m_ - lo], [hi - m_]], color='#333333', lw=0.9, capsize=0)
    ax.axhline(0, color='#888888', lw=0.7)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[1] for a in arms], fontsize=6.5)
    ax.set_title('(b) matched step size, 32 seeds', loc='left'); ax.legend(frameon=False, fontsize=7, loc='upper left')
    ax = axs[2]
    for c, mk in [('C1', 's'), ('C2', 'o')]:
        for a, col in [('lam0', BLUE), ('lam1_mag0', AQUA), ('iso1', GREY), ('lam0_mag1', '#8e44ad'), ('lam1', ORANGE)]:
            g = mm[(mm.cid == c) & (mm.arm == a)]
            ax.scatter(g.cum_D, g.At, s=7, color=col, marker=mk, alpha=0.6, lw=0)
    ax.set_xscale('log'); ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([100, 300, 1000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['100', '300', '1000'])
    ax.set_xlabel('$\\sum_t\\|\\Delta W_t\\|_F$ (distance moved)'); ax.set_title('(c) per run', loc='left')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c_, marker='o', ls='', label=l_) for c_, l_ in
                       [(BLUE, 'full batch'), (AQUA, 'noisy, small'), (GREY, 'isotropic'), ('#8e44ad', 'full, large'), (ORANGE, 'noisy')]]
              + [Line2D([], [], color='#555555', marker='s', ls='', label='C1'), Line2D([], [], color='#555555', marker='o', ls='', label='C2')],
              frameon=False, fontsize=5.8, loc='upper left', ncol=1, handletextpad=0.2)
    fig.savefig(f'{OUT}/fig_noise2.pdf'); fig.savefig(f'{OUT}/fig_noise2.png', dpi=200)


def _phase_heat(ax, g, title, vmax, cbar=False, mark=None):
    P = g.pivot_table(index='lr', columns='t', values='At').sort_index(ascending=False)
    im = ax.imshow(P.values, cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax), aspect='auto')
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f'{v:+.2f}'.replace('+0.', '.').replace('-0.', '-.'), ha='center', va='center', fontsize=6,
                    color='white' if abs(v) > 0.6 * vmax else TXT)
    if mark is not None:
        for (lr, t) in mark:
            i = list(P.index).index(lr); j = list(P.columns).index(t)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='#333333', lw=1.0, ls='--'))
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels([f'{t / 1000:g}' for t in P.columns], fontsize=7)
    ax.set_yticks(range(P.shape[0])); ax.set_yticklabels([f'{x:g}' for x in P.index], fontsize=7)
    ax.set_xlabel('checkpoint step (k)'); ax.set_title(title, loc='left')
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def fig_phase():
    d = pd.read_csv('results/phase/runs.csv'); d['cfg'] = np.where(d.m == 10, 'C1', 'C2')
    a = pd.read_csv('results/audit/confirm_runs.csv')
    A = a[(a.arm == 'adam') & (a.B == 512)]
    r = pd.read_csv('results/ratio/runs.csv') if os.path.exists('results/ratio/runs.csv') else None
    fig, axs = plt.subplots(1, 4, figsize=(6.75, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 1, 1.05]))
    ax = axs[0]
    order = ['C1', 'C3', 'C4', 'C5', 'C2', 'C6']
    for i, c in enumerate(order):
        for (lr, T, col, off, nm) in [(0.004, 1500, BLUE, -0.17, 'low'), (0.064, 24000, ORANGE, 0.17, 'high')]:
            g = A[(A.cid == c) & (A.lr == lr) & (A['T'] == T)]
            m_, lo, hi = _ci(g.At.values)
            ax.scatter(np.full(len(g), i + off), g.At, s=5, color=col, alpha=0.35, lw=0)
            ax.errorbar(i + off, m_, yerr=[[m_ - lo], [hi - m_]], color=col, marker='_', ms=8, lw=1.5,
                        label=('$\\eta$=.004, T=1.5k' if nm == 'low' else '$\\eta$=.064, T=24k') if i == 0 else None)
    ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.axvspan(3.5, 5.5, color='#f2f2f2', zorder=-1, lw=0)
    ax.set_xticks(range(6)); ax.set_xticklabels(order, fontsize=7)
    ax.text(1.5, 1.04, 'n/m=4', ha='center', fontsize=7); ax.text(4.5, 1.04, 'n/m=2', ha='center', fontsize=7)
    ax.set_ylim(-0.2, 1.1); ax.set_ylabel('$\\tilde A$ (final)')
    ax.set_title('(a) extreme cells', loc='left')
    ax.legend(frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(-0.02, 0.55), handlelength=1)
    _phase_heat(axs[1], d[(d.cfg == 'C1') & d.cosine], '(b) C1, 24k cosine', 0.2)
    axs[1].set_ylabel('peak $\\eta$')
    _phase_heat(axs[2], d[(d.cfg == 'C2') & d.cosine], '(c) C2, 24k cosine', 1.0)
    ax = axs[3]
    if r is not None:
        g = r[r.t == r.t.max()]
        g = g[g.m == 20]
        st = g.groupby('ratio').agg(At=('At', 'mean'), Am=('At_max', 'mean'))
        ci = g.groupby('ratio').At.apply(lambda v: _ci(v.values)).apply(pd.Series)
        ax.plot(st.index, st.Am, color=GREY, lw=1.4, ls='--', marker='^', ms=3.5, label='best found')
        ax.errorbar(st.index, ci[0], yerr=[ci[0] - ci[1], ci[2] - ci[0]], color=ORANGE, marker='o', ms=3.5, lw=1.6,
                    label='m=20')
        ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(['1', '2', '4', '8'])
        w = r[(r.t == r.t.max()) & (r.m == 80)]
        if len(w):
            m_, lo, hi = _ci(w.At.values)
            ax.errorbar([2.0], [m_], yerr=[[m_ - lo], [hi - m_]], color=BLUE, marker='s', ms=3.5, lw=1.4, ls='none',
                        label='m=80')
        ax.set_xlabel('features per neuron n/m'); ax.set_ylim(-0.05, 1.12)
        ax.legend(frameon=False, fontsize=6, loc='lower left', bbox_to_anchor=(-0.03, 0.0), handlelength=1.3)
    ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_title('(d) ratio, $\\eta$=.064', loc='left')
    fig.savefig(f'{OUT}/fig_phase.pdf'); fig.savefig(f'{OUT}/fig_phase.png', dpi=200)


def fig_phase_const():
    d = pd.read_csv('results/phase/runs.csv'); d['cfg'] = np.where(d.m == 10, 'C1', 'C2')
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.2), gridspec_kw=dict(wspace=0.35))
    _phase_heat(axs[0], d[(d.cfg == 'C1') & ~d.cosine], '(a) C1, constant $\\eta$', 0.2)
    axs[0].set_ylabel('$\\eta$ after warmup')
    _phase_heat(axs[1], d[(d.cfg == 'C2') & ~d.cosine], '(b) C2, constant $\\eta$', 1.0,
                mark=[(0.064, t) for t in [6000, 12000, 24000]])
    fig.savefig(f'{OUT}/fig_phase_const.pdf'); fig.savefig(f'{OUT}/fig_phase_const.png', dpi=200)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or ['c2_scatter', 'geometry']
    for n in names:
        globals()[f'fig_{n}']()
        print('wrote', n)
