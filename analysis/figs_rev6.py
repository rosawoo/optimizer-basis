"""Figures for revision 6. Usage: python analysis/figs_rev6.py
fig_compare.pdf: (a) cosine of Adam's 250-step net orbit motion with six candidate directions, one dot per checkpoint
  (v6 confirmation checkpoints 7400-7415); (b) per window, curvature minus fourth-power cosine against how much the two
  predictions agree; (c) anchored-curvature intervention (protocol v6c): cos(T_A1 - T_A2, u_A1 - u_A2) per checkpoint.
fig_untied.pdf: untied encoder-decoder tangent removal (protocol v6b)."""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.figs_revised import BLUE, ORANGE, AQUA, GREY, TXT

PURPLE, RED = '#7b5cd6', '#d64545'
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})
CFG_LAB = {'C2': 'C2\n2/neuron', 'C1': 'C1\n4/neuron', 'C6': 'C6\n2/neuron,\nuniform'}


def boot(x, nb=10000):
    g = np.random.default_rng(0)
    b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fig_compare():
    ck = pd.read_csv('results/rev6_dir_confirm_analysis/checkpoints.csv')
    win = pd.read_csv('results/rev6_dir_confirm_analysis/windows.csv')
    anc = 'results/anchored_final_analysis/checkpoints.csv'
    has_anc = os.path.exists(anc)
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.2), gridspec_kw=dict(width_ratios=[1.7, 1, 0.8], wspace=0.55))
    keys = [('cos_L', 'max-share FL', '#9db7d9'), ('cos_L4', 'fourth power', BLUE), ('cos_SM1', 'soft max', AQUA),
            ('cos_V', 'past motion', GREY), ('cos_P', 'curvature $\\Phi$ (GN)', ORANGE),
            ('cos_F', 'curvature, axial fit', RED)]
    cids = ['C2', 'C1', 'C6']
    ax = axs[0]
    w = 0.13
    for i, c in enumerate(cids):
        sd = 1 / np.sqrt({'C2': 190, 'C6': 190, 'C1': 45}[c])
        ax.fill_between([i - 0.45, i + 0.45], -2 * sd, 2 * sd, color='#ececec', lw=0, zorder=0)
        for j, (k, lab, col) in enumerate(keys):
            v = ck[ck.cid == c][k].values
            x = i + (j - 2.5) * w
            ax.scatter(np.full(len(v), x) + np.random.default_rng(j + 3 * i).uniform(-0.03, 0.03, len(v)), v, s=3,
                       color=col, lw=0, alpha=0.7, label=lab if i == 0 else None, zorder=2)
            m, lo, hi = boot(v)
            ax.plot([x - 0.05, x + 0.05], [m, m], color='k', lw=1.1, zorder=3)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([CFG_LAB[c] for c in cids], fontsize=7.5)
    ax.set_ylabel('cosine with Adam\'s\n250-step orbit motion')
    ax.set_ylim(-0.4, 0.9)
    ax.set_title('(a) candidate directions', loc='left')
    ax.legend(fontsize=6.6, ncol=3, loc='lower left', frameon=False, handletextpad=0.1, columnspacing=0.5,
              markerscale=2.4, bbox_to_anchor=(-0.02, 1.08))
    ax = axs[1]
    for c, col in zip(cids, ['#3b2470', '#a08ce6', '#2a8f7a']):
        d = win[win.cid == c]
        ax.scatter(d['pc_L4_P'], d['cos_P'] - d['cos_L4'], s=2, color=col, lw=0, alpha=0.45, label=c)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('agreement of the two predictions\n(cosine of $P$ with fourth-power ascent)')
    ax.set_ylabel('curvature minus\nfourth-power cosine')
    ax.set_title('(b) per window', loc='left')
    ax.legend(fontsize=6.5, frameon=False, markerscale=3, loc='upper right', handletextpad=0.1)
    ax = axs[2]
    if has_anc:
        a = pd.read_csv(anc)
        for i, c in enumerate(['C2', 'C6']):
            v = a[a.cid == c]['c'].values
            if not len(v): continue
            ax.scatter(i + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=6, color=ORANGE, lw=0, alpha=0.8)
            m, lo, hi = boot(v)
            ax.plot([i - 0.22, i + 0.22], [m, m], color='k', lw=1.2); ax.plot([i, i], [lo, hi], color='k', lw=1.2)
            r = a[a.cid == c]['c_rand'].values
            ax.scatter(i + 0.35 + np.random.default_rng(i + 9).uniform(-0.06, 0.06, len(r)), r, s=4, color=GREY, lw=0,
                       alpha=0.8)
        ax.axhline(0.10, color=GREY, lw=0.7, ls=':')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xticks([0.15, 1.15]); ax.set_xticklabels(['C2', 'C6'])
        ax.text(0.10, 0.98, 'two penalties', color=ORANGE, transform=ax.transAxes, fontsize=7, va='top')
        ax.text(0.10, 0.90, 'random vs none', color=GREY, transform=ax.transAxes, fontsize=7, va='top')
        ax.set_xlim(-0.5, 1.7); ax.set_ylim(-0.1, 0.95)
        ax.set_ylabel('cos(difference in motion,\npredicted difference)')
    ax.set_title('(c) change curvature only', loc='left')
    fig.savefig('paper/figs/fig_compare.pdf', bbox_inches='tight'); fig.savefig('paper/figs/fig_compare.png', dpi=150,
                                                                             bbox_inches='tight')


if __name__ == '__main__':
    fig_compare()
