"""Figure for protocol v5 (directional test). Usage: python analysis/figs_v5.py
(a) checkpoint means (one dot per checkpoint) of the cosine between Adam's net orbit motion over a 250-step window
    and three candidate directions; grey band: +-2 SD of the cosine with a uniformly random tangent direction.
(b) post hoc: the same cosine for descent directions of other diagonal functionals sum_ij f(d_ij)."""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.figs_revised import BLUE, ORANGE, AQUA, GREY, TXT

plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9})
PURPLE = '#7b5cd6'


def ci(x, nb=10000):
    g = np.random.default_rng(0)
    b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    ck = pd.read_csv('results/v5_final/checkpoints.csv')
    cids = ['C2', 'C6', 'C1']
    dim = {'C2': 190, 'C6': 190, 'C1': 45}
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.42))
    ax = axs[0]
    keys = [('cosw_T_P_gn', 'proxy descent $P$', ORANGE), ('cosw_T_r_gn', '$P$ minus its part along $L$', PURPLE),
            ('cosw_T_L', 'localization ascent $L$', BLUE)]
    for i, c in enumerate(cids):
        sd = 1 / np.sqrt(dim[c])
        ax.fill_between([i - 0.4, i + 0.4], -2 * sd, 2 * sd, color='#e6e6e6', lw=0, zorder=0)
        for j, (k, lab, col) in enumerate(keys):
            v = ck[ck.cid == c][k].values
            x = i + (j - 1) * 0.25
            ax.scatter(x + np.random.default_rng(j).uniform(-0.05, 0.05, len(v)), v, s=4, color=col, lw=0, alpha=0.8,
                       label=lab if i == 0 else None)
            m, lo, hi = ci(v)
            ax.plot([x - 0.08, x + 0.08], [m, m], color=TXT, lw=1.1)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(cids)
    ax.set_ylim(-0.32, 1.3); ax.set_yticks([0, 0.4, 0.8]); ax.set_ylabel("cosine with Adam's net rotation")
    ax.set_title('(a) protocol v5', loc='left')
    ax.legend(frameon=False, fontsize=5.8, loc='upper left', handletextpad=0.1, borderaxespad=0.1, markerscale=2,
              labelspacing=0.25)
    ax = axs[1]
    qs = ['log', '0.25', '0.5', '0.75', '1.5', '2']
    xl = ['log', '¼', '½', '¾', '1½', '2']
    col = {'C2': ORANGE, 'C6': AQUA, 'C1': BLUE}
    for c in cids:
        R = []
        for f in sorted(glob.glob(f'results/v5_explore_q/{c}__s*.json')):
            if c == 'C6' and '7312' in f:
                continue
            rows = [r for r in json.load(open(f)) if r['arm'] == 'adam']
            R.append([np.nanmean([r[f'cosw_T_q{q}'] for r in rows]) for q in qs])
        R = np.array(R)
        m = R.mean(0)
        ax.plot(range(4), m[:4], marker='o', ms=3, lw=1.2, color=col[c], label=c)
        ax.plot([4, 5], m[4:], marker='o', ms=3, lw=1.2, color=col[c])
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(3.5, color=GREY, lw=0.6, ls=':')
    ax.text(1.5, -0.85, 'concave', ha='center', fontsize=6.5, color=TXT)
    ax.text(4.5, -0.85, 'convex', ha='center', fontsize=6.5, color=TXT)
    ax.set_xticks(range(len(qs))); ax.set_xticklabels(xl)
    ax.set_xlabel('$f(d)=d^{q}$, $q$ (or $\\log d$)')
    ax.set_ylim(-1, 1); ax.set_yticks([-0.8, -0.4, 0, 0.4, 0.8])
    ax.set_title('(b) post hoc', loc='left')
    ax.legend(frameon=False, fontsize=6, loc='upper right', handlelength=1, bbox_to_anchor=(1.04, 0.98))
    for a in axs:
        for s in ('top', 'right'): a.spines[s].set_visible(False)
    fig.savefig('paper/figs/fig_direction.pdf', bbox_inches='tight')
    fig.savefig('paper/figs/fig_direction.png', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
