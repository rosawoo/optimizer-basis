"""Figures for protocol v7 (ordinary training and neuron readout).
Usage: python analysis/figs_v7.py [ordinary|readout|all]"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import at_exact
from analysis.figs_revised import BLUE, ORANGE, AQUA, GREY, TXT, _ci  # also sets rcParams

OUT = 'paper/figs'
PURPLE = '#8e5cd9'
ARMS = [('adam', 'Adam', BLUE, '-'), ('rm', 'tangent removed', ORANGE, '-'),
        ('rand', 'random tangent', GREY, '--'), ('rev', 'tangent reversed', AQUA, '-')]
T1 = dict(fontsize=10, loc='left', pad=4)
SUB = dict(fontsize=9, color='#444444', va='bottom')


def fork_traj(cid, tf=6000):
    rows = []
    for p in sorted(glob.glob(f'results/v7_final/{cid}__Dfork{tf}__s*.npz')):
        Z = np.load(p, allow_pickle=True); arm = list(Z['arm'])
        for k, a in enumerate(arm):
            for j, t in enumerate(Z['t']):
                if t % 500 == 0 or t < 500:
                    rows.append(dict(seed=int(Z['seed']), arm=a, t=int(t) + tf, A=at_exact(Z['W'][j, k])))
    return pd.DataFrame(rows)


def band(ax, g, col, ls, lab, lw=2):
    st = g.groupby('t').A.apply(lambda s: _ci(s.values)).apply(pd.Series)
    ax.plot(st.index / 1000, st[0], color=col, ls=ls, lw=lw, label=lab)
    ax.fill_between(st.index / 1000, st[1], st[2], color=col, alpha=0.18, lw=0)


def fig_ordinary():
    db = pd.read_csv('results/v7_final/dbase.csv')
    an = json.load(open('results/v7_final/analysis.json'))
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 1.75), gridspec_kw=dict(wspace=0.42, width_ratios=[1.35, 1, 1]))
    ax = axs[0]
    g = db[(db.cid == 'C2')]
    band(ax, g[g.arm == 'adam'], BLUE, '-', None, lw=1.2)
    band(ax, g[g.arm == 'rm'], PURPLE, ':', 'removed from step 0', lw=1.5)
    ft = fork_traj('C2')
    for a, lab, col, ls in ARMS:
        band(ax, ft[ft.arm == a], col, ls, lab)
    ax.axvline(6, color='#bbbbbb', lw=0.8, zorder=0)
    ax.text(6.2, 0.97, 'fork', fontsize=8, color='#666666', va='top')
    ax.axhline(0, color='#bbbbbb', lw=0.7, zorder=0)
    ax.set_xlabel('training step (k), one schedule'); ax.set_ylabel('alignment $\\tilde A$')
    ax.set_ylim(-0.3, 1.0); ax.set_yticks([0, 0.5, 1])
    ax.set_title('(a) C2, ordinary training\n', **T1)
    ax.text(0, 1.01, 'fork at 6k, same batches after it', transform=ax.transAxes, **SUB)
    h, l = ax.get_legend_handles_labels(); o = [1, 2, 3, 4, 0]
    ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(0.0, 1.62), ncol=3,
              handlelength=1.6, columnspacing=1.0)
    ax = axs[1]
    forks = [1500, 3000, 6000, 12000]
    for c, col, mk in [('C2', BLUE, 'o'), ('C6', ORANGE, 's'), ('C1', AQUA, '^')]:
        m = [an[f'{c}|Dfork|{tf}|D|end']['adam_minus_rm']['mean'] for tf in forks]
        lo = [an[f'{c}|Dfork|{tf}|D|end']['adam_minus_rm']['ci95'][0] for tf in forks]
        hi = [an[f'{c}|Dfork|{tf}|D|end']['adam_minus_rm']['ci95'][1] for tf in forks]
        x = np.array(forks) / 1000
        ax.errorbar(x, m, yerr=[np.array(m) - lo, np.array(hi) - m], color=col, marker=mk, ms=4, lw=1.5,
                    capsize=2, label=c)
    ax.axhline(0, color='#bbbbbb', lw=0.7, zorder=0)
    ax.set_xscale('log'); ax.set_xticks([1.5, 3, 6, 12]); ax.set_xticklabels(['1.5', '3', '6', '12'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('fork step (k)'); ax.set_ylabel('Adam $-$ removed, $\\Delta\\tilde A$')
    ax.set_title('(b) Effect by fork\n', **T1)
    ax.text(0, 1.01, 'change from fork to 18k', transform=ax.transAxes, **SUB)
    ax.legend(frameon=False, fontsize=8, loc='upper right', handlelength=1)
    ax = axs[2]
    xs = []
    for gi, c in enumerate(['C2', 'C6', 'C1']):
        d = an[f'{c}|Dfork|6000|D|end']['arms']
        for k, (a, col, lab) in enumerate([('rm', ORANGE, 'removed vs Adam'), ('adam_alt', GREY, 'Adam, other batches')]):
            x = gi * 2.6 + k
            ax.bar(x, 100 * d[a]['pair'], width=0.8, color=col, label=lab if gi == 0 else None)
        ax.text(gi * 2.6 + 0.5, -0.2, c, transform=ax.get_xaxis_transform(), ha='center', fontsize=9)
    ax.set_xticks([])
    ax.set_ylabel('distance to Adam (%)')
    ax.set_title('(c) Prediction change\n', **T1)
    ax.text(0, 1.01, 'at 18k, fork at 6k', transform=ax.transAxes, **SUB)
    ax.set_ylim(0, 21); ax.legend(frameon=False, fontsize=7.5, loc='upper left', handlelength=1)
    fig.savefig(f'{OUT}/fig_ordinary.pdf'); fig.savefig(f'{OUT}/fig_ordinary.png', dpi=200)


def fig_diagram():
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    ax.set_aspect('equal'); ax.axis('off')
    th = np.linspace(-0.25, 1.35, 200)
    ax.plot(2.2 * np.cos(th) - 2.2, 2.2 * np.sin(th), color=GREY, lw=1.5)
    ax.text(-0.95, 2.05, 'orbit $\\{RW\\}$\nsame function', fontsize=7.5, color='#555555', ha='center')
    P = np.array([0.0, 0.0])
    ax.plot(*P, 'o', color=TXT, ms=4); ax.text(-0.6, -0.15, '$W$', fontsize=9)
    arr = lambda v, col, lab, off, ls='-': (ax.annotate('', xy=P + v, xytext=P, arrowprops=dict(arrowstyle='-|>', color=col, lw=1.8, ls=ls)),
                                           ax.text(*(P + v + off), lab, color=col, fontsize=8.5))
    T = np.array([0.0, 0.55]); H = np.array([1.5, 0.0])
    arr(H + T, BLUE, '$D=H+T$ (Adam)', np.array([0.05, 0.05]))
    arr(H, ORANGE, '$H$ (removed)', np.array([0.05, -0.2]))
    arr(H - T, AQUA, '$H-T$ (reversed)', np.array([0.05, -0.2]))
    arr(T, PURPLE, '$T=\\Omega W$', np.array([-0.95, 0.15]))
    ax.text(-2.3, -1.55, 'each edited step is rescaled to $\\|D\\|_F$;\nmoments update from the arm\'s own gradients',
            fontsize=7, color='#444444', ha='left')
    ax.set_xlim(-2.4, 3.4); ax.set_ylim(-1.7, 2.4)
    fig.savefig(f'{OUT}/fig_diagram.pdf'); fig.savefig(f'{OUT}/fig_diagram.png', dpi=200)


if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if w in ('ordinary', 'all'):
        fig_ordinary()
    if w in ('diagram', 'all'):
        fig_diagram()
