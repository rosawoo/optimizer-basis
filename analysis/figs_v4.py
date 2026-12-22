"""Figures for the third revision (protocol v4). Usage: python analysis/figs_v4.py [names...]
All plotted quantities are defined in the captions of paper/main.tex and in the analysis scripts named below."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.figs_revised import BLUE, ORANGE, AQUA, GREY, TXT, _phase_heat  # noqa: shared style

OUT = 'paper/figs'
PURPLE, RED = '#7b5cd6', '#d64545'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5})


def _ci(x, nb=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fig_bounds():
    """Geometry ceiling bracketed by the ascent lower bound and the coherence upper certificate
    (analysis/review/fl_upper.py -> results/review/fl_bounds.csv)."""
    d = pd.read_csv('results/review/fl_bounds.csv')
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.3), gridspec_kw=dict(wspace=0.28, width_ratios=[1.3, 1]))
    ax = axs[0]
    hi = d[(d.source == 'eta_T_sweep') & (d.lr == 0.064) & (d['T'] == 24000)]
    order = ['C1', 'C3', 'C4', 'C5', 'C2', 'C6']
    for i, c in enumerate(order):
        g = hi[hi.cid == c].sort_values('seed').reset_index(drop=True)
        xs = i + np.linspace(-0.3, 0.3, len(g))
        ax.vlines(xs, g.A_lower, g.A_upper, color=GREY, lw=1.6, alpha=0.6,
                  label='bounds on max. alignment' if i == 0 else None)
        ax.scatter(xs, g.At, s=9, color=ORANGE, zorder=3, label='Adam' if i == 0 else None)
    ax.set_xticks(range(6)); ax.set_xticklabels(['C1', 'C3', 'C4', 'C5', 'C2', 'C6'])
    ax.axvspan(3.5, 5.5, color='#f2f2f2', zorder=-1, lw=0)
    ax.text(1.5, 1.07, '4 features per neuron', ha='center', fontsize=7.5)
    ax.text(4.5, 1.07, '2 per neuron', ha='center', fontsize=7.5)
    ax.set_ylim(-0.02, 1.13); ax.set_ylabel('normalized alignment $\\tilde A$')
    ax.set_title('(a) high cell, every seed', loc='left')
    ax.legend(frameon=False, fontsize=7, loc='lower right', bbox_to_anchor=(1.0, 0.08))
    ax = axs[1]
    r = d[(d.source == 'ratio') & (d['T'] == 24000) & (d.m == 20)]
    g = r.groupby(r.n / r.m)[['At', 'A_lower', 'A_upper']].mean()
    ax.fill_between(g.index, g.A_lower, g.A_upper, color=GREY, alpha=0.25, lw=0, label='bounds on max. alignment')
    ax.plot(g.index, g.A_upper, color=GREY, lw=1.2, ls=':', label='upper certificate')
    ax.plot(g.index, g.A_lower, color=GREY, lw=1.4, ls='--', marker='^', ms=3, label='best rotation found')
    ax.plot(g.index, g.At, color=ORANGE, lw=1.6, marker='o', ms=3.5, label='Adam')
    ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(['1', '2', '4', '8'])
    ax.set_xlabel('features per neuron $n/m$ ($m$=20)'); ax.set_ylim(-0.02, 1.08)
    ax.set_title('(b) ratio sweep, mean of 8 seeds', loc='left')
    ax.legend(frameon=False, fontsize=6.5, loc='lower left')
    fig.savefig(f'{OUT}/fig_bounds.pdf'); fig.savefig(f'{OUT}/fig_bounds.png', dpi=200)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for n in sys.argv[1:]:
        globals()[f'fig_{n}']()
        print('wrote', n)


ARMCOL = {'adam': ORANGE, 'tanrm_n': BLUE, 'tanrm': '#7fb2ee', 'proc': PURPLE, 'proc_m': '#b3a2ea',
          'scalv': AQUA, 'scalv_n': '#7fdcc4', 'b1zero': RED, 'sgdm': GREY}
ARMLAB = {'adam': 'Adam', 'tanrm_n': 'tangent removed, norm kept', 'tanrm': 'tangent removed',
          'proc': 'finite rotation removed', 'proc_m': 'finite rot. removed, $m$ rotated',
          'scalv': 'scalar 2nd moment', 'scalv_n': 'scalar 2nd moment, Adam norm', 'b1zero': 'Adam, $\\beta_1{=}0$',
          'sgdm': 'SGD-m'}


def fig_causal(phase='final'):
    D = f'results/continuation_{phase}'
    s = pd.read_csv(f'{D}/slots.csv')
    c = pd.read_csv(f'{D}/copies.csv')
    cids = [x for x in ['C2', 'C1', 'C6'] if x in set(c.cid)]
    fig = plt.figure(figsize=(6.9, 4.4))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.62, width_ratios=[1.15, 1.0, 1.0])
    # (a) trajectories, C2
    ax = fig.add_subplot(gs[0, 0])
    g = s[(s.cid == 'C2')]
    for a in ['adam', 'tanrm_n', 'scalv', 'sgdm']:
        h = g[(g.arm == a) & (g['copy'] > 0)].groupby(['t', 'seed']).A.mean().reset_index()
        st = h.groupby('t').A.apply(lambda v: pd.Series(_ci(v.values), index=['m', 'lo', 'hi'])).unstack()
        tt = np.maximum(st.index.values, 0.5)
        ax.plot(tt, st.m, color=ARMCOL[a], lw=1.6, label=ARMLAB[a])
        ax.fill_between(tt, st.lo, st.hi, color=ARMCOL[a], alpha=0.2, lw=0)
    h = g[(g.arm == 'adam') & (g['copy'] == 0)].groupby('t').A.mean()
    ax.plot(np.maximum(h.index.values, 0.5), h.values, color=ORANGE, lw=1.1, ls='--', label='Adam, unrotated')
    ax.set_xscale('log'); ax.set_xlim(0.5, 2.5e5)
    ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(['0', '10', '100', '1k', '10k'])
    ax.set_xlabel('continuation step'); ax.set_ylabel('$\\tilde A$ (Haar copies)')
    ax.set_title('(a) C2: alignment', loc='left')
    ax.legend(frameon=False, fontsize=6, loc='upper left', bbox_to_anchor=(0.0, 0.66), handlelength=1.4)
    ax.set_ylim(-0.1, 1.12)
    # (b) primary paired contrast per checkpoint
    ax = fig.add_subplot(gs[0, 1])
    H = c[c['copy'] > 0]
    for i, cid in enumerate(cids):
        pv = H[H.cid == cid].pivot_table(index=['seed', 'copy'], columns='arm', values='dA')
        P = (pv['adam'] - pv['tanrm_n']).groupby('seed').mean()
        R = pv['adam'].groupby('seed').mean()
        xs = i + np.linspace(-0.22, 0.22, len(P))
        ax.scatter(xs - 0.0, R.values, s=7, color=ORANGE, alpha=0.5, lw=0, label='Adam rise' if i == 0 else None)
        ax.scatter(xs, P.values, s=9, color=BLUE, lw=0, label='Adam $-$ tangent removed' if i == 0 else None)
        m_, lo, hi = _ci(P.values)
        ax.errorbar(i + 0.33, m_, yerr=[[m_ - lo], [hi - m_]], color=BLUE, marker='_', ms=9, lw=1.6)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(len(cids))); ax.set_xticklabels(cids); ax.set_xlim(-0.5, len(cids) - 0.3)
    ax.set_ylabel('change in $\\tilde A$, per checkpoint')
    ax.set_title('(b) primary contrast', loc='left')
    ax.set_ylim(-0.05, 0.56); ax.legend(frameon=False, fontsize=6, loc='upper right', handlelength=1)
    ax.set_ylim(bottom=min(-0.05, ax.get_ylim()[0]))
    # (c) stability, C2
    ax = fig.add_subplot(gs[0, 2])
    arms = ['adam', 'tanrm_n', 'sgdm']
    mets = [('pred', 'prediction'), ('gram', 'Gram'), ('procres', 'Procrustes\nresidual')]
    for j, (k, lab) in enumerate(mets):
        for q, a in enumerate(arms):
            v = H[(H.cid == 'C2') & (H.arm == a)].groupby('seed')[k].mean().values
            m_, lo, hi = _ci(v)
            ax.bar(j + (q - 1) * 0.26, m_, width=0.24, color=ARMCOL[a], label=ARMLAB[a] if j == 0 else None)
            ax.errorbar(j + (q - 1) * 0.26, m_, yerr=[[m_ - lo], [hi - m_]], color=TXT, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in mets], fontsize=7)
    ax.set_ylabel('relative change from step 0')
    ax.set_title('(c) C2: drift at 12k', loc='left')
    ax.legend(frameon=False, fontsize=6, loc='upper left', handlelength=1)
    # (d) all arms, change in A per configuration
    ax = fig.add_subplot(gs[1, :2])
    allarms = ['adam', 'b1zero', 'tanrm_n', 'tanrm', 'proc', 'proc_m', 'scalv', 'scalv_n', 'sgdm']
    wdt = 0.85 / len(cids)
    for i, cid in enumerate(cids):
        for q, a in enumerate(allarms):
            v = H[(H.cid == cid) & (H.arm == a)].groupby('seed').dA.mean().values
            if not len(v):
                continue
            m_, lo, hi = _ci(v)
            x = q + (i - (len(cids) - 1) / 2) * wdt
            ax.bar(x, m_, width=wdt * 0.9, color=ARMCOL[a], alpha=[1, 0.6, 0.35][i], lw=0)
            ax.errorbar(x, m_, yerr=[[m_ - lo], [hi - m_]], color=TXT, lw=0.7)
    ax.axhline(0, color=GREY, lw=0.8)
    short = {'adam': 'Adam', 'b1zero': 'Adam, $\\beta_1{=}0$', 'tanrm_n': 'tangent removed (norm kept)', 'tanrm': 'tangent removed',
             'proc': 'finite rotation removed', 'proc_m': 'finite rot. removed, $m$ rotated', 'scalv': 'scalar 2nd moment',
             'scalv_n': 'scalar 2nd moment (Adam norm)', 'sgdm': 'SGD-m'}
    ax.set_xticks(range(len(allarms))); ax.set_xticklabels([short[a] for a in allarms], fontsize=6.3, rotation=28, ha='right', rotation_mode='anchor')
    ax.set_ylabel('change in $\\tilde A$')
    ax.set_title('(d) every arm, Haar copies: ' + ', '.join(f'{cid} ({["dark", "mid", "light"][i]})' for i, cid in enumerate(cids)), loc='left')
    # (e) coverage and loss, C2
    ax = fig.add_subplot(gs[1, 2])
    for q, a in enumerate(['adam', 'tanrm_n', 'scalv', 'sgdm']):
        v = H[(H.cid == 'C2') & (H.arm == a)].groupby('seed').loss.mean().values * 1e4
        m_, lo, hi = _ci(v)
        ax.bar(q, m_, color=ARMCOL[a], width=0.7)
        ax.errorbar(q, m_, yerr=[[m_ - lo], [hi - m_]], color=TXT, lw=0.8)
        nf = H[(H.cid == 'C2') & (H.arm == a)].nfunc.min()
        ax.text(q, hi * 1.03, f'{nf:.0f}', ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(['Adam', 'tan.\nrem.', 'scalar\n2nd m.', 'SGD-m'], fontsize=6.5)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    ax.set_ylabel('probe loss ($\\times10^{-4}$)')
    ax.set_title('(e) C2: loss (min. coverage)', loc='left')
    suffix = '' if phase == 'final' else f'_{phase}'
    fig.savefig(f'{OUT}/fig_causal{suffix}.pdf'); fig.savefig(f'{OUT}/fig_causal{suffix}.png', dpi=200)


def fig_v41(phase='final'):
    """Protocol v4.1: fresh checkpoints. (a) C2 alignment trajectories incl. the exact replay, endpoint-labelled;
    (b) change in A~ per arm: one dot per checkpoint (mean of its 4 copies), black tick = mean, line = 95% CI;
    (c) direct prediction disagreement with the Adam arm on the 16,384-input probe, same encoding, log scale."""
    D = f'results/v41_{phase}'
    tr = pd.read_csv(f'{D}/traj.csv')
    s = pd.read_csv(f'{D}/seeds.csv')
    cids = ['C2', 'C1', 'C6']
    col = {'adam': ORANGE, 'replay': '#b8860b', 'tanrm_n': BLUE, 'tanrand_n': AQUA, 'tanrev_n': PURPLE,
           'adam_alt': RED, 'sgdm': GREY}
    lab = {'adam': 'Adam', 'replay': 'exact replay', 'tanrm_n': 'tangent removed', 'tanrand_n': 'tangent randomized',
           'tanrev_n': 'tangent reversed', 'adam_alt': 'Adam, other batches', 'sgdm': 'SGD-m'}
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1.2, 1.05], wspace=0.42))
    ax = axs[0]
    g = tr[tr.cid == 'C2']
    ends = {}
    for a in ['tanrm_n', 'tanrand_n', 'sgdm', 'replay', 'tanrev_n', 'adam']:
        h = g[g.arm == a].groupby(['t', 'seed']).A.mean().reset_index()
        st = h.groupby('t').A.apply(lambda v: pd.Series(_ci(v.values), index=['m', 'lo', 'hi'])).unstack()
        tt = np.maximum(st.index.values, 0.5)
        ax.plot(tt, st.m, color=col[a], lw=1.6 if a in ('adam', 'tanrev_n') else 1.1, ls='--' if a == 'replay' else '-')
        ax.fill_between(tt, st.lo, st.hi, color=col[a], alpha=0.18, lw=0)
        ends[a] = st.m.values[-1]
    ax.set_xscale('log'); ax.set_xlim(0.5, 2.5e5)
    ax.set_xticks([0.5, 10, 100, 1000, 10000]); ax.set_xticklabels(['0', '10', '100', '1k', '10k'])
    ax.set_xlabel('further training steps (log scale)', fontsize=8)
    ax.set_ylabel('alignment $\\tilde A$')
    ax.set_title('(a) C2, fresh checkpoints', loc='left')
    ax.text(15000, ends['adam'], f"Adam\n{ends['adam']:+.2f}", color=col['adam'], fontsize=7, va='center')
    ax.text(15000, ends['tanrev_n'], f"reversed\n{ends['tanrev_n']:+.2f}", color=col['tanrev_n'], fontsize=7, va='center')
    ax.text(15000, 0.0, 'other\narms\n$\\approx$0', color=TXT, fontsize=6.4, va='center')
    ax.set_ylim(-0.25, 0.42)
    for spine in ('top', 'right'): ax.spines[spine].set_visible(False)

    def dots(ax, vals, x, c):
        jit = np.random.default_rng(int(abs(x) * 1000)).uniform(-0.035, 0.035, len(vals))
        ax.scatter(x + jit, vals, s=4, color=c, alpha=0.75, lw=0, zorder=3)
        m_, lo, hi = _ci(vals)
        ax.plot([x - 0.05, x + 0.05], [m_, m_], color=TXT, lw=1.2, zorder=4)
        ax.plot([x + 0.065, x + 0.065], [lo, hi], color=TXT, lw=0.7, zorder=4)

    ax = axs[1]
    arms = ['adam', 'adam_alt', 'tanrm_n', 'tanrand_n', 'tanrev_n', 'sgdm']
    w = 0.14
    for j, a in enumerate(arms):
        for i, cid in enumerate(cids):
            v = s[(s.cid == cid) & (s.arm == a)].sort_values('seed').dA.values
            dots(ax, v, i + (j - 2.5) * w, col[a])
    ax.axhline(0, color=GREY, lw=0.6, zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(cids)
    ax.set_ylabel('change in $\\tilde A$ over 12k steps')
    ax.set_title('(b) change, every arm', loc='left')
    ax.set_ylim(-0.24, 0.40)
    for spine in ('top', 'right'): ax.spines[spine].set_visible(False)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=col[a], marker='o', ls='', ms=4) for a in ['adam', 'adam_alt', 'tanrm_n', 'tanrand_n', 'tanrev_n', 'sgdm']]
    hd.append(Line2D([], [], color=col['replay'], ls='--', lw=1.2))
    fig.legend(hd, [lab[a] for a in ['adam', 'adam_alt', 'tanrm_n', 'tanrand_n', 'tanrev_n', 'sgdm']] + ['exact replay (a)'],
               loc='upper center', ncol=7, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.07), handletextpad=0.2,
               columnspacing=0.8)
    ax = axs[2]
    for j, a in enumerate(['tanrm_n', 'tanrand_n', 'tanrev_n', 'sgdm', 'adam_alt']):
        for i, cid in enumerate(cids):
            v = 100 * s[(s.cid == cid) & (s.arm == a)].sort_values('seed').pair.values
            dots(ax, v, i + (j - 2) * 0.17, col[a])
    ax.set_yscale('log'); ax.set_ylim(0.08, 20)
    ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(['0.1', '1', '10'])
    ax.set_xticks(range(3)); ax.set_xticklabels(cids)
    ax.set_ylabel('disagreement with Adam (% of $\\|Y_0\\|$)', fontsize=8)
    ax.set_title('(c) predictions vs Adam', loc='left')
    for spine in ('top', 'right'): ax.spines[spine].set_visible(False)
    fig.savefig(f'{OUT}/fig_v41.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_v41.png', dpi=200, bbox_inches='tight')
