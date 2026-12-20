"""Main confirmatory figure: results/figs/confirm_fig1.{pdf,png} (from results/confirm_analysis.json + raw cells)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.analyze_confirm import build_cells, load_all, vals, CIDS, ETAS, TS, RAE_ETAS

COL = {0.004: '#257de0', 0.016: '#f47230', 0.064: '#00b894',
       0.001: '#257de0'}
RCOL = {0.001: '#257de0', 0.004: '#f47230', 0.016: '#00b894'}
MK = dict(zip(CIDS, ['o', 's', 'D', '^', 'v', 'P']))
INK, MUTED, GRID = '#222222', '#6b6b6b', '#e4e4e4'


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def mci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    b = x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1)
    return x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


def main():
    cells = build_cells(load_all(), exclude=False)  # plot all runs; NA cells (binding analysis) drawn hollow
    na = build_cells(load_all())
    out = json.load(open('results/confirm_analysis.json'))
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    base = {'Adam-rotH (C1-C3)': np.concatenate([vals(cells[(c, 'adam_rotH', 0.064, 24000, 512)], 'At') for c in ['C1', 'C2', 'C3']]),
            'SGD-m (C1)': vals(cells[('C1', 'sgdm', 3.2, 6000, 512)], 'At')}
    for ax, (xf, xl, tl) in zip(axs[0, :2], [(lambda e, T: e * T, r'$\eta T$', r'(a) $\tilde A$ vs $\eta T$'),
                                             (lambda e, T: e * e * T, r'$\eta^2 T$', r'(b) $\tilde A$ vs $\eta^2 T$')]):
        for c in CIDS:
            xs, ys = [], []
            for e in ETAS:
                for T in TS:
                    m, lo, hi = mci(vals(cells[(c, 'adam', e, T, 512)], 'At'))
                    isna = na[(c, 'adam', e, T, 512)]['NA']
                    ax.errorbar(xf(e, T), m, yerr=[[m - lo], [hi - m]], fmt=MK[c], color=COL[e], ms=7 if isna else 6,
                                mfc='white' if isna else COL[e], mec=COL[e] if isna else 'white', mew=1.4 if isna else 0.8,
                                elinewidth=1, capsize=0, zorder=3)
                    xs.append(xf(e, T)); ys.append(m)
            o = np.argsort(xs)
            ax.plot(np.array(xs)[o], np.array(ys)[o], color=MUTED, lw=0.6, alpha=0.5, zorder=2)
        for i, (k, v) in enumerate(base.items()):
            ax.axhline(v.mean(), color=INK, lw=1.2, ls=['--', ':'][i], zorder=1)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale('log'); ax.set_xlabel(xl, color=INK); ax.set_ylabel(r'$\tilde A$ (feature alignment vs Haar null)', color=INK)
        ax.set_title(tl, fontsize=10, color=INK, loc='left'); style(ax)
    # legend handles
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[e], marker='o', ls='', label=fr'Adam $\eta$={e}') for e in ETAS]
    h += [Line2D([], [], color=MUTED, marker=MK[c], ls='', label=c) for c in CIDS]
    h += [Line2D([], [], color=MUTED, marker='s', mfc='white', ls='', label='NA cell (>25% excluded)')]
    h += [Line2D([], [], color=INK, ls=['--', ':'][i], label=k + f' ({v.mean():+.3f})') for i, (k, v) in enumerate(base.items())]
    axs[0, 0].legend(handles=h, fontsize=7, frameon=False, ncol=2, loc='upper left')
    # (c) z_phi vs eta^2 T
    ax = axs[0, 2]
    for c in CIDS:
        for e in ETAS:
            for T in TS:
                m, lo, hi = mci(vals(cells[(c, 'adam', e, T, 512)], 'z_phi'))
                ax.errorbar(e * e * T, m, yerr=[[m - lo], [hi - m]], fmt=MK[c], color=COL[e], ms=5,
                            mec='white', mew=0.8, elinewidth=1)
    for i, (lab, k) in enumerate([('Adam-rotH', ('adam_rotH', 0.064, 24000)), ('SGD-m', ('sgdm', 3.2, 6000))]):
        zz = np.concatenate([vals(cells[(c, *k, 512)], 'z_phi') for c in (['C1', 'C2', 'C3'] if i == 0 else ['C1'])])
        ax.axhline(np.nanmean(zz), color=INK, lw=1.2, ls=['--', ':'][i], label=f'{lab} ({np.nanmean(zz):+.2f})')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale('log'); ax.set_xlabel(r'$\eta^2 T$'); ax.set_ylabel(r'$z_\Phi$ (adaptive sharpness vs Haar frames)')
    ax.set_title(r'(c) mechanism proxy $z_\Phi$', fontsize=10, loc='left'); ax.legend(fontsize=7, frameon=False); style(ax)
    # (d) noise
    ax = axs[1, 0]
    P4 = out['P']['P4']
    labs = ['fresh batches\n(B=2048)', 'fixed batch\n(B=2048, no noise)']
    for i, kk in enumerate(['fresh', 'fixed']):
        s = P4[kk]
        ax.bar(i, s['mean'], width=0.5, color=['#257de0', '#f47230'][i])
        ax.errorbar(i, s['mean'], yerr=[[s['mean'] - s['ci95'][0]], [s['ci95'][1] - s['mean']]], color=INK, capsize=3)
        ax.text(i + 0.28, s['mean'] / 2, f"{s['mean']:+.3f}\n[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]", ha='left', va='center', fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=8); ax.set_xlim(-0.5, 1.9); ax.set_ylabel(r'$\tilde A$')
    ax.set_title(r'(d) noise dependence (C1, $\eta$=0.064, T=6000)', fontsize=10, loc='left'); style(ax)
    # (e) R-AE gap
    ax = axs[1, 1]
    for e in RAE_ETAS:
        for T in TS:
            c = out['P']['P5']['cells'][f'{e}_{T}']['gap']
            ax.errorbar(e * e * T, c['mean'], yerr=[[c['mean'] - c['ci95'][0]], [c['ci95'][1] - c['mean']]],
                        fmt='o', color=RCOL[e], ms=6, mec='white', mew=0.8)
    h = [Line2D([], [], color=RCOL[e], marker='o', ls='', label=fr'$\eta$={e}') for e in RAE_ETAS]
    ax.legend(handles=h, fontsize=7, frameon=False)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale('log'); ax.set_xlabel(r'$\eta^2 T$'); ax.set_ylabel('MS(Adam) - MS(Adam-rotH)')
    ax.set_title('(e) ReLU AE frame cost', fontsize=10, loc='left'); style(ax)
    # (f) clock exponent
    ax = axs[1, 2]
    P2 = out['P']['P2']
    per = P2['per_cfg']
    ax.scatter(range(6), [per[c] for c in CIDS], color='#257de0', s=40, zorder=3, label='per-config $\\hat a$')
    ax.axhspan(*P2['ci95'], color='#257de0', alpha=0.15, label=f"pooled $\\hat a$={P2['a_hat']:.2f} (95% CI)")
    ax.axhline(P2['a_hat'], color='#257de0', lw=1.2)
    ax.axhline(1, color=INK, ls=':', lw=1.2, label=r'$\eta T$ clock (a=1)')
    ax.axhline(2, color=INK, ls='--', lw=1.0, label=r'$\eta^2 T$ clock (a=2)')
    ax.set_xticks(range(6)); ax.set_xticklabels(CIDS); ax.set_ylabel(r'exponent $a$ in clock $\eta^a T$')
    ax.set_ylim(0.4, 3.6)
    ax.set_title('(f) fitted clock exponent', fontsize=10, loc='left'); ax.legend(fontsize=7, frameon=False); style(ax)
    fig.tight_layout()
    os.makedirs('results/figs', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'results/figs/confirm_fig1.{ext}', dpi=160)


if __name__ == '__main__':
    main()
