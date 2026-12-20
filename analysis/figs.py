"""Figures for Paper A and Paper B (PDF+PNG in results/figs)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.runner import load

F = 'results/figs'
os.makedirs(F, exist_ok=True)
C = {'sgdm': '#257de0', 'adam': '#f47230', 'adam_rotH': '#00b894', 'muon_polar': '#6a4ce2', 'signum': '#ec4647'}
LAB = {'sgdm': 'SGD-m', 'adam': 'Adam', 'adam_rotH': 'Adam-rotH', 'muon_polar': 'Muon-polar', 'signum': 'Signum'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                     'ytick.color': '#666666'})


def save(fig, name):
    fig.savefig(f'{F}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{F}/{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


def close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def figA():
    tuned = json.load(open('results/A/tuned.json'))
    P = json.load(open('results/A/prereg_A.json'))
    X = json.load(open('results/A/explore_A.json'))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    # (a) A vs absolute lr (tuning+eval seeds), frame tracking
    a0 = ax[0]
    cur = X['E1_lr_curve_tune_plus_eval']
    sg = [v['mean'] for k in ['sgdm:At', 'muon_polar:At'] for v in cur[k].values()]
    a0.axhspan(min(sg), max(sg), color='#cccccc', alpha=.5, lw=0)
    a0.text(3e-2, min(sg) - .02, 'SGD-m & Muon, all lrs', fontsize=7, color='#666666')
    for key, col, lab, hollow in [('adam:At', C['adam'], 'Adam', False), ('adam_rotH:At_R', C['adam'], "Adam-rotH, Adam's own frame", True),
                                  ('adam_rotH:At', C['adam_rotH'], 'Adam-rotH, neuron basis', False),
                                  ('signum:At', C['signum'], 'Signum', False)]:
        d = cur[key]; lrs = sorted(d, key=float)
        x = [float(l) for l in lrs]; y = [d[l]['mean'] for l in lrs]
        lo = [d[l]['mean'] - d[l]['ci95'][0] for l in lrs]; hi = [d[l]['ci95'][1] - d[l]['mean'] for l in lrs]
        a0.errorbar(x, y, yerr=[lo, hi], fmt='o' + ('--' if hollow else '-'), color=col, mfc='white' if hollow else col,
                    ms=4, lw=1.5, capsize=2, label=lab)
    a0.axhline(0, color='#666666', ls='--', lw=1)
    a0.set_xscale('log'); a0.set_xlabel('learning rate'); a0.set_ylabel('feature–neuron alignment Ã (0 = Haar null)')
    a0.set_title('(a) linear TMS: Adam makes a basis; lr sets its sign', fontsize=9, loc='left')
    a0.legend(fontsize=6.5, frameon=False, loc='upper left')
    # (b) time course at each lr (sequential blues) + long run
    a1 = ax[1]
    E = [json.loads(l) for l in open('results/A/eval/ltms__adam.jsonl')]
    lrs = sorted(set(r['lr'] for r in E))
    cols = ['#b7d4f5', '#86b6ec', '#5596e0', '#2a73c8', '#14509a']
    for lr, cc in zip(lrs, cols):
        v = [r for r in E if r['lr'] == lr]
        t = [l['t'] for l in v[0]['logs']]
        a1.plot(t, np.mean([[l['At'] for l in r['logs']] for r in v], 0), color=cc, lw=2, label=f'lr={lr:g}')
    for lr, d in X['E4_long_training_T24000'].items():
        a1.plot(d['t'], d['At'], color='#191919', lw=1.2, ls=':' if float(lr) < .03 else '-.')
        a1.text(d['t'][-1], d['At'][-1], f' {float(lr):g}, T=24k', fontsize=6.5, va='center', color='#191919')
    a1.axhline(0, color='#666666', ls='--', lw=1)
    a1.set_xscale('log'); a1.set_xlabel('step'); a1.set_ylabel('mean Ã (Adam)')
    a1.set_title('(b) dense early, slow drift to aligned', fontsize=9, loc='left')
    a1.legend(fontsize=6.5, frameon=False, loc='lower right')
    # (c) eps sweeps
    a2 = ax[2]
    pe = P['A1']['A-P6']['per_eps']
    eps = sorted(float(e) for e in pe)
    a2.errorbar(eps, [pe[f'{e:g}']['mean'] for e in eps],
                yerr=[[pe[f'{e:g}']['mean'] - pe[f'{e:g}']['ci95'][0] for e in eps], [pe[f'{e:g}']['ci95'][1] - pe[f'{e:g}']['mean'] for e in eps]],
                fmt='o-', color='#191919', ms=4, capsize=2, label='pre-registered (lr retuned per ε)')
    for lr0, cc in [('0.008', '#5596e0'), ('0.064', '#14509a')]:
        d = X['E2_eps_fixed_lr'][lr0]; ee = sorted(d, key=float)
        a2.errorbar([float(e) for e in ee], [d[e]['mean'] for e in ee],
                    yerr=[[d[e]['mean'] - d[e]['ci95'][0] for e in ee], [d[e]['ci95'][1] - d[e]['mean'] for e in ee]],
                    fmt='s--', color=cc, ms=3.5, capsize=2, label=f'exploratory, base lr {lr0}')
    a2.axhline(0, color='#666666', ls='--', lw=1)
    a2.set_xscale('log'); a2.set_xlabel('Adam ε'); a2.set_ylabel('Ã')
    a2.set_title('(c) ε → large removes the basis', fontsize=9, loc='left')
    a2.legend(fontsize=6.5, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.12))
    # (d) ReLU: MS vs lr, Adam vs Adam-rotH (both configs)
    a3 = ax[3]
    e6 = X['E6_relu_lr_curves']
    for c, ls, mk in [('rae', '-', 'o'), ('abs', '--', 's')]:
        for a in ['adam', 'adam_rotH']:
            d = e6[c][a]; lrs = sorted(d, key=float)
            a3.errorbar([float(l) for l in lrs], [d[l]['MS']['mean'] for l in lrs],
                        yerr=[[d[l]['MS']['mean'] - d[l]['MS']['ci95'][0] for l in lrs], [d[l]['MS']['ci95'][1] - d[l]['MS']['mean'] for l in lrs]],
                        fmt=mk + ls, color=C[a], mfc='white' if a == 'adam_rotH' else C[a], ms=4, capsize=2, lw=1.4,
                        label=f"{c.upper()} {LAB[a]}")
    a3.set_xscale('log'); a3.set_xlabel('learning rate'); a3.set_ylabel('raw neuron monosemanticity MS (final)')
    a3.set_title("(d) ReLU: Adam's frame lowers MS at small lr", fontsize=9, loc='left')
    a3.legend(fontsize=6.5, frameon=False, loc='upper left')
    fig.tight_layout()
    save(fig, 'paperA_fig1')

    # supplementary: tuned-lr strip plot (pre-registered readout) and ReLU scatter
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    a0 = ax[0]
    order = [('sgdm', 'At'), ('muon_polar', 'At'), ('adam_rotH', 'At'), ('adam_rotH', 'At_R'), ('adam', 'At'), ('signum', 'At')]
    labels = ['SGD-m', 'Muon', 'rotH\n(neuron)', 'rotH\n(R frame)', 'Adam', 'Signum']
    rng = np.random.default_rng(0)
    for i, (a, k) in enumerate(order):
        rs = [r for r in load(f'results/A/eval/ltms__{a}.jsonl') if close(r['lr'], tuned['ltms'][a]['lr'])]
        v = np.array([r['logs'][-1][k] for r in rs])
        a0.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=9, facecolor='none' if k == 'At_R' else C[a], edgecolor=C[a], alpha=.7, lw=.8)
        se = v.std(ddof=1) / np.sqrt(len(v))
        a0.errorbar(i + .3, v.mean(), yerr=1.96 * se, fmt='o', color='#191919', ms=4, capsize=2)
    a0.axhline(0, color='#666666', ls='--', lw=1)
    a0.set_xticks(range(len(order))); a0.set_xticklabels(labels, fontsize=7)
    a0.set_ylabel('Ã at each arm\'s tuned lr'); a0.set_title('pre-registered readout (tuned lr, 32 seeds)', fontsize=9, loc='left')
    a2 = ax[1]
    Ls = tuned['rae']['Lstar']
    for a in ['sgdm', 'adam', 'adam_rotH', 'muon_polar']:
        rs = load(f'results/A/eval/rae__{a}.jsonl')
        pts = [(r['logs'][-1]['loss'], r['logs'][-1]['MS'], r['logs'][-1]['nrep']) for r in rs
               if np.isfinite(r['logs'][-1]['MS']) and np.isfinite(r['logs'][-1]['loss'])]
        xs, ys, ss = zip(*pts)
        a2.scatter(xs, ys, s=np.array(ss) * 0.8, facecolor='none' if a == 'adam_rotH' else C[a], edgecolor=C[a], alpha=.55, lw=.8, label=LAB[a])
    a2.axvline(Ls, color='#666666', ls=':', lw=1)
    a2.set_xscale('log'); a2.set_xlabel('final probe loss'); a2.set_ylabel('raw MS')
    a2.set_title('R-AE, all eval runs (size = #represented)', fontsize=9, loc='left')
    a2.legend(fontsize=7, frameon=False)
    fig.tight_layout(); save(fig, 'paperA_supp_tuned_and_relu')


def figA_old_supp():
    P = json.load(open('results/A/prereg_A.json'))
    # supplementary: A vs lr per arm, and time course
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for a, d in P['A1']['per_lr'].items():
        ms = sorted(d, key=float)
        ax[0].errorbar([float(m) for m in ms], [d[m]['mean'] for m in ms],
                       yerr=[[d[m]['mean'] - d[m]['ci95'][0] for m in ms], [d[m]['ci95'][1] - d[m]['mean'] for m in ms]],
                       fmt='o-', color=C[a], label=LAB[a], ms=3, lw=1.5, capsize=2)
    ax[0].set_xscale('log', base=2); ax[0].axhline(0, color='#666', ls='--', lw=1)
    ax[0].set_xlabel('lr / tuned lr'); ax[0].set_ylabel('Ã (linear TMS)'); ax[0].legend(fontsize=7, frameon=False)
    for a, d in P['A1']['timecourse'].items():
        ax[1].plot(d['t'], d['At'], color=C[a], lw=2, label=LAB[a])
    ax[1].axhline(0, color='#666', ls='--', lw=1); ax[1].set_xlabel('step'); ax[1].set_ylabel('mean Ã')
    fig.tight_layout(); save(fig, 'paperA_lr_time')

    # ReLU per-lr curves (both configs)
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.5))
    for i, c in enumerate(['rae', 'abs']):
        pl = P['A2'][c]['per_lr']
        for a, d in pl.items():
            ms = sorted(d, key=float)
            x = [float(m) for m in ms]
            ax[i, 0].plot(x, [d[m]['MS_final'] for m in ms], 'o-', color=C[a], label=LAB[a], ms=3)
            ax[i, 1].plot(x, [d[m]['dead_final'] for m in ms], 'o-', color=C[a], ms=3)
            ax[i, 2].plot(x, [d[m]['nrep_final'] for m in ms], 'o-', color=C[a], ms=3)
        for j, t in enumerate(['final MS', 'dead fraction', '#represented features']):
            ax[i, j].set_xscale('log', base=2); ax[i, j].set_title(f'{c.upper()}: {t}', fontsize=9, loc='left')
            ax[i, j].set_xlabel('lr / tuned lr')
        ax[i, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); save(fig, 'paperA_relu_perlr')


BC = {'sgd': '#257de0', 'adam': '#f47230', 'polar': '#191919', 'muon_ns5': '#6a4ce2', 'normsgd': '#00b894',
      'kaon_chaos': '#ec4647', 'kaon_iid': '#ee7fac', 'freon_0.25': '#008a17', 'freon_0.75': '#f2a600'}
BL = {'sgd': 'SGD', 'adam': 'Adam', 'polar': 'Polar (Muon, exact)', 'muon_ns5': 'Muon-NS5', 'normsgd': 'NormSGD',
      'kaon_chaos': 'Kaon-chaos', 'kaon_iid': 'Kaon-iid', 'freon_0.25': 'Freon c=.25', 'freon_0.75': 'Freon c=.75'}


def figB():
    sel = json.load(open('results/B/selected.json'))
    P = json.load(open('results/B/prereg_B.json'))
    c = 'G1'
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[1, 1.2, 1]))
    for a, x in sel[c]['arms'].items():
        rs = load(f'results/B/eval/{c}__{a}.jsonl')
        rl = [r for r in rs if close(r['lr'], x['loss_lr'])]
        t = [l['t'] for l in rl[0]['logs']]
        ax[0].plot(t, np.mean([[l['Lpi'] for l in r['logs']] for r in rl], 0), color=BC[a], lw=1.6, label=BL[a])
        rt = [r for r in rs if close(r['lr'], x['tail_lr'])]
        bands = rt[0]['bands']
        xs = [np.sqrt(b[0][0] * b[0][1]) for b in bands]
        ys = np.mean([[b[1] for b in r['bands']] for r in rt], 0)
        ax[1].plot(xs, ys, 'o-', color=BC[a], lw=1.6, ms=3, label=BL[a])
    ax[0].set_yscale('log'); ax[0].set_xlabel('step'); ax[0].set_ylabel('population loss L_π (loss-tuned lr)')
    ax[0].set_title('(a) average loss', fontsize=9, loc='left')
    ax[1].set_xscale('log'); ax[1].set_xlabel('class frequency rank'); ax[1].set_ylabel('recall (tail-tuned lr)')
    ax[1].set_title('(b) recall by frequency band', fontsize=9, loc='left')
    ax[1].legend(fontsize=6.5, frameon=False, ncol=1, loc='lower left')
    rec = P['G1']['recovery_vs_sgd']
    arms = ['normsgd', 'freon_0.25', 'muon_ns5', 'kaon_chaos', 'kaon_iid', 'freon_0.75', 'adam']
    for i, a in enumerate(arms):
        r = rec[a]
        ax[2].errorbar(r['mean'], i, xerr=[[r['mean'] - r['ci95'][0]], [r['ci95'][1] - r['mean']]], fmt='o',
                       color=BC[a], capsize=2)
    ax[2].set_yticks(range(len(arms))); ax[2].set_yticklabels([BL[a] for a in arms], fontsize=7)
    ax[2].axvline(0, color='#666', ls='--', lw=1); ax[2].axvline(1, color='#191919', ls='--', lw=1)
    ax[2].set_xlabel('tail-gain recovery ρ (0 = SGD, 1 = Polar)')
    ax[2].set_title('(c) what recovers Muon\'s tail gain?', fontsize=9, loc='left')
    fig.tight_layout(); save(fig, 'paperB_supp_B1_G1')

    # heat-ish table across configs: TR per arm per config
    fig, axx = plt.subplots(figsize=(7, 3))
    confs = ['OR', 'G2', 'G1', 'G4', 'G3']
    arms = list(BL)
    M = np.array([[P[cc]['per_arm'][a]['TR']['mean'] for a in arms] for cc in confs])
    im = axx.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(confs)):
        for j in range(len(arms)):
            axx.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7,
                     color='white' if M[i, j] > .6 else '#191919')
    axx.set_xticks(range(len(arms))); axx.set_xticklabels([BL[a] for a in arms], rotation=35, ha='right', fontsize=7)
    names = {'OR': 'ORTH N=64 α=1', 'G1': 'GAUSS N=256 α=1', 'G2': 'GAUSS N=128 α=1', 'G3': 'GAUSS N=256 α=1.5',
             'G4': 'GAUSS N=128 α=1.5'}
    axx.set_yticks(range(len(confs))); axx.set_yticklabels([f"{names[cc]} (T={P[cc]['T']})" for cc in confs], fontsize=7)
    axx.set_title('tail recall (ranks > N/2), tail-tuned lr, 8 eval seeds', fontsize=9, loc='left')
    fig.colorbar(im, ax=axx, fraction=.03)
    fig.tight_layout(); save(fig, 'paperB_tr_table')


def figB_v2():
    """Paper B Figure 1: B1 G3 band recall (T=500, pre-registered), B2 time-to-tail (G1, G3), B2 TR curves G3."""
    sel = json.load(open('results/B/selected.json'))
    sys.path.insert(0, '.')
    from scripts.run_B2 import tau50
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    c = 'G3'
    for a, x in sel[c]['arms'].items():
        rt = [r for r in load(f'results/B/eval/{c}__{a}.jsonl') if close(r['lr'], x['tail_lr'])]
        xs = [np.sqrt(b[0][0] * b[0][1]) for b in rt[0]['bands']]
        ax[0].plot(xs, np.mean([[b[1] for b in r['bands']] for r in rt], 0), 'o-', color=BC[a], lw=1.5, ms=3, label=BL[a])
    ax[0].set_xscale('log'); ax[0].set_xlabel('class frequency rank'); ax[0].set_ylabel('recall at T=500')
    ax[0].set_title('(a) B1, N=256 α=1.5, B1-grid-tuned lr', fontsize=9, loc='left')
    ax[0].legend(fontsize=6.5, frameon=False, loc='lower left')
    arms = list(BL)
    for k, (cc, mk, off) in enumerate([('G1', 'o', -0.15), ('G3', 's', 0.15)]):
        for i, a in enumerate(arms):
            rs = load(f'results/B2/eval/{cc}__{a}.jsonl')
            t = np.array([tau50(r) for r in rs], float)
            lt = np.log(t); se = lt.std(ddof=1) / np.sqrt(len(lt))
            ax[1].errorbar(np.exp(lt.mean()), i + off, xerr=[[np.exp(lt.mean()) - np.exp(lt.mean() - 1.96 * se)],
                                                             [np.exp(lt.mean() + 1.96 * se) - np.exp(lt.mean())]],
                           fmt=mk, color=BC[a], mfc=BC[a] if cc == 'G1' else 'white', capsize=2, ms=5,
                           label=('α=1 (G1)' if cc == 'G1' else 'α=1.5 (G3)') if i == 0 else None)
    ax[1].set_yticks(range(len(arms))); ax[1].set_yticklabels([BL[a] for a in arms], fontsize=7)
    ax[1].set_xlabel('steps until tail recall ≥ 0.5 (τ50, geo-mean, 95% CI)')
    ax[1].set_title('(b) B2: time-to-tail, wide lr grids, N=256', fontsize=9, loc='left')
    leg = ax[1].legend(fontsize=7, frameon=False, loc='lower right')
    for h in leg.legend_handles:
        h.set_color('#191919')
    for a in ['sgd', 'adam', 'polar', 'normsgd', 'kaon_iid', 'freon_0.75']:
        rs = load(f'results/B2/eval/G3__{a}.jsonl')
        t = [l['t'] for l in rs[0]['logs']]
        ax[2].plot(t, np.mean([[l['TR'] for l in r['logs']] for r in rs], 0), color=BC[a], lw=1.8, label=BL[a])
    ax[2].set_xlim(0, 500); ax[2].axhline(.5, color='#666', ls=':', lw=1)
    ax[2].set_xlabel('step'); ax[2].set_ylabel('tail recall (ranks > N/2)')
    ax[2].set_title('(c) B2, N=256 α=1.5, per-arm tuned lr', fontsize=9, loc='left')
    ax[2].legend(fontsize=6.5, frameon=False, loc='lower right')
    fig.tight_layout(); save(fig, 'paperB_fig1')


if __name__ == '__main__':
    which = sys.argv[1:] or ['A', 'B']
    if 'A' in which:
        figA()
        figA_old_supp()
    if 'B' in which:
        figB()
        figB_v2()
