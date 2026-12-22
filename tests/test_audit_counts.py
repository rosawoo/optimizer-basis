"""Automated count, uniqueness and table-recreation checks for the eta-T sweep (Study 2).
Recreates the 'all nine cells' table (logged A, final log entry of each run) from the raw logs
results/confirm/*.jsonl and compares it with the values printed in the manuscript."""
import glob, json, os, re
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
if not os.path.exists(os.path.join(ROOT, 'results/confirm')):
    pytest.skip('raw logs not present', allow_module_level=True)


def raw_runs():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'results/confirm/C*.jsonl'))):
        for l in open(p):
            r = json.loads(l)
            rows.append(dict(cid=r['cid'], arm=r['arm'] + ('_rotH' if r['rot'] else '') + ('_fixed' if r['fixed'] else ''),
                             B=r['cfg']['B'], T=r['cfg']['T'], lr=r['lr'], seed=r['seed'], At=r['logs'][-1]['At']))
    return pd.DataFrame(rows)


def test_counts_and_uniqueness():
    d = raw_runs()
    assert len(d) == 720
    assert not d.duplicated(['cid', 'arm', 'B', 'T', 'lr', 'seed']).any()
    g = d[(d.arm == 'adam') & (d.B == 512)]
    assert len(g) == 648
    cells = g.groupby(['cid', 'lr', 'T']).size()
    assert len(cells) == 54 and set(cells) == {12}
    assert sorted(g.seed.unique()) == list(range(3000, 3012))
    ctl = d.drop(g.index)
    assert ctl.groupby(['arm', 'B']).size().to_dict() == {('adam', 2048): 12, ('adam_fixed', 2048): 12,
                                                          ('adam_rotH', 512): 36, ('sgdm', 512): 12}
    audit = pd.read_csv(os.path.join(ROOT, 'results/audit/confirm_runs.csv'))
    assert len(audit) == 720 and not audit.duplicated(['cid', 'arm', 'B', 'lr', 'T', 'seed']).any()


def test_cells_table_matches_manuscript():
    d = raw_runs()
    g = d[(d.arm == 'adam') & (d.B == 512)].groupby(['lr', 'T', 'cid']).At.mean()
    tex = open(os.path.join(ROOT, 'paper/main.tex')).read()
    if '\\label{tab:cells}' not in tex:
        # The nine-cell table was moved out of the paper; check the reversal
        # contrast the paper reports from the same cell means instead.
        cids = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
        rev = sum(g[(0.064, 24000, c)] - g[(0.004, 1500, c)] for c in cids) / 6
        assert f'+{rev:.3f}' in tex, rev
        return
    i = tex.index('\\label{tab:cells}')
    block = tex[i:tex.index('\\bottomrule', i)]
    if '\\input{tab_cells_rows}' in block:
        block = open(os.path.join(ROOT, 'paper/tab_cells_rows.tex')).read()
    n = 0
    for line in block.splitlines():
        m = re.match(r'\((0\.\d+), ([\d.]+)k\)\s*&(.*)\\\\', line.strip())
        if not m:
            continue
        lr, T = float(m.group(1)), int(float(m.group(2)) * 1000)
        vals = [float(v.replace('$', '').replace('+', '')) for v in m.group(3).split('&')]
        for cid, v in zip(['C1', 'C2', 'C3', 'C4', 'C5', 'C6'], vals):
            assert abs(g[(lr, T, cid)] - v) < 6e-4, (lr, T, cid, g[(lr, T, cid)], v)
            n += 1
    assert n == 54


def test_config_table_matches_audit():
    a = raw_runs()
    g = a[(a.arm == 'adam') & (a.B == 512)]
    tex = open(os.path.join(ROOT, 'paper/main.tex')).read()
    i = tex.index('\\label{tab:configs_full}')
    block = tex[i:tex.index('\\bottomrule', i)]
    cid, n = None, 0
    for line in block.splitlines():
        m = re.match(r'(C\d)?\s*&.*?&\s*(low|high)\s*&\s*\$([+-][\d.]+)', line.strip())
        if not m:
            continue
        cid = m.group(1) or cid
        lr, T = (0.004, 1500) if m.group(2) == 'low' else (0.064, 24000)
        v = g[(g.cid == cid) & (g.lr == lr) & (g['T'] == T)].At.mean()
        assert abs(v - float(m.group(3))) < 6e-4, (cid, m.group(2), v, m.group(3))
        n += 1
    assert n == 12
