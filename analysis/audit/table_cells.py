"""Regenerates the 'all nine cells' table of the eta-T sweep from the raw logs (final logged A of each run).
Usage: python analysis/audit/table_cells.py > paper/tab_cells_rows.tex"""
import glob, json
import pandas as pd

rows = []
for p in sorted(glob.glob('results/confirm/C*__adam__T*.jsonl')):
    for l in open(p):
        r = json.loads(l)
        if r['cfg']['B'] == 512 and not r['rot'] and not r['fixed']:
            rows.append(dict(cid=r['cid'], lr=r['lr'], T=r['cfg']['T'], At=r['logs'][-1]['At']))
g = pd.DataFrame(rows).groupby(['lr', 'T', 'cid']).At.mean().unstack()
for (lr, T), r in g.iterrows():
    print(f'({lr:g}, {T / 1000:g}k) & ' + ' & '.join(f'${v:+.3f}$' for v in r.values) + '\\\\')
