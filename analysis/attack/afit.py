import sys, numpy as np
sys.path.insert(0,'.')
from src.runner import load
R='results/A'
pts=[]
for p in [f'{R}/eval/ltms__adam.jsonl',f'{R}/x_long/ltms__adam.jsonl',f'{R}/tune/ltms__adam.jsonl']:
    for r in load(p):
        if r['lr']<=0.064: pts.append((r['lr'],r['cfg']['T'],r['logs'][-1]['At'],r['seed']))
pts=np.array(pts)
def sse(a,P):
    x=a*np.log(P[:,0])+np.log(P[:,1]); y=P[:,2]
    c=np.polyfit(x,y,3); return ((np.polyval(c,x)-y)**2).sum()
A=np.linspace(0.5,3.5,121)
def best(P): return A[np.argmin([sse(a,P) for a in A])]
print('a_hat',best(pts))
rng=np.random.default_rng(0); seeds=np.unique(pts[:,3]); bs=[]
for _ in range(300):
    s=rng.choice(seeds,len(seeds)); P=np.concatenate([pts[pts[:,3]==q] for q in s]); bs.append(best(P))
print(np.quantile(bs,[.025,.975]))
