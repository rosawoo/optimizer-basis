import sys, numpy as np, json
sys.path.insert(0,'.')
from src.runner import load
from src.optimizers import lr_factor
R='results/A'
def cum(T):
    f=np.array([lr_factor(t,T) for t in range(1,T+1)]); return np.cumsum(f), np.cumsum(f**2)
rows=[]
for path in [f'{R}/eval/ltms__adam.jsonl',f'{R}/tune/ltms__adam.jsonl',f'{R}/x_long/ltms__adam.jsonl', f'{R}/x_eps/ltms__adam__lr0.064__eps1e-08.jsonl',f'{R}/x_eps/ltms__adam__lr0.008__eps1e-08.jsonl']:
    rs=load(path)
    for lr in sorted(set(r['lr'] for r in rs)):
        v=[r for r in rs if r['lr']==lr]; T=v[0]['cfg']['T']; c1,c2=cum(T)
        ts=[l['t'] for l in v[0]['logs']]
        A=np.array([[r['logs'][i]['At'] for i in range(len(ts))] for r in v]).mean(0)
        L=np.array([[r['logs'][i]['loss'] for i in range(len(ts))] for r in v]); L=np.median(L,0)
        for i,t in enumerate(ts):
            rows.append((path.split('/')[2],lr,T,t,lr*c1[t-1],lr**2*c2[t-1],A[i],L[i]))
rows=np.array(rows,dtype=object)
# collapse quality: bin by log x, compute within-bin variance of A relative to total, for x=eta t and eta^2 t
for name,col in [('eta*t',4),('eta^2*t',5),('t',3)]:
    x=np.log10(rows[:,col].astype(float)); A=rows[:,6].astype(float)
    sel=rows[:,3].astype(int)>=500
    x,A=x[sel],A[sel]
    bins=np.linspace(x.min(),x.max(),25); idx=np.digitize(x,bins)
    w=sum(((A[idx==b]-A[idx==b].mean())**2).sum() for b in set(idx))
    print(name,'unexplained frac',w/((A-A.mean())**2).sum())
for r in rows:
    if r[3] in (500,1000,3000,6000,12000,24000): print(r[0][:6],r[1],r[2],r[3],'%.2f %.4f %.3f %.4f'%(r[4],r[5],r[6],r[7]))
