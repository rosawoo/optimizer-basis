import sys, numpy as np, torch
sys.path.insert(0, '/home/user/optimizer-basis')
from src.tms import Cfg, haar, sample, effective, forward, loss_per_model, init_params, fl_stat, fl_null, atilde
from src.optimizers import StackedOpt, lr_factor
torch.set_num_threads(1)
def train(cfg, arm, lrs, seeds):
    K=len(seeds); P,isM,R=init_params(cfg,seeds,False); opt=StackedOpt(arm,P,isM,torch.tensor(lrs))
    gen=torch.Generator().manual_seed(77)
    for t in range(1,cfg.T+1):
        x=sample(cfg,K,cfg.B,gen); E=effective(cfg,P,R); _,y=forward(cfg,E,x)
        gs=torch.autograd.grad(loss_per_model(cfg,y,x).sum(),P); opt.step(gs,lr_factor(t,cfg.T))
    return [p.detach() for p in P]
def phi_stats(cfg, W, b, gen, nprobe=8192, nrot=64):
    K,m,n=W.shape; x=sample(cfg,K,nprobe,torch.Generator().manual_seed(999))
    h=W@x; pre=W.transpose(1,2)@h+b; y=torch.relu(pre)
    I=(cfg.imp**torch.arange(n,dtype=W.dtype)).view(1,-1,1)
    r=2*I*(y-x)*(pre>0)  # (K,n,B)
    Wr=W@r                # (K,m,B)
    # per-sample G_s[:,k] = h * r_k + Wr * x_k  -> (K,B,m,n)
    G=h.transpose(1,2)[:,:,:,None]*r.transpose(1,2)[:,:,None,:]+Wr.transpose(1,2)[:,:,:,None]*x.transpose(1,2)[:,:,None,:]
    M=torch.einsum('kbjn,kbln->knjl',G,G)/nprobe   # (K,n,m,m)
    def phi(Q):  # Q (K,m,m)
        d=torch.einsum('kja,knab,kjb->knj',Q,M,Q).clamp_min(0)
        return d.sqrt().sum((1,2))
    p0=phi(torch.eye(m).expand(K,m,m)); pn=torch.stack([phi(haar(K,m,gen)) for _ in range(nrot)])
    return ((p0-pn.mean(0))/pn.std(0)).tolist(), (p0/pn.mean(0)-1).tolist()
S=list(range(5000,5008)); cfg=Cfg(n=40,m=10)
for arm,lr in [('adam',0.002),('adam',0.016),('adam',0.064),('adam',0.128),('sgdm',3.2),('signum',0.004)]:
    W,b=train(cfg,arm,[lr]*8,S)
    z,rel=phi_stats(cfg,W,b,torch.Generator().manual_seed(1))
    FL,_=fl_stat(W); At=atilde(FL,fl_null(W,torch.Generator().manual_seed(2)))
    print(arm,lr,'z(Phi)=%.2f rel=%+.4f At=%+.3f'%(np.mean(z),np.mean(rel),At.mean()), 'corr(rel,At)=%.2f'%np.corrcoef(rel,At.tolist())[0,1],flush=True)
# init
P,_,_=init_params(cfg,S,False); z,rel=phi_stats(cfg,P[0].detach(),P[1].detach(),torch.Generator().manual_seed(1)); print('init z=%.2f rel=%+.4f'%(np.mean(z),np.mean(rel)))
