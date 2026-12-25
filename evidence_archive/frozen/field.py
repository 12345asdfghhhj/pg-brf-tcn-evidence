"""Astra R2 (AFR): issued regional field transport + history-conditioned envelope/ramp decoder.
Model input: x[B,96,15], f[B,96,5], w[B,24,8] (see r1 protocol); output nameplate fractions[B,96].
No import of original model during inference. Fixed one seed; numpy preparation and torch inference.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import sys,time,hashlib,json,platform

import numpy as np,torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
def prep(x,f,w,abl='full'):
    # Spatial fields have fixed source order; DSWRF in W/m2, hourly mean. 
    x=np.asarray(x,'f4'); f=np.asarray(f,'f4'); s=np.maximum(f[:,:,4],0); q=np.maximum(np.asarray(w,'f4'),0)/1000
    sh=s.reshape(-1,24,4).mean(-1); kt=np.clip(q/np.maximum(sh[:,:,None],.10),0,1.6)
    if abl=='no_spatial':kt=np.repeat(kt.mean(2,keepdims=True),8,axis=2)
    # offsets -1/0/+1 on the known 00Z forecast; past/future hours of issued run, not observations.
    km=np.concatenate([kt[:,:1],kt[:,:-1]],1); kp=np.concatenate([kt[:,1:],kt[:,-1:]],1)
    h=x[:,:,:5]; ok=x[:,:,5:10]; ps=x[:,:,14]; day=ps>.1
    if abl=='no_history':h=np.zeros_like(h);ok=np.zeros_like(ok)
    def hr(n,k):
        v=h[:,-n:,k]; m=(ok[:,-n:,k]>.5)*day[:,-n:]; return (v*m).sum(1)/np.maximum(m.sum(1),1)
    def mx(k):return np.max(h[:,:,k]*(ok[:,:,k]>.5)*day,1)
    gd=(ok[:,:,0]>.5)&(ok[:,:,1]>.5)&(h[:,:,1]>.09)&day
    eta=((np.where(gd,h[:,:,0]*h[:,:,1],0)).sum(1)+1.2*.8)/((np.where(gd,h[:,:,1]**2,0)).sum(1)+1.2)
    pc=np.clip((np.where((ok[:,:,0]>.5)&day,h[:,:,0]*ps,0).sum(1)+.6)/(np.where((ok[:,:,0]>.5)&day,ps**2,0).sum(1)+1),.08,1.4)
    reg=np.stack([np.clip(eta,0,1.6),pc,mx(0),mx(1),hr(8,0),hr(24,0),hr(96,0),hr(8,1),hr(24,1),hr(96,1),hr(24,2),hr(96,2),hr(24,3),hr(96,4),((ok[:,:,0]>.5)*day).mean(1),((ok[:,:,1]>.5)*day).mean(1)],1)
    # exact prior-day alignment: last available past center is issue-2h; last seven targets lack prior-day telemetry.
    ids=np.arange(96)+7
    prev=np.clip(ids,0,95); mask=(ids<96)[None,:]; pp=h[:,prev,0]; po=h[:,prev,1]; po2=h[:,prev,2]; pvok=(ok[:,prev,0]>.5)&mask; iok=(ok[:,prev,1]>.5)&mask
    prior=np.where(pvok,pp,s*pc[:,None]); trend=np.concatenate([np.zeros_like(prior[:,:1]),np.diff(prior,axis=1)],1)
    pf=np.stack([prior,np.where(iok,po,0),np.where((ok[:,prev,2]>.5)&mask,po2,0),pvok.astype('f4'),iok.astype('f4'),trend],-1)
    sh2=s.reshape(-1,24,4); rise=np.concatenate([np.diff(sh,axis=1),sh[:,-1:]-sh[:,-2:-1]],1)
    hw=np.stack([sh,sh2.max(-1)-sh2.min(-1),rise,q.mean(-1)],-1)
    field=np.concatenate([kt,km-kt,kp-kt,hw],-1)
    return tuple(torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)) for a in (field,reg,pf,f))
class Net(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(16,d),nn.SiLU(),nn.Linear(d,d))
        self.obs=nn.Linear(28,d)
        self.t1=nn.Conv1d(d,d,3,padding=1)
        self.t2=nn.Conv1d(d,d,3,padding=3,dilation=3)
        self.flow=nn.Linear(d,24)
        self.quarter=nn.Sequential(nn.Linear(d+5+6+3,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,4))
        nn.init.zeros_(self.quarter[-1].weight); nn.init.zeros_(self.quarter[-1].bias)
    def forward(self,a,r,p,f):
        s=f[:,:,4].clamp(0,1); h=F.silu(self.obs(a)+self.state(r)[:,None])
        u=h.transpose(1,2);u=u+F.silu(self.t1(u)); u=u+F.silu(self.t2(u)); z=u.transpose(1,2)
        q=a[:,:,:8]; bank=torch.cat((q,q+a[:,:,8:16],q+a[:,:,16:24]),2)
        eff=(self.flow(z).softmax(-1)*bank).sum(-1).repeat_interleave(4,1)
        base=s*eff*r[:,:1];clear=s*r[:,1:2]; lag=p[:,:,0]
        b=torch.stack((base,clear,lag),2)
        v=self.quarter(torch.cat((z.repeat_interleave(4,1),f,p,b),2))
        # Convex interpolation + bounded signed shape residual; flexible amplitude independent of simply moving the peak.
        pred=(v[:,:,:3].softmax(2)*b).sum(2)+.65*torch.sqrt(s.clamp_min(1e-6))*torch.tanh(v[:,:,3])
        return torch.where(s>0,pred.clamp(0,1.05),0.)
def predict(x,f,w,path):
    ck=torch.load(path,map_location='cpu',weights_only=True); net=Net(ck['width']); net.load_state_dict(ck['weights']);net.eval()
    with torch.inference_mode():return net(*prep(x,f,w,ck['ablation'])).numpy()
def loss(p,y,s,peak):
    m=(s>.05).float(); yy=torch.where(m.bool(),y,0.); pp=torch.where(m.bool(),p,0.)
    rm=((p-y).square()*(.05+m)).sum()/((.05+m).sum())
    ramp=F.smooth_l1_loss(torch.diff(p,dim=1),torch.diff(y,dim=1),beta=.12)
    hi=F.smooth_l1_loss(pp.amax(1),yy.amax(1),beta=.16)
    # mean amplitude over highest 4 quarter-hour points dampens a lone spike; thresholds use training labels only.
    top=F.smooth_l1_loss(torch.topk(pp,4).values.mean(1),torch.topk(yy,4).values.mean(1),beta=.16)
    return rm+.10*ramp+(.17*(.4*hi+.6*top) if peak else 0.)
def sc(v):return .60*v['day_nrmse']/.248642+.25*v['peak_mae_kw']/655.425+.15*v['peak_time_mae_min']/162.76
def feed(net,t,ids):
    return net(*(ar[ids] for ar in t))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,obj):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def train(d,ab,tr,vl,D,epochs,tag):
    import protocol as P
    x,f,w,y,st,c,t,rows=D
    xx=prep(x,f,w,ab); yy=torch.from_numpy(y.astype('f4'))
    torch.manual_seed(42);rng=np.random.default_rng(42);net=Net(d);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    best=9.; bestep=0; bestw=None;log=[];tic=time.perf_counter()
    for ep in range(1,epochs+1):
        net.train()
        for b in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/64))):
            p=feed(net,xx,b); total=loss(p,yy[b],xx[3][b,:,4],ab!='no_peak')
            opt.zero_grad();total.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
        if len(vl):
            net.eval()
            with torch.inference_mode():pred=torch.cat([feed(net,xx,b) for b in np.array_split(vl,int(np.ceil(len(vl)/96)))]).numpy()
            met=P.metrics(pred,y[vl],st[vl],c[vl],f[vl])['macro']; score=sc(met);log.append({'epoch':ep,'score':score,'macro':met})
            if score<best:
                best=score;bestep=ep;bestw={k:v.detach().clone() for k,v in net.state_dict().items()}
            if ep-bestep>=8:break
        else:bestep=ep
    if bestw:net.load_state_dict(bestw)
    pth=HERE/(tag+'.pt')
    with pth.open('xb') as of:torch.save(dict(width=d,ablation=ab,weights=net.state_dict()),of)
    rec=dict(width=d,ablation=ab,run=tag,epoch=bestep,actual_epochs=ep,seconds=time.perf_counter()-tic,parameter_count=sum(p.numel() for p in net.parameters()),bytes=pth.stat().st_size,sha256=sha(pth),validation_score=best if len(vl) else None,log=log)
    js(tag+'.json',rec);print(tag,bestep,rec['parameter_count'],rec['seconds'],best,flush=True)
    return rec
def main():
    import protocol as P
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    stage=sys.argv[1];D=P.dataset('develop' if stage=='develop' else 'finalize');x,f,w,y,s,c,t,row=D; cold=np.isin(s,P.SITE_HOLD); fe=np.datetime64('2025-02-01');ma=np.datetime64('2025-03-01');de=np.timedelta64(26,'h'); early=np.flatnonzero((t+de<=fe)&~cold);val=np.flatnonzero((t>=fe)&(t+de<=ma)&~cold)
    if stage=='develop':
        assert len(early)==1523 and len(val)==407
        js('FREEZE_PREFIT.json',dict(widths=[8,16,40],max_epochs=45,patience=8,seed=42,criterion='0.60*macro normalized RMSE ratio + 0.25*macro peak height MAE ratio + 0.15*macro peak time MAE ratio; Feb only, choose smallest width within 0.5% of min.',ablation=['no_spatial','no_history','no_peak'],march='historical exploratory only; never tune on March',seed_stability='one fixed seed',inputs='R1 whitelist only; delayed actuals, calendar/elevation, 00UTC prior issued GFS',source_sha=sha(__file__),R1_protocol_sha=sha(P.__file__),source_rows_sha=hashlib.sha256(row[early].astype('<i8').tobytes()).hexdigest(),val_sha=hashlib.sha256(row[val].astype('<i8').tobytes()).hexdigest()))
        records=[train(d,'full',early,val,D,45,'dev_'+str(d)) for d in (8,16,40)]
        low=min(a['validation_score'] for a in records);chosen=min((r for r in records if r['validation_score']<=1.005*low),key=lambda x:x['width'])
        d=chosen['width']; ep=chosen['epoch'];js('MODEL_FREEZE.json',dict(width=d,epoch=ep,dev_weights_hash=chosen['sha256'],criterion=chosen['validation_score'],family=[(r['width'],r['epoch'],r['validation_score']) for r in records],ablation_training='same epochs as chosen model',march_use='exploratory only'))
        return
    assert stage=='evaluate'
    rec=json.loads((HERE/'MODEL_FREEZE.json').read_text()); d,ep=rec['width'],rec['epoch']
    tr=np.flatnonzero((t+de<=ma)&~cold);md=np.flatnonzero(t>=ma)
    assert len(tr)==1930 and len(md)==426
    outs={}
    for ab in ('full','no_spatial','no_history','no_peak'):
        tag='r2_'+ab; rr=train(d,ab,tr,[],D,ep,tag);path=HERE/(tag+'.pt');pp=predict(x[md],f[md],w[md],path)
        aux={}
        for name,b in [('seen',~cold[md]),('held',cold[md])]:
            ii=md[b];aux[name]=P.metrics(pp[b],y[ii],s[ii],c[ii],f[ii])
        with (HERE/(tag+'_local_predictions.npz')).open('xb') as fh:np.savez_compressed(fh,rows=row[md],pred=pp)
        outs[ab]=dict(metrics=aux,checkpoint=rr)
    js('march_historical.json',outs)
if __name__=='__main__':main()

