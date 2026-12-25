"""R2 compact encoder/decoder GRU comparator. All packets local C1 DEV; no historical sealed inputs.
python -B r2_gru.py fit_feb ; python -B r2_gru.py refit ; python -B r2_gru.py march
Other validated row manifests: after authorized use python -B r2_gru.py other manifest.npz NAME (keys fit,eval; sorted original C1 row IDs).
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,platform
from pathlib import Path
import numpy as np, torch
from torch import nn
HERE=Path(__file__).resolve().parent; ROOT=Path(os.environ.get('WIND3_ROOT',r'D:\wind3')); HOLD=[1,6,11,15,20,25]
HIDDEN=24; SEED=20261210; MAXE=45; PAT=8; BATCH=48; BASELR=.002; CAP=1.05
CFG={'H':HIDDEN,'seed':SEED,'epochs':MAXE,'patience':PAT,'optimizer':'AdamW','lr':BASELR,'batch':BATCH,'scoring':'0.60*nRMSE/.248642 + .25*ampMAE/655.425 + .15*timeMAE/162.76','loss':'station-independent capacity/sample-count weighting: daytime mse+0.04 daily max squared error+0.05 alltime mse','max_gpu_minutes_per_fit':6,'future_issued_only':True}
def digest(x):return hashlib.sha256(x).hexdigest()
def rh(a):return digest(np.asarray(a,dtype='<i8').tobytes())
def write(name,obj):
 with (HERE/name).open('x',encoding='utf8') as z:json.dump(obj,z,indent=2,allow_nan=False)
def meta():
 a=np.load(ROOT/'outputs/c1_round1/data.npz',allow_pickle=False); w=np.load(ROOT/'outputs/hourly24/hourly24.npz',allow_pickle=False)
 u=a['issue'].astype('datetime64[m]'); s=a['site'];d=u.astype('datetime64[D]')
 lookup={str(k):i for i,k in enumerate(w['days']) if bool(w['usable'][i])}
 valid=(u==d+np.timedelta64(12,'h'))&(d>=np.datetime64('2024-10-01'))&(d<np.datetime64('2025-04-01'))&np.isin(d.astype(str),list(lookup))
 return a,w,u,s,d,lookup,valid
def rows(M,cut,stage):
 a,w,u,s,d,lookup,valid=M;c=np.datetime64(cut);tr=np.flatnonzero(valid&~np.isin(s,HOLD)&(u+np.timedelta64(26,'h')<=c)); ev=valid&(u>=c)
 if stage=='feb':ev&=~np.isin(s,HOLD)&(u+np.timedelta64(26,'h')<=np.datetime64('2025-03-01'))
 return tr,np.flatnonzero(ev)
def get(M,ids):
 a,w,u,s,d,lookup,valid=M;assert valid[ids].all(); cap=a['cap'][ids].astype('f4'); x=a['x'][ids].astype('f4');f=a['f'][ids].astype('f4');wt=w['hourly'][[lookup[str(v)] for v in d[ids]]].astype('f4')
 return x,f,wt,cap
def fields(x,f,w,c):
 q=np.repeat(np.maximum(w,0)/1000,4,axis=1); j=np.minimum(np.arange(96)+7,95); lagok=(np.arange(96)[None,:]<89)&(x[:,j,5]>.5); lag=np.where(lagok,x[:,j,0],q.mean(-1))
 co=np.broadcast_to((np.log1p(c)/8)[:,None,None],(len(c),96,1));v=np.concatenate([f,q,lag[...,None],lagok[...,None],co],2).astype('f4')
 return torch.from_numpy(x),torch.from_numpy(v)
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.GRU(15,HIDDEN,batch_first=True);self.dec=nn.GRU(16,HIDDEN,batch_first=True);self.head=nn.Sequential(nn.Linear(HIDDEN+16,24),nn.SiLU(),nn.Linear(24,1))
 def forward(self,x,z):
  _,h=self.enc(x);out,_=self.dec(z,h);p=self.head(torch.cat([out,z],dim=-1)).squeeze(-1)+.4*z[:,:,13]+.5*z[:,:,5:13].mean(-1)
  return p*(z[:,:,4]>0)
def metrics(p,y,f,s,c):
 m=f[:,:,4]>.05; i=np.arange(len(y));pi=np.argmax(np.where(m,p,-np.inf),1);ti=np.argmax(np.where(m,y,-np.inf),1);e=p-y
 per=[]
 for st in np.unique(s):
  z=s==st; a=(e*c[:,None])[z]; dd=m[z];per.append(dict(site=int(st),n=int(z.sum()),nrmse=float(np.mean(e[z][dd]**2)**.5),day_kw=float(np.mean(a[dd]**2)**.5),all_kw=float(np.mean(a*a)**.5),peak_kw=float(np.mean(abs(p[i,pi]-y[i,ti])[z]*c[z])),time_min=float(np.mean(abs(pi[z]-ti[z])*15)),peak_pu=float(np.mean(abs(p[i,pi]-y[i,ti])[z]))))
 macro={k:float(np.mean([r[k] for r in per])) for k in per[0] if k not in ['n','site']};return dict(macro=macro,per_site=per)
def objective(m):return .60*m['nrmse']/.248642+.25*m['peak_kw']/655.425+.15*m['time_min']/162.76
def gather(M,ii,dev):
 x,f,w,c=get(M,ii); h,z=fields(x,f,w,c); y=M[0]['y'][ii].astype('f4');assert np.isfinite(y).all() and np.isfinite(x).all() and np.isfinite(z.numpy()).all()
 return h.to(dev),z.to(dev),torch.tensor(y,device=dev),f,c,M[3][ii]
def pred(net,h,z):
 net.eval()
 with torch.inference_mode():return torch.cat([net(x,k).clamp(0,CAP) for x,k in zip(h.split(96),z.split(96))]).cpu().numpy()
def profile(net,M,ids):
 x,f,w,c=get(M,ids[:1]);nnodes=sum(p.numel() for p in net.parameters()); timings={};mem={}
 for dev in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
  net=net.to(dev).eval()
  if dev=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated()
  with torch.inference_mode():
   ts=[]
   for j in range(85):
    t=time.perf_counter_ns(); h,z=fields(x,f,w,c); out=net(h.to(dev),z.to(dev)).clamp(0,CAP).cpu().numpy()
    if j>=15:ts.append((time.perf_counter_ns()-t)/1e6)
  timings[dev]=np.percentile(ts,[50,95]).tolist()
  if dev=='cuda':mem=dict(peak_allocated=torch.cuda.max_memory_allocated(),incremental_peak=torch.cuda.max_memory_allocated()-before,peak_reserved=torch.cuda.max_memory_reserved())
 # Multiply-accumulate count of actual two 96-step GRUs and two output linears. 96*(3H(I+H)+...); pointwise & input preprocessing separate, measured in timings.
 linear_macs=96*(3*HIDDEN*(15+HIDDEN)+3*HIDDEN*(16+HIDDEN)+(HIDDEN+16)*24+24)
 return dict(params=nnodes,trainable=nnodes,adaptation_params=0,dense_recurrent_macs=linear_macs,dense_recurrent_flops=2*linear_macs,other_ops='excluded: gating (sigmoid/tanh/elementwise), SiLU, clamp, preprocessing and reductions; included in timings',latency_ms_p50_p95=timings,cuda_bytes=mem,hardware=dict(cpu=platform.processor(),gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None))
def train(M,ii,ev,tag,epochs,early):
 dev='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(SEED);np.random.seed(SEED);gen=np.random.default_rng(SEED)
 if dev=='cuda':torch.cuda.manual_seed_all(SEED);torch.cuda.reset_peak_memory_stats()
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 net=Net().to(dev);h,z,y,f,c,s=gather(M,ii,dev);mask=z[:,:,4]>.05; n={st:sum(s==st) for st in np.unique(s)};ww=c/np.asarray([n[k] for k in s]);ww=torch.tensor(ww/ww.mean(),dtype=torch.float32,device=dev)
 if early:hv,zv,yv,fv,cv,sv=gather(M,ev,dev)
 opt=torch.optim.AdamW(net.parameters(),lr=BASELR,weight_decay=.001);log=[];start=time.perf_counter();best=float('inf');bestep=0
 for ep in range(1,epochs+1):
  net.train();losses=[]
  for ids in np.array_split(gen.permutation(len(ii)),int(np.ceil(len(ii)/BATCH))):
   a=torch.as_tensor(ids,device=dev); pp=net(h[a],z[a]);yy=y[a];mm=mask[a]; err=(pp-yy).square()
   pk=(pp.masked_fill(~mm,-100.).amax(1)-yy.masked_fill(~mm,-100.).amax(1)).square()
   loss=(((err*mm).sum(1)/mm.sum(1).clamp_min(1)+.04*pk+.05*err.mean(1))*ww[a]).mean()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(loss.detach())
  step=dict(epoch=ep,train_loss=float(torch.stack(losses).mean().item())); assert np.isfinite(step['train_loss'])
  if early:
   vd=metrics(pred(net,hv,zv),yv.cpu().numpy(),fv,sv,cv); value=objective(vd['macro']);step.update(val_composite=value,val_macro=vd['macro'])
   if value<best:
    best=value;bestep=ep;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
  log.append(step)
  if time.perf_counter()-start>360:raise RuntimeError('predeclared training time budget')
  if early and ep-bestep>=PAT:break
 if not early:state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};bestep=epochs
 wall=time.perf_counter()-start;net.load_state_dict(state)
 with (HERE/(tag+'.pt')).open('xb') as fl:torch.save({'state':state,'config':CFG,'epoch':bestep},fl)
 re=Net().to(dev);re.load_state_dict(torch.load(HERE/(tag+'.pt'),map_location=dev,weights_only=True)['state']);a1=pred(net,h[:1],z[:1]);np.testing.assert_allclose(a1,pred(re,h[:1],z[:1]),atol=1e-6)
 report=dict(tag=tag,config=CFG,fit_n=len(ii),fit_sha=rh(ii),selected_epoch=bestep,wall_s=wall,train_peak_cuda=torch.cuda.max_memory_allocated() if dev=='cuda' else None,torch=torch.__version__,numpy=np.__version__,train_log=log,weight_bytes=(HERE/(tag+'.pt')).stat().st_size,weight_sha=digest((HERE/(tag+'.pt')).read_bytes()))
 if early:report.update(validation_n=len(ev),validation_sha=rh(ev),selected_metrics=metrics(pred(net,hv,zv),yv.cpu().numpy(),fv,sv,cv))
 del h,z,y,opt,mask,re
 if early:del hv,zv,yv
 net.cpu()
 if dev=='cuda':torch.cuda.empty_cache()
 report['deployment']=profile(net,M,ii)
 write(tag+'.json',report);print(tag,bestep,wall,report.get('selected_metrics',{}).get('macro'),flush=True)
def evaluate(M,ev,weight,tag):
 dev='cuda' if torch.cuda.is_available() else 'cpu';net=Net().to(dev);net.load_state_dict(torch.load(HERE/weight,map_location=dev,weights_only=True)['state']);h,z,y,f,c,s=gather(M,ev,dev);p=pred(net,h,z);yy=y.cpu().numpy()
 rep={k:metrics(p[mask],yy[mask],f[mask],s[mask],c[mask]) for k,mask in [('seen',~np.isin(s,HOLD)),('held',np.isin(s,HOLD)),('all',np.ones(len(s),bool))] if mask.any()};rep.update(eval_hash=rh(ev),eval_n=len(ev),weight=weight)
 with (HERE/(tag+'_local_preds.npz')).open('xb') as fl:np.savez_compressed(fl,rows=ev,pred=p)
 write(tag+'.json',rep);print(tag,{k:v['macro'] for k,v in rep.items() if isinstance(v,dict)},flush=True)
def main():
 z=sys.argv[1];torch.set_num_threads(1);M=meta()
 if z=='fit_feb':
  tr,ev=rows(M,'2025-02-01','feb');assert (len(tr),len(ev))==(1523,407)
  write('PREFIT_FREEZE.json',dict(source=digest(Path(__file__).read_bytes()),config=CFG,fit_hash=rh(tr),eval_hash=rh(ev),evaluation='Feb only for model choice; March exploratory. No sealed test access.'))
  train(M,tr,ev,'feb_gru',MAXE,True)
 elif z=='refit':
  tr,_=rows(M,'2025-03-01','mar');ep=json.loads((HERE/'feb_gru.json').read_text())['selected_epoch'];train(M,tr,None,'refit_gru',ep,False)
 elif z=='march':
  _,ev=rows(M,'2025-03-01','mar');evaluate(M,ev,'refit_gru.pt','march_exploratory')
 elif z=='other':
  mo=np.load(sys.argv[2],allow_pickle=False);tr=mo['fit'];ev=mo['eval'];u=M[2];s=M[3];assert np.max(u[tr])+np.timedelta64(26,'h')<=np.min(u[ev]);assert not np.intersect1d(tr,ev).size;tag=sys.argv[3];assert tag.isidentifier()
  ep=json.loads((HERE/'feb_gru.json').read_text())['selected_epoch'];train(M,tr,None,tag+'_gru',ep,False);evaluate(M,ev,tag+'_gru.pt',tag+'_eval')
 else:raise ValueError(z)
if __name__=='__main__':main()

