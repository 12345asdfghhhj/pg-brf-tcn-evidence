"""Retrospective architecture/loss/explicit-reference controls; CPU, strict row allowlist."""
import datetime, hashlib, json, os, struct, sys, tempfile, time, zipfile
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
if os.name=='nt':
    tempfile.tempdir=os.environ.get('PV_TEMP','D:/Temp')
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path('D:/wind3/outputs')
HIST=Path.home()/'PG_QH_LocalRecon_20261216'
CTRL=Path('D:/wind3_interstate_fixed_controls_20261210')
PAST=Path.home()/'PG_QH_Baseline_Dev_20261216'
DATA=ROOT/'c1_round1/data.npz'
WX=ROOT/'hourly24/hourly24.npz'
HERE=Path(__file__).resolve().parent
sys.path[:0]=list(map(str,(HIST,CTRL)))
import field as B
import r2_gru as G
PATHS={str(Path(B.__file__)):'01311c599b1903ca800ae160581835392d8dac851207d5177dba6e7333f24797',
       str(Path(G.__file__)):'4845dea86c843f03bb819159449e7d0a29155e341ecd82f84b721d9f37485447'}
FOLDS=[('2024-12','2025-01',556,450,'c01f3a13641aceae29a601ae260932fcdfa0e1bf2b37ce90ca6e6cd66305948a','3dd46a87c8527c44c5fe62caa7eadf7845d52856dd095296f2cc9fd987d23476'),
       ('2025-01','2025-02',1006,517,'4fd0f857222506e849a5e58462aed15d33af4ac1e713bbf277ca92509341c3fd','31b051e670e459e0d151ed5a25e76fa60f890b091dbe903f1edaaddeedb290a0'),
       ('2025-02','2025-03',1523,407,'2e95be4abbd58b5396bc301b81cbf7e698832e59d9bd25e72eb5793f9f731481','cdff11389aa61ac2890403a527f9a3fa55ff7427ebcdd468322b37b775244c93')]
CELLS=[('pg','pg'),('pg','gru'),('gru','pg'),('gru','gru'),('skip_no_mix','pg'),('no_reference','pg')]
SEEDS=[42,43,44]; EPOCHS=6; BATCH=64; LR=.002
sha=lambda b:hashlib.sha256(b).hexdigest()
rh=lambda x:sha(np.asarray(x,dtype='<i8').tobytes())
def dump(path,payload):
    with path.open('x',encoding='utf-8') as h:json.dump(payload,h,allow_nan=False,indent=2)
def rows_only(path,key,ids,allow):
    assert len(ids) and np.isin(ids,allow).all()
    with zipfile.ZipFile(path) as z:
        loc=z.getinfo(key+'.npy')
        assert loc.compress_type==zipfile.ZIP_STORED
    with path.open('rb',buffering=0) as fp:
        fp.seek(loc.header_offset)
        hh=fp.read(30); assert hh[:4]==b'PK\x03\x04'
        n,x=struct.unpack_from('<HH',hh,26);fp.seek(n+x,1)
        assert np.lib.format.read_magic(fp)==(1,0)
        shape,ff,dt=np.lib.format.read_array_header_1_0(fp)
        assert not ff and dt==np.dtype('float32')
        pos=fp.tell(); step=int(np.prod(shape[1:]))*dt.itemsize
        out=np.empty((len(ids),*shape[1:]),dtype=dt)
        assert np.all((ids>=0)&(ids<shape[0]))
        for k,i in enumerate(ids):
            fp.seek(pos+step*int(i));out[k]=np.frombuffer(fp.read(step),dt).reshape(shape[1:])
        return out
def split():
    with np.load(DATA,allow_pickle=False) as d, np.load(WX,allow_pickle=False) as w:
        ts=d['issue'].astype('datetime64[ns]'); st=d['site']; days=ts.astype('datetime64[D]')
        use=w['usable']; lut=dict(zip(w['days'][use].astype('datetime64[D]'),np.flatnonzero(use)))
    late=ts+np.timedelta64(26,'h')
    ok=(ts==days+np.timedelta64(12,'h'))&(days>=np.datetime64('2024-10-01'))&(late<=np.datetime64('2025-03-01'))&~np.isin(st,[1,6,11,15,20,25])&np.isin(days,list(lut))
    for a,b,nt,nv,ht,hv in FOLDS:
        l,r=np.datetime64(a+'-01'),np.datetime64(b+'-01')
        tr=np.flatnonzero(ok&(late<=l));ev=np.flatnonzero(ok&(days>=l)&(late<=r))
        assert (len(tr),len(ev),rh(tr),rh(ev))==(nt,nv,ht,hv)
        assert not np.intersect1d(tr,ev).size and late[tr].max()<ts[ev].min()
        ids=np.r_[tr,ev]
        wids=np.asarray([lut[v] for v in days[ids]],dtype=np.int64)
        weather=rows_only(WX,'hourly',wids,np.unique(wids))
        x,f,y,c=(rows_only(DATA,k,ids,ids) for k in ('x','f','y','cap'))
        c=c.reshape(-1)
        assert np.isfinite(np.r_[x.ravel(),f.ravel(),y.ravel(),c,weather.ravel()]).all()
        assert np.all(c>0)
        yield a,nt,ids,x,f,y,c,st[ids],weather
class RefControl(B.Net):
    """Same 1,348 stored parameters. Isolate explicit mix and reference-packet paths."""
    def __init__(self,mode):
        super().__init__(8)
        self.mode=mode
    def forward(self,a,r,p,f):
        s=f[:,:,4].clamp(0,1)
        h=F.silu(self.obs(a)+self.state(r)[:,None])
        u=h.transpose(1,2);u=u+F.silu(self.t1(u));u=u+F.silu(self.t2(u));z=u.transpose(1,2)
        q=a[:,:,:8];bank=torch.cat((q,q+a[:,:,8:16],q+a[:,:,16:24]),2)
        eff=(self.flow(z).softmax(-1)*bank).sum(-1).repeat_interleave(4,1)
        if self.mode=='skip_no_mix':
            pack=torch.stack((s*eff*r[:,:1],s*r[:,1:2],p[:,:,0]),2)
        else:
            # Raw lag power is still allowed; no geometry-derived fallback, no three PV-power traces.
            raw=torch.where(p[:,:,3]>.5,p[:,:,0],0.)
            diff=torch.cat([torch.zeros_like(raw[:,:1]),torch.diff(raw,dim=1)],1)
            p=torch.cat([raw[:,:,None],p[:,:,1:5],diff[:,:,None]],-1)
            de=torch.cat([torch.zeros_like(eff[:,:1]),torch.diff(eff,dim=1)],1)
            pack=torch.stack((eff,de,eff.square()),2)
        v=self.quarter(torch.cat((z.repeat_interleave(4,1),f,p,pack),2))
        # Common direct head for both controls; all 4 channels steer an unconstrained logit.
        z=(v[:,:,:3].softmax(2)*v[:,:,:3]).sum(2)+v[:,:,3]+np.log(.1/.95)
        return torch.where(s>0,1.05*torch.sigmoid(z),0.)
def old_objective(pred,y,s,ww):
    m=s>.05
    err=(pred-y).square()
    ph=pred.masked_fill(~m,-100.).amax(1);yh=y.masked_fill(~m,-100.).amax(1)
    return (((err*m).sum(1)/m.sum(1).clamp_min(1)+.04*(ph-yh).square()+.05*err.mean(1))*ww).mean()
def scores(v,y,f,c,s):
    m=f[:,:,4]>.05;valid=m[:,1:]&m[:,:-1]
    ar=lambda q:np.argmax(np.where(m,q,-np.inf),axis=1)
    a,b=ar(v),ar(y); idx=np.arange(len(v))
    amp=v[idx,a];target=y[idx,b]; amp_delta=np.abs(amp-target);td=np.abs(a-b)*15
    err=v-y; de=np.abs(np.diff(err,1)); total=err*c[:,None]
    obs_mask=target>0.; pr_mask=amp>0.
    def duration(profile):
        over=(profile>=.8)&m
        run=np.zeros(len(v),int); high=run.copy()
        for u in over.T:
            run=np.where(u,run+1,0);high=np.maximum(high,run)
        return high*15.
    dur=abs(duration(v)-duration(y))
    by={}
    for st in np.unique(s):
        k=s==st; z=m[k]; dd=valid[k]
        assert z.any() and dd.any()
        C=c[k,None]
        dif=(v-y)[k]
        tail=[np.mean(np.abs(total[i,m[i]&(y[i]>=np.quantile(y[i,m[i]],.90))])) for i in np.flatnonzero(k)]
        by[str(int(st))]={'rmse_kw':float(np.sqrt(np.mean(total[k][z]**2))),
              'nrmse_pct':float(100*np.sqrt(np.mean(dif[z]**2))),
              'ramp_kw':float(np.mean((de[k]*C)[dd])),
              'nramp_pct':float(100*np.mean(de[k][dd])),
              'peak_kw':float(np.mean((amp_delta*c)[k])),
              'tail_kw':float(np.mean(tail)),
              'duration_mae_min':float(np.mean(dur[k]))}
    macro={key:float(np.mean([r[key] for r in by.values()])) for key in next(iter(by.values()))}
    macro['peak_time_min_positive_both']=float(np.mean(td[obs_mask&pr_mask])) if (obs_mask&pr_mask).any() else None
    macro['peak_time_n']=int((obs_mask&pr_mask).sum())
    macro['joint_primary_pct']=float(100*np.mean((pr_mask&(td<=60.)&(amp_delta<=.1))[obs_mask])) if obs_mask.any() else None
    macro['joint_n']=int(obs_mask.sum())
    return macro,by
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert all(sha(Path(p).read_bytes())==h for p,h in PATHS.items())
    out=HERE/'cross_loss_r2'
    out.mkdir()
    dump(out/'LOCK.json',dict(status='retrospective development only, signed fixture not independent',
        commit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_checksums=PATHS,runner_sha=sha(Path(__file__).read_bytes()),folds=FOLDS,
        cells=CELLS,seeds=SEEDS,epochs=EPOCHS,batch=BATCH,lr=LR,torch=str(torch.__version__),numpy=np.__version__,
        horizon_contract='same delayed raw inputs, issued GFS, geometry, and score mask; cap as issue-time station metadata. Architecture-specific derived features explicit.',
        optimizer='AdamW same fixed budget, 0.001 decay, clip=1.5, fixed batches, final epoch only; no eval-feedback',
        postprocess='common daylight and output clipped [0,1.05] during training and inference',
        physical_ablation='skip_no_mix keeps references as inputs but not additive blend; no_reference removes three prior curves + geometric lag fallback, retains issued raw covariates and raw valid delayed power. Direct-head gate shared between controls. Full vs skip changes output link by design.',
        cost_contract='not deployment benchmark: CPU wall time of fitting only'))
    results=[]
    for month,n,ids,x,f,y,c,s,w in split():
        b=B.prep(x,f,w); g=G.fields(x,f,w,c)
        t=torch.from_numpy(y); sol=b[3][:,:,4]; cap=np.asarray(c[:n],dtype=float)
        sizes={k:int((s[:n]==k).sum()) for k in set(s[:n])}
        weight=cap/np.array([sizes[k] for k in s[:n]])
        ww=torch.from_numpy((weight/weight.mean()).astype('f4'))
        valid=np.arange(n,len(ids)); truths=y[n:];vf=f[n:];vc=c[n:];vs=s[n:]
        for seed in SEEDS:
            for arch,loss in CELLS:
                torch.manual_seed(seed);rg=np.random.default_rng(seed)
                net=B.Net(8) if arch=='pg' else G.Net() if arch=='gru' else RefControl(arch)
                inp=g if arch=='gru' else b
                def forward(idx):return net(*(ar[idx] for ar in inp)).clamp(0.,1.05)
                opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.001)
                start=time.perf_counter(); training=[]
                for ep in range(EPOCHS):
                    collected=[]
                    net.train()
                    perm=rg.permutation(n)
                    for i in range(0,n,BATCH):
                        idx=torch.from_numpy(perm[i:i+BATCH])
                        yy=t[idx];pp=forward(idx);ss=sol[idx]
                        obj=B.loss(pp,yy,ss,True) if loss=='pg' else old_objective(pp,yy,ss,ww[idx])
                        opt.zero_grad(set_to_none=True);obj.backward()
                        nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
                        collected.append(float(obj.detach()))
                    training.append(float(np.mean(collected)));assert np.isfinite(training[-1])
                wall=time.perf_counter()-start
                net.eval()
                with torch.inference_mode(): prediction=torch.cat([forward(v) for v in np.array_split(valid,int(np.ceil(len(valid)/96)))]).numpy()
                assert np.isfinite(prediction).all() and np.min(prediction)>=0 and np.max(prediction)<=np.float32(1.05)
                assert (prediction[vf[:,:,4]<=0.]==0).all()
                final,by=scores(prediction.astype('f8'),truths.astype('f8'),vf,vc.astype('f8'),vs)
                tag=f'{month}_{seed}_{arch}_{loss}'
                pt=out/(tag+'.pt')
                with pt.open('xb') as fh:torch.save({'state':net.state_dict(),'arch':arch,'loss':loss,'seed':seed,'epochs':EPOCHS},fh)
                rec=dict(month=month,seed=seed,arch=arch,loss=loss,n_fit=n,n_eval=len(valid),n_train_steps=EPOCHS*((n+BATCH-1)//BATCH),n_parameters=sum(p.numel() for p in net.parameters()),
                    wall_s=wall,objective=training,weight_sha=sha(pt.read_bytes()),pred_sha=sha(prediction.astype('<f4').tobytes()),metrics=final,by_site=by)
                dump(out/(tag+'.json'),rec);results.append(rec)
                print(tag,round(wall,2),{k:round(final[k],3) for k in ('nrmse_pct','nramp_pct','peak_kw')},flush=True)
    dump(out/'results.json',results)
if __name__=='__main__':main()
