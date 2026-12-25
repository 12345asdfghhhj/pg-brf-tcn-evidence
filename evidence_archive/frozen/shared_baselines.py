"""Read only registered development files. Do not use C1 observed day as a feature/mask.
Usage: python -B baselines.py feb ; only after frozen greenlight: python -B baselines.py march
Dependencies: NumPy, scikit-learn 1.7.x, joblib, threadpoolctl. No network. Outputs exclusive per stage.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="2"
import sys, time, json, warnings, hashlib
from pathlib import Path
import numpy as np, sklearn, joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
ROOT=Path(os.environ.get("WIND3_ROOT",r"D:\wind3"))
OUT=Path(__file__).resolve().parent
HOLD=(1,6,11,15,20,25)
def build(h,f,weather,cap):
    assert h.shape[1:]==(96,15) and f.shape[1:]==(96,5) and weather.shape[1:]==(24,8)
    n=len(h); g=f[:,:,4]; hg=h[:,:,14]; valid=h[:,:,5]>.5
    histp=h[:,:,0]; ratio=np.clip(histp/np.maximum(hg,.06),0,2.0)
    def med(mask):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            return np.nanmedian(np.where(mask,ratio,np.nan),axis=1)
    best=med(valid & (hg>.08))
    recent=med(valid & (hg>.08) & (np.arange(96)[None,:]>=80))
    idx=np.minimum(np.arange(96)+7,95)
    # Observations stop at issue minus two hours. j=89..95 previous-day counterparts are unavailable.
    smart=np.clip(g*np.where(np.isfinite(recent),recent,np.where(np.isfinite(best),best,.7))[:,None],0,1.05)
    lagok=(np.arange(96)[None,:]+7<96) & valid[:,idx]
    lag=np.where(lagok,histp[:,idx],smart); prevg=hg[:,idx]
    h3=weather.astype("f")/1000
    h3=np.maximum(0,h3); means=h3.mean(2)
    def expand(a): return np.repeat(a,4,axis=1)
    rad=expand(h3); mu=expand(means)
    left=expand(means[:,np.maximum(np.arange(24)-1,0)])
    right=expand(means[:,np.minimum(np.arange(24)+1,23)])
    # Causal proxy-centre weather from the same forecast packet; no realized irradiance.
    channels=[f,rad,mu[...,None],expand(h3.std(2))[...,None],expand(h3.min(2))[...,None],expand(h3.max(2))[...,None],
              left[...,None],right[...,None],(right-left)[...,None],(mu/np.maximum(g,.08))[...,None],
              smart[...,None],lag[...,None],lagok[...,None],np.clip(lag/np.maximum(prevg,.08),0,2)[...,None],
              np.broadcast_to(np.linspace(0,1,96,dtype="f")[None,:,None],(n,96,1)),
              np.broadcast_to(np.log1p(cap)[:,None,None],(n,96,1))]
    windows=[h[:,-1,:10],h[:,:,:5].reshape(n,4,24,5).mean(2).reshape(n,-1),h[:,:,5:10].mean(1),
             h[:,-8:,:5].mean(1),h[:,-16:,:5].std(1),np.nan_to_num(best,nan=.7)[:,None],
             np.nan_to_num(recent,nan=.7)[:,None]]
    q=np.concatenate(windows,axis=1)
    channels.append(np.broadcast_to(q[:,None,:],(n,96,q.shape[-1])))
    X=np.ascontiguousarray(np.concatenate(channels,axis=2),dtype="f")
    return X,np.asarray(smart,dtype="f"),np.asarray(lag,dtype="f")
def score(pred,y,f,cap,site):
    assert pred.shape==y.shape==(len(site),96)
    day=f[:,:,4]>.05; allrows=[]
    assert np.all(day.any(1))
    pi=np.argmax(np.where(day,pred,-np.inf),1); ti=np.argmax(np.where(day,y,-np.inf),1)
    i=np.arange(len(y)); aeamp=np.abs(pred[i,pi]-y[i,ti])*cap; aetime=np.abs(pi-ti)*15.0
    err=(pred-y)*cap[:,None]
    for s in np.unique(site):
        k=site==s; d=day[k]; e=err[k]; nr=(pred[k]-y[k])[d]
        allrows.append(dict(site=int(s),n=int(k.sum()),rmse_day_kw=float(np.mean(e[d]**2)**.5),rmse_all_kw=float(np.mean(e**2)**.5),nrmse_day=float(np.mean(nr**2)**.5),peak_mae_kw=float(aeamp[k].mean()),peak_time_min=float(aetime[k].mean())))
    return {k:float(np.mean([r[k] for r in allrows])) for k in allrows[0] if k not in ("site","n")},allrows
def measure(model,arm,h,f,w,cap):
    # One 96-step issuance, from as-issued in-memory packet to 96 predictions on one CPU thread.
    t=[]
    with threadpool_limits(1):
        for it in range(36):
            t0=time.perf_counter_ns()
            X,smart,lag=build(h,f,w,cap)
            if arm in ("ridge","tree","tree_residual"):
                out=model.predict(X.reshape(96,-1)).reshape(1,96)
                if arm=="tree_residual": out=out+smart
            else: out=smart if arm=="smart" else lag
            _=np.where(f[:,:,4]>0,np.clip(out,0,1.05),0)
            if it>=6:t.append((time.perf_counter_ns()-t0)/1e6)
    return np.percentile(t,[50,95]).tolist()
def simple_baseline(h,f,arm):
    # Same fixed simple predictor without constructing features used exclusively by other competitors.
    g=f[:,:,4]; hg=h[:,:,14]; avail=h[:,:,5]>.5; ratio=np.clip(h[:,:,0]/np.maximum(hg,.06),0,2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        best=np.nanmedian(np.where(avail&(hg>.08),ratio,np.nan),1)
        recent=np.nanmedian(np.where(avail&(hg>.08)&(np.arange(96)[None,:]>=80),ratio,np.nan),1)
    s=np.clip(g*np.where(np.isfinite(recent),recent,np.where(np.isfinite(best),best,.7))[:,None],0,1.05)
    j=np.minimum(np.arange(96)+7,95); v=s if arm=="smart" else np.where((np.arange(96)[None,:]+7<96)&avail[:,j],h[:,:,0][:,j],s)
    return np.where(g>0,np.clip(v,0,1.05),0)
def main(stage):
    if stage not in ("feb","march"): raise ValueError("stage must be feb or march")
    D=OUT/("verified_"+stage); D.mkdir(exist_ok=False)
    date=np.datetime64("2025-02-01" if stage=="feb" else "2025-03-01")
    a=np.load(ROOT/"outputs/c1_round1/data.npz",allow_pickle=False)
    wt=np.load(ROOT/"outputs/hourly24/hourly24.npz",allow_pickle=False)
    idx={str(k):i for i,k in enumerate(wt["days"]) if bool(wt["usable"][i])}
    issue=a["issue"].astype("datetime64[ns]"); site=a["site"].astype(int)
    assert tuple(sorted(set(site))[::4])==HOLD
    dk=issue.astype("datetime64[D]"); noon=(issue==dk+np.timedelta64(12,"h")); has=np.isin(dk.astype(str),list(idx))&(dk>=np.datetime64("2024-10-01")); end=date.astype("datetime64[M]")+1
    fit=np.flatnonzero(has&noon&~np.isin(site,HOLD)&(issue+np.timedelta64(26,"h")<=date))
    evalok=has&noon&(issue>=date)&(issue<end); 
    if stage=="feb":evalok&=~np.isin(site,HOLD)&(issue+np.timedelta64(26,"h")<=np.datetime64("2025-03-01"))
    ev=np.flatnonzero(evalok)
    # Only use registered row IDs: note NPZ is compressed array blocks; no metrics/selection on future or real held-out sites.
    def load_view(rows):
        h=a["x"][rows]; f=a["f"][rows]; y=a["y"][rows]; cap=a["cap"][rows]; weather=wt["hourly"][[idx[str(d)] for d in dk[rows]]]
        assert np.isfinite(weather).all() and np.isfinite(y).all() and np.all(f[:,:,4]>=0)
        return h,f,weather,cap,y
    ht,ft,wt0,ct,yt=load_view(fit); hv,fv,wv,cv,yv=load_view(ev)
    xt,st,_=build(ht,ft,wt0,ct); xv,sv,lv=build(hv,fv,wv,cv)
    nf=xt.shape[-1]; xf=xt.reshape(-1,nf); yf=yt.reshape(-1)
    # Weighted global objective: capacity-weighted per-plant objective after inverse-frequency normalization; not equal final weight per station.
    count={s:sum(site[fit]==s) for s in np.unique(site[fit])}
    weight=ct/np.array([count[s] for s in site[fit]]); weight=np.repeat(weight/weight.mean(),96)
    report=dict(stage=stage,fit_row_sha256=hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),eval_row_sha256=hashlib.sha256(ev.astype("<i8").tobytes()).hexdigest(),fit_n=len(fit),eval_n=len(ev),features=nf,holdsite=list(HOLD),sklearn=sklearn.__version__,featured="C1 delayed history, geometry and GFS forecasts only; exclude target calibration and recorded day flag",arms={})
    pred_dict={"rows":ev,"issue":issue[ev],"site":site[ev],"fit_rows":fit}
    for arm in ["lag24","smart","ridge","tree","tree_residual"]:
        model=None;t=time.monotonic()
        if arm=="ridge":
            model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
            model.fit(xf,yf,ridge__sample_weight=weight); p=model.predict(xv.reshape(-1,nf)).reshape(len(ev),96)
        elif arm.startswith("tree"):
            model=HGB(max_iter=100,max_leaf_nodes=31,min_samples_leaf=30,learning_rate=.065,l2_regularization=1,early_stopping=False,random_state=20261210)
            target=(yt-st).ravel() if arm.endswith("residual") else yf
            model.fit(xf,target,sample_weight=weight)
            p=model.predict(xv.reshape(-1,nf)).reshape(len(ev),96)
            if arm.endswith("residual"): p=p+sv
        else: p=sv if arm=="smart" else lv
        p=np.where(fv[:,:,4]>0,np.clip(p,0,1.05),0).astype("f")
        elapsed=time.monotonic()-t
        if model is not None:
            size=joblib.dump(model,D/f"{arm}.joblib",compress=3)
            re=joblib.load(D/f"{arm}.joblib"); raw_re=re.predict(xv[:1].reshape(96,-1)); check=np.where(fv[0,:,4]>0,np.clip(raw_re+(sv[0] if arm=="tree_residual" else 0),0,1.05),0); np.testing.assert_allclose(check,p[0],rtol=2e-5,atol=2e-6)
            nbytes=(D/f"{arm}.joblib").stat().st_size
            lat=measure(model,arm,hv[:1],fv[:1],wv[:1],cv[:1])
        else:
            assert np.allclose(p,simple_baseline(hv,fv,arm))
            nbytes=0; times=[]
            for it in range(36):
                tm=time.perf_counter_ns(); simple_baseline(hv[:1],fv[:1],arm)
                if it>=6:times.append((time.perf_counter_ns()-tm)/1e6)
            lat=np.percentile(times,[50,95]).tolist()
        subsets={"source":~np.isin(site[ev],HOLD)}
        if stage=="march":subsets["unseen"]=np.isin(site[ev],HOLD)
        out={}
        for k,keep in subsets.items():
            macro,per=score(p[keep],yv[keep],fv[keep],cv[keep],site[ev][keep])
            out[k]={"macro":macro,"sites":per}
        nc=int(sum(len(z[0].nodes) for z in model._predictors)) if arm.startswith("tree") else 0
        out.update(seconds=elapsed,joblib_bytes=nbytes,latency_ms=lat,tree_nodes=nc,linear_weights=(nf+1 if arm=="ridge" else 0))
        report["arms"][arm]=out; pred_dict[arm]=p
        print(stage,arm,{k:o["macro"] for k,o in out.items() if isinstance(o,dict)},round(elapsed,2),flush=True)
    np.savez_compressed(D/"predictions.npz",**pred_dict)
    (D/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    with threadpool_limits(2):main(sys.argv[1])

