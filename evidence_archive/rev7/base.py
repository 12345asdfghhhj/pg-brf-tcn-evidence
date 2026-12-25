from pathlib import Path
import sys,os,json,hashlib,datetime as dt
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
S=ROOT/'summaries'; T=ROOT/'csv'; C=ROOT/'checks'; FIT=ROOT/'fits'
for k in (S,T,C,FIT):k.mkdir(exist_ok=True)
A=Path('D:/wind3_peak_interstate_data_20261210')
B=Path('D:/wind3_interstate_fixed_controls_20261210')
Q=Path('D:/wind3/pg_sprint_20261218/replay54')
M=Path('D:/wind3_multimodel_interstate_audit_20261210')
F=Path('D:/wind3_astra_r2_field_20261210')
XU=Path('D:/wind3_crossunet_r2_20261210')
sys.path[:0]=list(map(str,(M,Q,B,F,XU)))
import benchmark as bench
utc=lambda:dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 with p.open('x',encoding='utf8') as h:json.dump(x,h,indent=2,allow_nan=False,default=str)
def packet():
 z=dict(np.load(A/'interstate_predictors_blind.npz',allow_pickle=False))
 assert z['x'].shape==(200,96,15)
 return z
def archive():
 z=packet();P,ch=bench.sources(z,json.loads((M/'SUBMISSION_MANIFEST.json').read_text()))
 y,h=bench.support(z); k=h.strict.to_numpy(bool)
 p={({'R2w8':'PG8','R2w40':'PG40','HGBresid':'HistGB'}.get(a,a),s):v for (a,s),v in P.items() if a!="R2w40_mean"}
 return z,p,y,k
def rows(z,y,k,p,fold='strict',rolling=False):
 sel=np.flatnonzero(k);m=z['f'][:,:,4]>.05;res=[]
 for (arm,seed),v in p.items():
  assert np.isfinite(v[k]).all()
  for i in sel:
   ai=v[i].astype(float);bi=y[i].astype(float);u=m[i];c=float(z['cap'][i]);ts=str(np.datetime64(z['issue'][i],'s'))+'Z'
   d=bench.orig.stats(ai,bi,u,c);err=np.diff(ai-bi);adj=u[1:]&u[:-1];ab=np.abs(err);tail=d['tail_top_decile_kw'][0]
   if rolling:tail=c*abs(ai-bi)[u&(bi>=np.quantile(bi[u],.90))].mean()
   res.append(dict(arm=arm,seed=seed,fold=fold,site=z['site'][i],weather_group=z['state'][i],issue_utc=ts,row_id=z['rows'][i],capacity_kw=c,
    day_sse_pu2=d['nrmse'][0],day_sse_kw2=d['rmse_kw'][0],day_steps=u.sum(),peak_ae_kw=d['peak_kw'][0],peak_ae_pu=d['peak_pu'][0],peak_time_ae_min=d['peak_time_min'][0],ramp_ae_sum_kw=c*ab.sum(),ramp_steps=len(ab),ramp_ae_sum_pu=ab.sum(),
    daylight_ramp_ae_sum_kw=c*ab[adj].sum(),daylight_ramp_steps=adj.sum(),daylight_ramp_ae_sum_pu=ab[adj].sum(),tail_mae_kw=tail,longest_high_ae_min=d['longest_high_min'][0],
    max_ramp_amp_ae_kw=d['maxramp_amp_kw'][0],max_ramp_time_ae_min=d['maxramp_time_min'][0],peak_positive_both=int(ai[u].max()>0 and bi[u].max()>0)))
 return pd.DataFrame(res)
def summary(r,name):
 id=['fold','arm','seed','site']; g=r.groupby(id);a=g.sum(numeric_only=True);v=g.size().rename('n').to_frame()
 v['nrmse_pct']=100*np.sqrt(a.day_sse_pu2/a.day_steps);v['rmse_kw']=np.sqrt(a.day_sse_kw2/a.day_steps)
 for n,f in [('peak_kw','peak_ae_kw'),('peak_time_min','peak_time_ae_min'),('tail_kw','tail_mae_kw'),('duration_min','longest_high_ae_min'),('peak_pct','peak_ae_pu')]:v[n]=a[f]/v.n*(100 if n=='peak_pct' else 1)
 v['ramp_kw']=a.ramp_ae_sum_kw/a.ramp_steps;v['day_ramp_kw']=a.daylight_ramp_ae_sum_kw/a.daylight_ramp_steps;v['day_nramp_pct']=100*a.daylight_ramp_ae_sum_pu/a.daylight_ramp_steps
 b=v.drop(columns='n').groupby(level=[0,1,2]).mean();b['n']=v.n.groupby(level=[0,1,2]).sum();b['sites']=v.n.groupby(level=[0,1,2]).size()
 b['timing_positive_both_pooled_min']=r.loc[r.peak_positive_both==1].groupby(id[:3]).peak_time_ae_min.mean()
 d=b.groupby(level=[0,1]).mean();d['seed_n']=b.groupby(level=[0,1]).size();d['nrmse_sd']=b.nrmse_pct.groupby(level=[0,1]).std()
 v.to_csv(S/(name+'_site_seed.csv'));b.to_csv(S/(name+'_seed.csv'));d.to_csv(S/(name+'_mean.csv'))
 return b,d
if __name__=='__main__':
 z,p,y,k=archive()
 df=rows(z,y,k,p);df.to_csv(T/'00_Table3.csv',index=False);b,d=summary(df,'00_Table3')
 a=pd.read_csv(M/'main_strict.csv').set_index('model').rename(index={'R2w8':'PG8','R2w40':'PG40','HGBresid':'HistGB'})
 check=[]
 for v,w in zip(['nrmse_pct','peak_kw','peak_time_min','tail_kw','duration_min','ramp_kw'],['nrmse','peak_kw','peak_time_min','tail_top_decile_kw','longest_high_min','ramp_all_kw']):
  for arm in a.index:
   orig=a.loc[arm,w]*(100 if w=='nrmse' else 1);now=d.loc[('strict',arm),v];check.append((arm,v,orig,now,now-orig));assert abs(now-orig)<1e-8,(arm,v,orig,now)
 pd.DataFrame(check,columns=['arm','metric','archived','reconstructed','delta']).to_csv(C/'Table3_diff.csv',index=False)
 print(d[['nrmse_pct','nrmse_sd','peak_kw','ramp_kw']]); print(z.keys(),list(p),z['issue'][:1],z['state'][:1])
 print('max difference',max(abs(q[-1]) for q in check))


