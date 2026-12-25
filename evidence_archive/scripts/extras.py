"""Offline, read-only supplementary diagnostics. Supply a new destination folder."""
import sys,os,itertools
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];D=P/'results';B=P/'prior' if (P/'prior').exists() else Path(os.environ['B'])/'results'
out=Path(sys.argv[1]);out.mkdir(exist_ok=False,parents=True)
a=pd.read_csv(D/'external_windows.csv.gz',low_memory=False)
m=pd.read_csv(B/'joint_origin.csv')[['row_id','site','capacity_band','absolute_center_error','cap_mw']].merge(pd.read_csv(B/'dispatch_dense_windows.csv'),on='row_id',validate='1:1')
assert len(m)==864 and m.absolute_center_error.notna().all()
u=a[(a.fold=='AU864')&a.arm.str.contains('_composite_(?:old|quality)$')].merge(m,on=['row_id','site'],validate='m:1')
assert len(u)==864*20 and np.allclose(u.cap_mw*1000,u.capacity_kw)
gaps={'all':u.cap_mw>0,'no_flag':u.no_dense_flag,'no_gap1':u.no_dense_gap1}
for band in ['small','medium','large']:gaps[band]=u.capacity_band==band
for e in [5,10,15]:
 ok=u.absolute_center_error<=e
 for label,mask in [('proxy',ok),('no_flag_proxy',ok&u.no_dense_flag),('no_gap1_proxy',ok&u.no_dense_gap1)]:
  gaps[label+str(e)]=mask
rows=[]
for label,mask in gaps.items():
 for arm,f in u[mask].groupby('arm'):
  g=f.groupby(['seed','site']);macro=g[['peak_ae_pu','peak_time_ae_min','bias_pct']].mean().mean()
  rows.append([label,arm,f.row_id.nunique(),f.site.nunique(),f.issue_utc.nunique(),f.capacity_kw.min(),f.capacity_kw.max(),(f.obs>0).sum(),f.miss.sum(),100*macro.peak_ae_pu,macro.peak_time_ae_min,macro.bias_pct,100*np.sqrt(g.day_sse_pu2.sum()/g.day_steps.sum()).mean()])
diag=pd.DataFrame(rows,columns='subset arm origins sites dates min_kw max_kw positive_pairs false_zero peak_pct time_min bias_pct nrmse_pct'.split())
diag.to_csv(out/'AU_strata.csv',index=False);print(diag[diag.subset.isin(['all','no_flag','no_flag_proxy10'])].round(3).to_string(index=False))
s=pd.read_csv(D/'solar_only.csv')
fac=pd.read_csv(D/'factor_windows.csv.gz',low_memory=False)
# Time-only solar calendar, and source-label splits against old for height and timing.
def calc(w,arm,metric,dates):
 w=w[w.arm==arm].copy()
 days=w.issue_utc.str.slice(0,10)
 sites=sorted(w.site.unique());assert len(w)>0
 z=w.groupby(['site',days])[metric].mean().unstack().reindex(index=sites,columns=dates)
 return z.to_numpy(float)
def test(diff,obs):
 d=diff.shape[1];week=int(np.ceil(d/7));base=np.nanmean(diff,axis=1).mean()
 rng=np.random.default_rng(20261210);starts=rng.integers(0,d,(4000,week))
 idx=((starts[:,:,None]+np.arange(7))%d).reshape(4000,-1)[:,:d]
 w=np.stack([(idx==j).sum(1) for j in range(d)],1)
 den=w@obs.T;ok=(den>0).all(1)
 r=((w[ok]@np.nan_to_num(diff).T)/den[ok]).mean(1)
 flips=np.array(list(itertools.product([-1,1],repeat=week)))[:,np.arange(d)//7]
 perm=np.nanmean(np.nanmean(diff[None,:,:]*flips[:,None,:],axis=2),axis=1)
 return [base,*np.quantile(r,[.025,.975]),len(r),week,(abs(perm)>=abs(base)-1e-9).mean()]
res=[]
for tag,w in a.groupby('fold'):
 dates=pd.date_range('2025-09-01','2025-10-12') if tag=='AU864' else pd.date_range('2025-04-19','2025-05-08')
 dates=dates.strftime('%Y-%m-%d')
 solar=s[s.fold==tag].set_index('row_id').error_min
 assert len(solar)==w.row_id.nunique()
 w=w.assign(time_minus_solar=w.peak_time_ae_min-w.row_id.map(solar))
 for k in ['PG8_composite_old','PG8_composite_quality','GRU_composite_old','GRU_composite_quality']:
  v=calc(w,k,'time_minus_solar',dates)
  res.append([tag,k,'solar','time_min',*test(v,np.isfinite(v))])
 if tag=='BR79':continue
 w=fac[fac.fold==tag]
 for k,ref in [('PG8_zero69','PG8_old'),('PG8_others','PG8_old'),('PG8_quality','PG8_zero69'),('PG8_quality','PG8_others')]:
  for met in ['peak_ae_pu','peak_time_ae_min']:
   v=calc(w,k,met,dates)-calc(w,ref,met,dates)
   if met=='peak_ae_pu':v*=100
   res.append([tag,k,ref,'peak_pct' if met=='peak_ae_pu' else 'time_min',*test(v,np.isfinite(v))])
r=pd.DataFrame(res,columns='cohort model ref metric delta lower upper draws_retained blocks exact_p_unadjusted'.split());r.to_csv(out/'extra_pairs.csv',index=False)
print(r[r.model=='PG8_composite_quality'].round(4).to_string(index=False))

