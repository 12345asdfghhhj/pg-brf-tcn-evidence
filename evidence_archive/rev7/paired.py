"""Conditional paired inference for fixed-seed models. Whole seven-day block swaps preserve all sites together."""
from base import *
import itertools
MET=['nrmse_pct','peak_kw','peak_pct','peak_time_min','ramp_kw','day_nramp_pct']
def compare(data,calendar,pairs,label):
 D=len(calendar);cal=pd.Index(calendar);r=data.copy();r['date']=r.issue_utc.str.slice(0,10)
 sites=sorted(r.site.unique());K=len(sites);rng=np.random.default_rng(20261210)
 a=rng.integers(0,D,size=(4000,int(np.ceil(D/7))));idx=((a[:,:,None]+np.arange(7))%D).reshape(4000,-1)[:,:D]
 W=np.stack([(idx==j).sum(1) for j in range(D)],axis=1)
 W=np.vstack([np.ones(D),W]);week=int(np.ceil(D/7))
 flips=np.array(list(itertools.product([0.,1.],repeat=week)))[:,np.arange(D)//7]
 cache={};results=[];used=None
 def mat(arm):
  nonlocal used
  if arm in cache:return cache[arm]
  q=r[r.arm==arm].sort_values(['seed','site','date']);n=q.seed.nunique();assert n in [1,5]
  v=np.zeros((D,n,K,12));i=cal.get_indexer(q.date);j=np.searchsorted(np.unique(q.seed),q.seed);k=np.searchsorted(sites,q.site)
  assert min(i)>=0 and not q.duplicated(['seed','site','date']).any()
  v[i,j,k]=np.stack([q.day_sse_pu2,q.day_steps,q.peak_ae_kw,np.ones(len(q)),q.peak_ae_pu,np.ones(len(q)),q.peak_time_ae_min,np.ones(len(q)),q.ramp_ae_sum_kw,q.ramp_steps,q.daylight_ramp_ae_sum_pu,q.daylight_ramp_steps],1)
  cover=v[:,:,:,3];assert (cover==cover[:,:1]).all()
  cover=cover[:,0,:]
  if used is None:used=cover
  else:assert np.array_equal(used,cover)
  weighted=W@v.reshape(D,-1);weighted=weighted.reshape(len(W),n,K,12)
  ok=(W@cover>0).all(1)
  b=calc(weighted[ok]);cache[arm]=(v,b)
  return v,b
 def calc(x):
  z=x[...,::2]/x[...,1::2];z[...,0]=np.sqrt(z[...,0]);z[...,[0,2,5]]*=100.
  return z.mean(axis=2).mean(axis=1)
 for a,b in pairs:
  va,ba=mat(a);vb,bb=mat(b);diff=ba-bb
  delta=vb-va;swap=(flips@delta.reshape(D,-1)).reshape(len(flips),*delta.shape[1:])
  perm=calc(va.sum(0)+swap)-calc(vb.sum(0)-swap);assert np.allclose(perm[0],diff[0])
  p=np.mean(abs(perm)>=abs(diff[0])-1e-9,0)
  lo,hi=np.quantile(diff[1:],[.025,.975],0);change=100*diff/bb;cl,ch=np.quantile(change[1:],[.025,.975],0)
  for j,name in enumerate(MET):
   results.append(dict(cohort=label,model=a,reference=b,metric=name,mean_model=ba[0,j],mean_ref=bb[0,j],delta=diff[0,j],lower=lo[j],upper=hi[j],relative_change_pct=change[0,j],relative_lo=cl[j],relative_hi=ch[j],n_windows=int(used.sum()),sites=K,calendar_days=D,observed_dates=int((used.sum(1)>0).sum()),valid_draws=len(diff)-1,draws=4000,weekly_blocks=week,n_swaps=len(flips),p_exact_week_swap=p[j]))
 return pd.DataFrame(results)
def holm(t):
 order=np.argsort(t);q=np.empty_like(t,dtype=float);q[order]=np.minimum(1,np.maximum.accumulate(t[order]*(len(order)-np.arange(len(order)))));return q
def brazil():
 cal=pd.date_range('2025-04-19','2025-05-08').strftime('%Y-%m-%d')
 r=pd.read_csv(T/'01_loss.csv')
 pairs=[('PG8','GRU'),('equal_PG8_composite','equal_GRU_composite'),('feb_PG8_composite','feb_GRU_composite'),('equal_PG8_original','equal_GRU_original'),('feb_PG8_original','feb_GRU_original'),('PG8','nativeFeb_GRU_composite'),('PG8','native6_GRU_composite'),('equal_GRU_composite','equal_GRU_original'),('equal_PG8_composite','equal_PG8_original')]
 o=[compare(r,cal,pairs,'strict114')]
 r=pd.read_csv(T/'02_persistence.csv')
 for f in r.fold.unique():
  arm={'previous_local_day':'previous_calendar_day','direct89':'lag24_direct89'}.get(f,'lag24_fallback')
  o.append(compare(r[r.fold==f],cal,[(a,arm) for a in ['PG8','PG40','GRU','equal_GRU_composite','Ridge','HistGB','CrossUnet']],f))
 q=pd.concat(o);q['p_holm_all_reported']=holm(q.p_exact_week_swap.to_numpy());q.to_csv(S/'BR_paired.csv',index=False)
 print(q.iloc[:2][['metric','delta','lower','upper','valid_draws','p_exact_week_swap']].to_string(index=False))
 assert q.iloc[0].valid_draws==3987
if __name__=='__main__':brazil()

