"""Exact interval relaxation of a frozen PG-8 decoder conditional on its mixture. Includes tie precedence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
def possible(lo,hi):
 # Entries outside the support are -inf. Prefix and suffix maxima omit candidate.
 prev=np.full(lo.shape,-np.inf);nxt=prev.copy()
 prev[:,1:]=np.maximum.accumulate(lo,axis=1)[:,:-1]
 nxt[:,:-1]=np.maximum.accumulate(lo[:,::-1],axis=1)[:,::-1][:,1:]
 return (hi>0)&(hi>prev)&(hi>=nxt)
def brute(lo,hi):
 # Exhaustive independent analytic check for each candidate, using its most favorable corner.
 ix=np.arange(len(lo));out=np.zeros_like(lo,bool)
 for j in range(lo.shape[1]):
  a=lo.copy();a[:,j]=hi[:,j]
  out[:,j]=(a.max(1)>0)&(a.argmax(1)==j)
 return out
def audit(tag,z):
 zz=br_inputs() if tag=='BR114' else z;keep=np.isin(zz['rows'],z['rows'])
 s=z['f'][:,:,4].astype(float);m=s>.05;n=m.sum(1);ix=np.arange(len(n))
 def mx(a):return np.where(m,a,-np.inf).max(1)
 def arg(a):return np.where(m,a,-np.inf).argmax(1)
 target=arg(z['y']);obs=mx(z['y'])>0
 b=.65*np.sqrt(np.maximum(s,1e-6))
 rows=[]
 for sd in range(42,47):
  tt={k:v[keep] for k,v in trace(zz,'PG8',sd,True).items()}
  p=tt['power'];mix=tt['mix'];assert np.array_equal(p,z['PG8__'+str(sd)])
  lo=np.where(m,np.clip(mix-b,0,1.05),-np.inf)
  hi=np.where(m,np.clip(mix+b,0,1.05),-np.inf)
  pos=mx(p)>0;j=arg(p);idx=possible(lo,hi);alpha=mx(mix/b)
  assert idx.any(1).all() and np.array_equal(idx,brute(lo,hi))
  assert idx[ix,j][pos].all() and np.array_equal(alpha>1,lo.max(1)>0)
  assert (alpha[~pos]<=1).all()
  assert np.all(p[m]>=lo[m]-1e-6) and np.all(p[m]<=hi[m]+1e-6)
  dist=(15*np.where(idx,np.abs(np.arange(96)-target[:,None]),1000).min(1))
  assert np.all(dist[pos]<=15*np.abs(j-target)[pos])
  q=pd.DataFrame(dict(data=tag,site=z['site'],row_id=z['rows'],seed=sd,day_steps=n,actual_positive=obs,positive=pos,alpha0=alpha,Lmax=lo.max(1),guaranteed=alpha>1,earliest_candidates=idx.sum(1),fraction_candidates=idx.sum(1)/n,actual_feasible=idx[ix,target],positive_rule_distance_min=dist,p_idx=j,actual_idx=target,p_feasible=idx[ix,j],candidate_mask_hex=[np.packbits(l,bitorder='little').tobytes().hex() for l in idx]))
  rows.append(q)
 return pd.concat(rows)
def main():
 d=pd.concat([audit('BR114',br()),audit('AU5',au())],ignore_index=True)
 d.to_csv(D/'envelope_windows.csv',index=False)
 res=[]
 for tag,z in d[d.actual_positive].groupby('data'):
  for name,v in [('all',z),('forced_positive',z[z.guaranteed]),('others',z[~z.guaranteed])]:
   res.append([tag,name,len(v),v.guaranteed.sum(),sum(~v.positive),v.alpha0.median(),v.earliest_candidates.mean(),100*v.fraction_candidates.mean(),v.actual_feasible.sum(),v.positive_rule_distance_min.mean(),v.positive_rule_distance_min.max(),(v.positive&~v.p_feasible).sum()])
 t=pd.DataFrame(res,columns=['data','subset','n','guaranteed','day_zero','alpha0_median','mean_candidate_count','candidate_pct','obs_inside','minimum_min_mean','minimum_min_max','positive_outside'])
 t.to_csv(D/'envelope.csv',index=False);print(t.round(4).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(1):main()

