"""Diagnostic historical-channel interventions. No change to any weight, target, weather forecast or eligibility rule."""
from pathlib import Path
import sys,os,itertools,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnose import *
def macro(a):return a.groupby(['seed','site'])[measures].mean().groupby(level=0).mean()
measures=['zero','mix','res','pred_peak','peak_error_pp','time','day_cancelled','eta','nrmse']
names=['POA','GHI','temp','wind']
def label(n):
 return '+'.join(k for j,k in enumerate(names) if (n>>j)&1) or 'intact'
def experiment():
 z=br();zz=br_inputs();b=np.isin(zz['rows'],z['rows'])
 x=zz['x'];w=zz['w'];ii=np.arange(len(z['y']));m=z['f'][:,:,4]>.05;out=[]
 for mask in range(16):
  w1=dict(zz);w1['x']=x.copy()
  for j in range(4):
   if (mask>>j)&1:w1['x'][:,:,[j+1,j+6]]=0
  orig=prep(w1,'PG8');a=orig[1].numpy()[b]
  assert np.array_equal(w,w1['w']) and np.array_equal(x[:,:,0],w1['x'][:,:,0]) and np.array_equal(x[:,:,5],w1['x'][:,:,5])
  for k in ['PG8','GRU']:
   for sd in range(42,47):
    t={g:v[b] for g,v in trace(w1,k,sd,k=='PG8').items()};p=t['power']
    if mask==0:assert np.array_equal(p,z[k+'__'+str(sd)])
    met=score(p,z['y'],m)
    h=dict(site=z['site'],row_id=z['rows'],arm=k,mask=mask,missing=label(mask),seed=sd,zero=met['miss']*100,pred_peak=100*met['p_peak'],peak_error_pp=met['peak_mae_pp'],time=met['time_mae'],sse=(((p-z['y'])**2)*m).sum(1),n_day=m.sum(1),day_cancelled=100*(m&(p==0)).sum(1)/m.sum(1))
    if k=='PG8':
     im=np.where(m,t['mix'],-np.inf).argmax(1)
     h.update(mix=t['mix'][ii,im]*100,res=t['res'][ii,im]*100,eta=a[:,0])
    out.append(pd.DataFrame(h))
 u=pd.concat(out,ignore_index=True);u.to_csv(D/'br_mask_windows.csv',index=False)
 g=['arm','mask','missing','seed','site'];q=u.groupby(g);j=q[measures[:-1]].mean()
 j['nrmse']=100*np.sqrt(q.sse.sum()/q.n_day.sum())
 s=j.groupby(level=[0,1,2,3]).mean()
 s.to_csv(D/'br_mask_seed.csv')
 av=s.groupby(level=[0,1,2]).mean()
 av['zero_count']=u.groupby(['arm','mask','missing']).zero.sum().div(100).round().astype(int)
 av.to_csv(D/'br_mask_summary.csv')
 print(av[['zero_count','pred_peak','peak_error_pp','time','mix','res','eta','nrmse']].loc[['PG8','GRU']].round(3).to_string())
 vals=[]
 for arm in ['PG8','GRU']:
  co=av.loc[arm].reset_index().set_index('mask')
  for field_ in ['zero_count','pred_peak','peak_error_pp','time','nrmse']+(['mix','res'] if arm=='PG8' else []):
   def val(subset):return co.at[subset,field_]
   effects=[]
   for bit in range(4):
    cs=[]
    for perm in itertools.permutations(range(4)):
     key=sum(1<<b for b in perm[:perm.index(bit)])
     cs.append(val(key|(1<<bit))-val(key))
    effects.append(np.mean(cs))
    vals.append(dict(arm=arm,metric=field_,channel=names[bit],intact=val(0),all_missing=val(15),only_this_missing=val(1<<bit),marginal_over_24_orders=np.mean(cs),min_marginal=min(cs),max_marginal=max(cs)))
   assert np.isclose(sum(effects),val(15)-val(0))
 pd.DataFrame(vals).to_csv(D/'br_mask_decomposition.csv',index=False)
if __name__=='__main__':
 with threadpool_limits(1):experiment()
