import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
def macro(x,f):return x.groupby(['seed','site'])[f].mean().groupby(level=0).mean().mean()
def addhits(x):
 return x.assign(hit15=x.both&(x.time_mae<=15),hit30=x.both&(x.time_mae<=30),hit60=x.both&(x.time_mae<=60))
def narr(t):
 h=t[t.cohort=='BR114'].copy()
 s=h.pivot(index=['site','row_id','seed'],columns='arm',values=['time_mae','other_segment','both'])
 assert s['both'].all().all()
 cat=s['other_segment']['PG8'].astype(int)*2+s['other_segment']['GRU'].astype(int)
 tab=[];sched=[]
 for j,g in enumerate(['same','only GRU across','only PG8 across','both across']):
  z=s.loc[cat==j];a=z['time_mae']['PG8'].astype(float);b=z['time_mae']['GRU'].astype(float)
  dn=(s['time_mae']['PG8'].astype(float)-s['time_mae']['GRU'].astype(float))
  contrib=(dn*(cat==j)).groupby(level=['site','seed']).mean().mean()
  tab.append([g,len(z),len(set(z.index.get_level_values('row_id'))),a.mean(),b.mean(),contrib])
 tmp=pd.DataFrame(tab,columns=['type','seed_origins','unique_origins','PG8_pooled_min','GRU_pooled_min','delta_contribution_min_macro'])
 assert abs(sum(tmp.delta_contribution_min_macro)+31.84300407925408)<1e-8
 tmp.to_csv(D/'br_segment.csv',index=False);print(tmp.round(2).to_string(index=False))
 r=h.groupby(['site','row_id','seed']).size();assert r.eq(2).all()
 for g,y in h.groupby('arm'):
  parts=y.assign(across=y.time_mae*y.other_segment,within=y.time_mae*(~y.other_segment),late=(y.shift_min>0).astype(float),med=y.time_mae)
  cols=['time_mae','across','within','other_segment','late','hit15','hit30','hit60','shift_min']
  st=parts.groupby(['site','seed'])[cols].mean()
  st.to_csv(D/f'br_timing_{g}_site_seed.csv')
  sched.append(dict(arm=g,**st.mean().to_dict(),pooled_median=float(parts.time_mae.median()),tie_count=(parts.ties>1).sum(),both_positive=int(parts.both.sum())))
 df=pd.DataFrame(sched);df.to_csv(D/'br_timing.csv',index=False);print(df.round(4).to_string(index=False))
 a,b=[h[h.arm==k].groupby(['seed','site','region']).time_mae.mean().reset_index() for k in ['PG8','GRU']]
 z=a.merge(b,on=['seed','site','region'],suffixes=['_PG8','_GRU']);z['delta']=z.time_mae_PG8-z.time_mae_GRU
 delta=z.groupby(['region','site']).mean(numeric_only=True).drop(columns='seed')
 print('Site means',delta.delta.round(2).to_dict())
 delta['leave_one_site_out']=(delta.delta.sum()-delta.delta)/(len(delta)-1)
 delta.to_csv(D/'br_timing_site.csv');z.groupby('seed')[['time_mae_PG8','time_mae_GRU','delta']].mean().to_csv(D/'br_timing_seed.csv')
 au=t[(t.cohort=='AU5')].copy();au['invalid_time_component']=au.time_mae*~au.both
 au['valid_time_component']=au.time_mae*au.both
 s=au.groupby('arm')[['time_mae','invalid_time_component','valid_time_component','both','hit15','hit30','hit60']].mean()
 s.to_csv(D/'au_time_all.csv');print(s.round(4).to_string())
 p=au[au.arm=='PG8'];g=au[au.arm=='GRU'];lag=au[au.arm=='lag24_fallback']
 k=p.merge(g,on=['row_id','seed','site'],suffixes=['_p','_g']).merge(lag[['row_id','both','time_mae']],on='row_id')
 d=[]
 for key,sel in [('PG8 and GRU',k.both_p&k.both_g),('PG8 and lag',k.both_p&k.both),('GRU and lag',k.both_g&k.both),('all three',k.both_p&k.both_g&k.both)]:
  a=k[sel]
  d.append([key,len(a),a.row_id.nunique(),a.site.nunique(),a.time_mae_p.mean() if key!='GRU and lag' else None,a.time_mae_g.mean() if key!='PG8 and lag' else None,a.time_mae.mean() if key!='PG8 and GRU' else None])
 both_sel=k.both_p&k.both_g&k.both
 allfit=k[both_sel.groupby(k.row_id).transform('all')]
 d.append(['all seeds and lag',len(allfit),allfit.row_id.nunique(),allfit.site.nunique(),allfit.time_mae_p.mean(),allfit.time_mae_g.mean(),allfit.time_mae.mean()])
 tab=pd.DataFrame(d,columns=['positive_pair','pairs','windows','sites','PG8_min_pooled','GRU_min_pooled','lag_min_pooled']);tab.to_csv(D/'au_positive_intersections.csv',index=False);print(tab.round(2).to_string(index=False))
def roll():
 cp=pd.read_csv(base/'csv/09_rolling_gru.csv')
 ab=pd.read_csv(base/'csv/04_drop_curve.csv')
 we=pd.read_csv(base/'csv/05_uniform.csv')
 items=[cp,ab[ab.arm!='PG8'],we[we.arm!='PG8']]
 u=pd.concat(items);assert not u.duplicated(['fold','arm','seed','site','row_id']).any()
 u=addhits(u.rename(columns={'peak_time_ae_min':'time_mae','peak_positive_both':'both'}))
 cols=['time_mae','both','hit15','hit30','hit60']
 per=u.groupby(['fold','seed','site','arm'])[cols].mean().groupby(level=[0,1,3]).mean()
 tab=per.groupby('arm').mean()
 tab['n_nonpositive']=u.groupby('arm').both.agg(lambda x:(x==0).sum())
 tab['n_pairs']=u.groupby('arm').both.size()
 tab.to_csv(D/'rolling_timing.csv')
 m=per.time_mae.unstack('arm');m['PG8_minus_GRU']=m.PG8-m.GRU
 m.to_csv(D/'rolling_timing_9.csv');print(tab.round(3).to_string())
 z=pd.read_csv(R/'results/nine_pairs.csv')
 assert np.allclose(z.delta_peak_time_min,m.PG8_minus_GRU)
def pairstats():
 f=pd.read_csv(base/'csv/01_loss.csv');f=f[f.arm.isin(['equal_PG8_composite','equal_GRU_composite'])].copy()
 f['date']=pd.to_datetime(f.issue_utc,utc=True).dt.dayofyear
 days=f.date.max()-f.date.min()+1;assert days==20
 g=f[f.arm.str.startswith('equal_PG8')].merge(f[f.arm.str.startswith('equal_GRU')],on=['date','row_id','seed','site'],suffixes=['_p','_g'])
 assert len(g)==570
 import itertools
 rng=np.random.default_rng(20261210);sel=((rng.integers(0,20,(4000,3))[:,:,None]+np.arange(7))%20).reshape(4000,-1)[:,:20]
 W=np.stack([(sel==i).sum(1) for i in range(20)],axis=1)
 swap=np.array(list(itertools.product([1,-1],repeat=3)))[:,np.arange(days)//7]
 nums=[]
 for tol in [0,15,30,60]:
  p,h=g.peak_time_ae_min_p,g.peak_time_ae_min_g
  if tol:p=(p<=tol).astype(float)*100;h=(h<=tol).astype(float)*100
  sign=[];boot=[]
  for st in sorted(g.site.unique()):
   b=g.site==st;i=(g.date[b]-g.date.min()).to_numpy()
   weights=np.bincount(i,minlength=days)
   y=np.bincount(i,weights=(p[b]-h[b]),minlength=days)
   den=W@weights
   boot.append(np.divide(W@y,den,out=np.full(4000,np.nan),where=den>0))
   sign.append(swap@y/weights.sum())
  va=np.mean(boot,0);pv=np.mean(sign,0)
  lo,hi=np.nanpercentile(va,[2.5,97.5]);pr=np.mean(abs(pv)>=abs(pv[0])-1e-9)
  nums.append([tol,p.groupby(g.site).mean().mean(),h.groupby(g.site).mean().mean(),pv[0],lo,hi,pr,np.isfinite(va).sum()])
 p=pd.DataFrame(nums,columns=['tolerance_min_0_is_time_MAE','PG8','GRU','difference','lo','hi','p_swap','retained'])
 p.to_csv(D/'br_hit_contrasts.csv',index=False);print(p.round(4).to_string(index=False))
if __name__=='__main__':
 t=pd.read_csv(D/'window_trace.csv')
 narr(t);roll();pairstats()
