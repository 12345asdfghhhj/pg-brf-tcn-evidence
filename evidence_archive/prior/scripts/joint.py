"""Exploratory descriptive associations, no changes to the forecasting system. Independent unit = plant/date key, with 5 seed outcomes averaged first."""
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parents[1];D=H/'results'
def build():
 v=pd.read_csv(D/'dispatch_models.csv');a=v[v.arm=='PG8'].copy()
 g=a.groupby('row_id')
 assert g.size().eq(5).all()
 u=g[['site','issue','region','cap_mw','capacity_band','c','y_peak','history_gap1','target_gap1','cohort_gap1','cohort_flag']].first()
 u['false_zero_rate']=100*g.miss.mean();u.loc[u.y_peak<=0,'false_zero_rate']=np.nan
 u['peak_error']=g.peak_mae_pp.mean();u['time_error']=g.time_mae.mean();u['hit60']=100*g.hit60.mean();u['avg_peak']=100*g.p_peak.mean()
 w=pd.read_csv(D/'radiation_windows.csv').set_index('row_id')
 u['absolute_center_error']=w.center_bias_pct.abs();u['center_hourly_mae']=w.center_mae_wm2;u['center_daily']=w.center_kwh;u['satellite_daily']=w.syn_kwh
 t=pd.read_csv(D/'au_seed_gap_pairs.csv')
 u['log2_mw']=np.log2(u.cap_mw);u['history_gap_share_10pp']=u.history_gap1*10;u['target_gap_share_10pp']=u.target_gap1*10;u['daily_disagreement_10pp']=u.absolute_center_error/10;u['c_step_0.1']=u.c*10
 u.to_csv(D/'joint_origin.csv');return u
def regress(u):
 x=['history_gap_share_10pp','target_gap_share_10pp','daily_disagreement_10pp'];col=[]
 for response in ['false_zero_rate','peak_error','hit60','time_error']:
  m=u[u[response].notna()].copy()
  for mode,g,v in [('region_date',['region','issue'],x+['log2_mw']),('site_date',['site','issue'],x),('site_date_plus_c',['site','issue'],x+['c_step_0.1'])]:
   def fit(b):
    z=pd.get_dummies(b[g],drop_first=True,dtype=float).to_numpy()
    xx=np.column_stack([np.ones(len(b)),b[v].to_numpy(),z]);y=b[response].to_numpy()
    beta,_,rank,_=np.linalg.lstsq(xx,y,rcond=None);assert rank==xx.shape[1]
    return beta[1:len(v)+1]
   coef=fit(m)
   lsite=np.array([fit(m[m.site!=k]) for k in m.site.unique()])
   lday=np.array([fit(m[m.issue!=k]) for k in m.issue.unique()])
   for j,feature in enumerate(v):col.append(dict(sample=mode,n=len(m),sites=m.site.nunique(),dates=m.issue.nunique(),response=response,variable=feature,estimate=coef[j],omit_one_site_min=lsite[:,j].min(),omit_one_site_max=lsite[:,j].max(),omit_one_date_min=lday[:,j].min(),omit_one_date_max=lday[:,j].max()))
 r=pd.DataFrame(col);r.to_csv(D/'joint_diagnostics.csv',index=False)
 print(r[r.response.eq('false_zero_rate')].round(3).to_string(index=False))
 # High vs low comparisons within units that have both. No extrapolation to sites which never switch.
 tab=[]
 for k in ['history_gap1','target_gap1']:
  for field in ['c','false_zero_rate','peak_error','hit60']:
   a=u[u[field].notna()].copy();a['exposure']=a[k]>0
   b=a.groupby(['site','exposure'])[field].mean().unstack().dropna();v=b[True]-b[False]
   tab.append(dict(indicator=k,outcome=field,n_sites=len(b),mean_exposed=b[True].mean(),mean_other=b[False].mean(),mean_difference=v.mean(),median_difference=v.median(),n_positive=(v>0).sum(),n_negative=(v<0).sum()))
 a=pd.DataFrame(tab);a.to_csv(D/'within_plant.csv',index=False);print(a.round(4).to_string(index=False))
def overlap(u):
 rows=[]
 for lag in [0,5]:
  d=pd.read_csv(D/'dispatch_windows.csv').query('end_offset_min==@lag').set_index('row_id')
  for crit in ['flag','gap0','gap1','gap5','gap10','avail1']:
   ok=(d['history_'+crit]==0)&(d['target_'+crit]==0)
   for threshold in [5,10,20,None]:
    s=u[ok & (True if threshold==None else (u.absolute_center_error<=threshold))]
    pos=s[s.y_peak>0]
    rows.append([lag,crit,'all' if threshold==None else threshold,len(s),s.site.nunique(),s.issue.nunique(),len(pos),len(pos)*5,round(pos.false_zero_rate.sum()/20),pos.false_zero_rate.mean(),s.peak_error.mean(),s.time_error.mean(),s.hit60.mean()])
 r=pd.DataFrame(rows,columns=['lag','neither','daily_proxy_pct','windows','sites','dates','n_positive','pairs','miss','false_rate','peak_mae','time','hit60']);r.to_csv(D/'condition_sensitivity.csv',index=False)
 print(r.query("neither=='flag' and daily_proxy_pct==10").round(3).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(1):
  u=build();regress(u);overlap(u)

