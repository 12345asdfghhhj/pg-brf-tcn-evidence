import os,sys,cProfile,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
env=dict(np=np,pd=pd,itertools=itertools,MET=['nrmse_pct','peak_kw','peak_pct','peak_time_min','ramp_kw','day_nramp_pct'])
A.take(base/'scripts/paired.py',['compare','holm'],env)
def run():
 v=pd.read_csv(O/'external_windows.csv.gz',low_memory=False);r=[];grid=[];small=[]
 for tag,b in v.groupby('fold'):
  cal=pd.date_range('2025-09-01','2025-10-12') if tag=='AU864' else pd.date_range('2025-04-19','2025-05-08')
  x=pd.read_csv(O/(tag+'_controls.csv'))
  f=pd.concat([b,x],ignore_index=True);f['site']=f.site.astype(str)
  assert f.groupby(['arm','seed']).row_id.nunique().eq(b.row_id.nunique()).all()
  for h in [5,10,15]:
   for t in [30,60,120]:
    ok=(f.peak_ae_pu*100<=h)&(f.peak_time_ae_min<=t)
    a=f.assign(legacy=100*ok,positive=100*(ok&f.peak_positive_both.eq(1)))
    u=a.groupby(['arm','seed','site'])[['legacy','positive']].mean().groupby(level=0).mean().reset_index()
    grid.append(u.assign(fold=tag,height_pct=h,minutes=t,n_origins=b.row_id.nunique()))
  for arm,g in b.groupby('arm'):
   q=g[g.obs>0];small.append([tag,arm,len(q),sum(q.pred==0),sum(q.pred<.01),sum(q.pred<.05),sum(q.pred<.10),q.pred.median(),q.bias_pct.mean()])
  pairs=[]
  for lab in ['old','quality']:
   p='PG8_composite_'+lab;g='GRU_composite_'+lab
   pairs.extend([(p,g),(p,'PG8_original_'+lab),(g,'GRU_original_'+lab)])
   if tag!='BR114':pairs.append((p,'lag24_fallback'))
  for k in ['PG8','GRU']:
   pairs.extend([(k+'_composite_quality',k+'_composite_old'),(k+'_composite_broad',k+'_composite_quality')])
  o=env['compare'](f,cal.strftime('%Y-%m-%d'),pairs,tag)
  o['holm_all_in_cohort']=env['holm'](o.p_exact_week_swap.to_numpy());r.append(o)
 q=pd.concat(r);q.to_csv(O/'paired.csv',index=False);pd.concat(grid).to_csv(O/'joint_grid.csv',index=False)
 s=pd.DataFrame(small,columns=['fold','arm','positive_pairs','zero','under_1pct','under_5pct','under_10pct','median_pred_pu','bias_pct']);s.to_csv(O/'low_output.csv',index=False)
 print(s[(s.fold=='AU864')&s.arm.str.contains('PG8_composite')].to_string(index=False))
 print(q[(q.model=='PG8_composite_quality')&q.reference.isin(['PG8_composite_old','GRU_composite_quality'])&q.metric.isin(['peak_pct','peak_time_min','nrmse_pct'])][['cohort','reference','metric','delta','lower','upper','valid_draws','p_exact_week_swap']].round(4).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(1):run()

