"""Joint release panel and conditional comparisons. Pooled and equal-plant estimates stay distinct."""
from pathlib import Path
import os,sys,hashlib
import pandas as pd,numpy as np
H=Path(__file__).resolve().parents[1];D=H/'results'
def summarize(x):
 stats=[]
 for title,ok in [('all',x.row_id>=0),('no_cap_both',x.cohort_flag.eq('neither')),('no_gap1_both',x.cohort_gap1.eq('neither')),('no_cap_both_center10',x.cohort_flag.eq('neither')&(x.absolute_center_error<=10)),('no_gap1_both_center10',x.cohort_gap1.eq('neither')&(x.absolute_center_error<=10)),('cap_both',x.cohort_flag.eq('both')),('observed_positive',x.y_peak>0)]:
  for name,b in x[ok].groupby('arm'):
   g=b.groupby(['site','seed']);a=g[['peak_mae_pp','peak_time_ae_min','hit60','both','y_peak','p_peak']].mean().mean();p=b[b.y_peak>0]
   stats.append(dict(subset=title,arm=name,origins=b.row_id.nunique(),sites=b.site.nunique(),dates=b.issue_utc.nunique(),pairs=len(b),pos_pairs=len(p),false_zero=p.miss.sum(),false_pct=100*p.miss.mean(),positive_only_peak_mae_pct=p.peak_mae_pp.mean(),pooled_peak_pct=b.peak_mae_pp.mean(),macro_peak_pct=a.peak_mae_pp,pooled_time_min=b.peak_time_ae_min.mean(),macro_time_min=a.peak_time_ae_min,pooled_hit60_pct=100*b.hit60.mean(),macro_hit60_pct=100*a.hit60,macro_nrmse=100*np.sqrt(g.day_sse_pu2.sum()/g.day_steps.sum()).mean(),macro_ramp_kw=(g.ramp_ae_sum_kw.sum()/g.ramp_steps.sum()).mean()))
 t=pd.DataFrame(stats);return t
def run():
 R=Path(os.environ['R'])
 t=pd.read_csv(D/'window_trace.csv',low_memory=False);sel=t[t.cohort=='AU5']
 k=['row_id','site','arm','seed']
 meta=pd.read_csv(D/'joint_origin.csv')[['row_id','site','region','capacity_band','c','cohort_flag','cohort_gap1','history_gap1','target_gap1','absolute_center_error','center_hourly_mae','center_daily','satellite_daily']]
 env=pd.read_csv(D/'envelope_windows.csv').query("data=='AU5'")[['row_id','seed','alpha0','guaranteed','earliest_candidates']].assign(arm='PG8')
 b=pd.read_csv(R/'source/clock/06_corrected.csv')
 assert not b.duplicated(k).any() and len(sel)==len(b)==12960
 e=b.merge(sel[k+['y_peak','p_peak','p_zero','y_zero','full_zero','miss','both','hit15','hit30','hit60','time_mae','peak_mae_pp','raw_peak','mix_peak','res_at_mix_peak','n_cancelled','n_mixed_positive','wx_max']],on=k,validate='one_to_one')
 assert len(e)==len(b) and np.array_equal(e.peak_time_ae_min,e.time_mae) and np.allclose(e.peak_mae_pp,100*e.peak_ae_pu,atol=1e-7)
 e=e.drop(columns='time_mae').merge(meta,on=['row_id','site'],validate='many_to_one').merge(env,on=['row_id','seed','arm'],how='left',validate='many_to_one')
 assert len(e)==12960 and e.groupby(['arm','seed']).size().eq(864).all()
 e.to_csv(D/'AU_panel.csv',index=False,encoding='utf-8-sig')
 s=summarize(e);s.to_csv(D/'AU_support.csv',index=False)
 print(s[s.subset.isin(['no_cap_both_center10','no_cap_both','all'])&s.arm.isin(['PG8','GRU','lag24_fallback'])][['subset','arm','origins','pos_pairs','false_zero','positive_only_peak_mae_pct','pooled_peak_pct','macro_peak_pct','macro_time_min']].round(3).to_string(index=False))
 d=pd.read_csv(R/'source/rev5/csv/01_loss.csv')
 d=d[d.arm.isin(['equal_PG8_composite','equal_GRU_composite'])].copy();d['arm']=d.arm.map({'equal_PG8_composite':'PG8','equal_GRU_composite':'GRU'})
 rr=t[t.cohort=='BR114'].copy();rr['site']=rr.site.astype(int)
 m=d.merge(rr[k+['y_peak','p_peak','p_zero','y_zero','miss','both','hit15','hit30','hit60','other_segment','time_mae','mix_peak','res_at_mix_peak','peak_mae_pp']],on=k,validate='one_to_one')
 common=set(pd.read_csv(R/'results/common79.csv').row_id)
 m['is_common79']=m.row_id.isin(common);assert m.is_common79.sum()==790 and len(m)==1140
 assert np.array_equal(m.peak_time_ae_min,m.time_mae)
 m.drop(columns='time_mae').to_csv(D/'BR114_panel.csv',index=False,encoding='utf-8-sig')
 z=[]
 for file in sorted((H/'scratch/proof_tables').glob('*.csv')):
  r=H/'scratch/recheck_original/results'/file.name
  sha=lambda p:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
  z.append([file.name,len(pd.read_csv(file)),sha(file),sha(r),sha(file)==sha(r)])
 v=pd.DataFrame(z,columns=['name','rows','fresh_sha256_lf','archive_sha256_lf','same'])
 assert len(v)==43 and v.same.all();v.to_csv(D/'table_replay.csv',index=False)
 print(len(v),'files match. table inputs from original package only.')
if __name__=='__main__':run()

