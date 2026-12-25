"""Check intervening five-minute market intervals. Never read extra plant power or forecast targets."""
from pathlib import Path
import hashlib,zipfile,json,os
import pandas as pd,numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel import summarize
H=Path(__file__).resolve().parents[1];D=H/'results';Q=H/'scratch'
e=pd.read_csv(Q/'dispatch_join.csv.gz',usecols=['end_offset_min','row_id','site','role','time_nem','cap_mw','SEMIDISPATCHCAP'])
e=e[e.end_offset_min==0].drop(columns='end_offset_min');e['time_nem']=pd.to_datetime(e.time_nem)
q=pd.concat([e.assign(offset=j,time_nem=e.time_nem+pd.Timedelta(minutes=j)) for j in [-5,0,5]],ignore_index=True)
assert not q.duplicated(['row_id','role','time_nem']).any()
keep=set(pd.DatetimeIndex(q.time_nem.unique()).strftime('%Y/%m/%d %H:%M:%S'));sites=set(q.site)
res=[]
for month in ['09','10']:
 p=Q/'dispatch'/('DISPATCHLOAD_'+month+'.zip')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==next(r['sha256'] for r in json.loads((H/'logs/dispatch_files.json').read_bytes()) if r['path']==p.name)
 with zipfile.ZipFile(p) as z,z.open(z.namelist()[0]) as f:
  for v in pd.read_csv(f,skiprows=1,usecols=['SETTLEMENTDATE','DUID','INTERVENTION','SEMIDISPATCHCAP','UIGF','TOTALCLEARED'],encoding='latin1',dtype=str,chunksize=400000):
   b=v.loc[v.SETTLEMENTDATE.isin(keep)&v.DUID.isin(sites)]
   if len(b):res.append(b)
 print(month,'complete',flush=True)
x=pd.concat(res,ignore_index=True)
assert x.INTERVENTION.eq('0').all()
x=x.rename(columns={'DUID':'site','SEMIDISPATCHCAP':'cap_flag'});x['time_nem']=pd.to_datetime(x.SETTLEMENTDATE,format='%Y/%m/%d %H:%M:%S')
w=q.merge(x,how='left',on=['time_nem','site'],validate='many_to_one')
assert not w.isna().any().any()
w['flag']=w.cap_flag.eq('1');w['gap1']=w.flag&((w.UIGF.astype(float)-w.TOTALCLEARED.astype(float))>.010000001*w.cap_mw)
assert (w[w.offset==0].flag==w[w.offset==0].SEMIDISPATCHCAP).all()
u=w.groupby(['row_id','role']).agg(n=('flag','size'),n_flag=('flag','sum'),n_gap1=('gap1','sum')).unstack()
u.columns=['dense_'+b+'_'+a for a,b in u.columns];u=u.reset_index()
u['no_dense_flag']=(u.dense_history_n_flag+u.dense_target_n_flag)==0;u['no_dense_gap1']=(u.dense_history_n_gap1+u.dense_target_n_gap1)==0
u.to_csv(D/'dispatch_dense_windows.csv',index=False)
w[['row_id','role','time_nem','offset','flag','gap1']].to_csv(D/'dispatch_dense_flags.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
panel=pd.read_csv(D/'AU_panel.csv').merge(u,on='row_id',validate='many_to_one')
assert (panel.loc[panel.no_dense_flag,'cohort_flag']=='neither').all()
panel['cohort_flag']=np.where(panel.no_dense_flag,'neither','any')
panel['cohort_gap1']=np.where(panel.no_dense_gap1,'neither','any')
r=summarize(panel);r=r[r.subset.str.startswith('no_')].copy();r['subset']='dense_'+r.subset
r.to_csv(D/'dispatch_dense_support.csv',index=False)
print(len(w),'daylight 5-minute intervals')
print(r[(r.arm.isin(['PG8','lag24_fallback','GRU']))&r.subset.str.contains('cap_both')][['subset','arm','origins','sites','pos_pairs','false_zero','macro_peak_pct','pooled_peak_pct','macro_time_min']].round(3).to_string(index=False))


