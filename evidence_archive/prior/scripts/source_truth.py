"""Trace already fitted rows to historical power channels. No other labels, no changes."""
from pathlib import Path
import sys,os,zipfile,struct
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mechanism import *
import c1_data as c1
def main():
 df=pd.read_csv(R/'source/april/roles_metadata.csv').query('fit').reset_index(drop=True)
 idx=df.row.to_numpy('<i8');assert len(idx)==2016 and hashlib.sha256(idx.tobytes()).hexdigest()==A.load(base/'checks/01_lock.json')['fit']
 ctx=dict(np=np,zipfile=zipfile,struct=struct)
 A.take(R/'source/frozen/cross_loss_v2.py',['rows_only'],ctx)
 x,f,y=(ctx['rows_only'](Path(os.environ.get('BR_X','D:/wind3/outputs/c1_round1/data.npz')),k,idx,idx) for k in ['x','f','y'])
 names=np.load(Path(os.environ.get('BR_NAMES','D:/wind3/outputs/mainline/sp_holdout/dataset_sp.npz')),allow_pickle=False)['sites']
 records=[];source=Path(os.environ.get('BR_TRAIN','D:/wind3/outputs/stage1/cleaned'))
 for k,g in df.groupby('site'):
  site=names[int(k)];assert site not in c1.HOLDOUT
  ix=g.index.to_numpy();ns=pd.DatetimeIndex(pd.to_datetime(g.issue_utc,utc=True)).as_unit('ns').asi8
  target=ns[:,None]+np.arange(96)*c1.STEP_NS
  hist=ns[:,None]+np.arange(-103,-7)*c1.STEP_NS
  times=pd.to_datetime(np.unique(np.r_[target.ravel(),hist.ravel()]),unit='ns',utc=True)
  ts=pd.read_parquet(source/(site+'.parquet'),columns=list(c1.SOURCE_COLUMNS)+['p_ac_kw'],filters=[('split','==','train'),('datetime_utc','in',times.to_pydatetime().tolist())])
  assert ts.datetime_utc.is_unique
  ts.index=pd.DatetimeIndex(ts.pop('datetime_utc')).as_unit('ns').asi8
  cap=float(ts.capacity_mw.dropna().unique().item())*1000
  a,ff,_=c1.delayed_inputs(ts,ns,cap)
  np.testing.assert_allclose(x[ix],a,rtol=0,atol=1e-6);np.testing.assert_allclose(f[ix],ff,rtol=0,atol=1e-6)
  meter=ts.reindex(target.ravel());raw=meter.p_ac_raw_kw.to_numpy().reshape(-1,96)/cap;cl=meter.p_ac_kw.to_numpy().reshape(-1,96)/cap
  gap=(meter.flag_data_gap.to_numpy().reshape(-1,96)!=0)
  m=f[ix,:,4]>.05
  missing=~(x[ix,:,6:10]>.5).any((1,2))
  mx=lambda q:np.max(np.where(m,q,-np.inf),axis=1)
  one=pd.DataFrame(dict(site=site,row_id=idx[ix],missing=missing,zero=mx(y[ix])==0,day_raw_all_nonpositive=mx(raw)<=0,day_raw_finite=np.all(np.isfinite(raw)|~m,axis=1),day_gap=np.any(gap&m,axis=1),raw_peak=mx(raw),label_peak=mx(y[ix]),clean_peak=mx(cl),abs_peak_change=abs(mx(y[ix])-mx(raw)),target_near_zero=mx(y[ix])<.1))
  records.append(one)
 t=pd.concat(records)
 v=t.groupby(['missing','zero']).agg(n=('site','size'),n_sites=('site','nunique'),no_raw_positive=('day_raw_all_nonpositive','sum'),all_finite=('day_raw_finite','sum'),any_day_gap=('day_gap','sum'),max_delta=('abs_peak_change','max'),median_raw_peak=('raw_peak','median'))
 v.to_csv(D/'source_label_audit.csv');print(v.to_string());print('raw nonzero train zero peak',len(t[t.zero&~t.day_raw_all_nonpositive]))
 t.groupby(['site','missing']).agg(n=('row_id','size'),n_zero=('zero','sum'),n_nonpositive_raw=('day_raw_all_nonpositive','sum'),n_day_gap=('day_gap','sum'),mean_peak_pu=('label_peak','mean')).to_csv(D/'source_raw_by_site.csv')
if __name__=='__main__':main()

