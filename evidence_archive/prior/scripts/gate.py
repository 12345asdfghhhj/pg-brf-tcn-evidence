"""Read only frozen source fit and previously exposed TRAIN-only evaluation rows."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source_truth import *
def shaidx(x):return hashlib.sha256(np.array(x,dtype='<i8').tobytes()).hexdigest()
ctx=dict(np=np,zipfile=zipfile,struct=struct)
A.take(R/'source/frozen/cross_loss_v2.py',['rows_only'],ctx)
DATA=Path(os.environ.get('BR_X','D:/wind3/outputs/c1_round1/data.npz'))
WX=Path(os.environ.get('BR_WX','D:/wind3/outputs/hourly24/hourly24.npz'))
def allowed():
 h=A.load(R/'source/april/weather_and_history.json')
 r=pd.read_csv(R/'source/april/roles_metadata.csv');ids=r.loc[r.fit,'row'].to_numpy()
 q=pd.read_csv(R/'source/april/april51_error_sums.csv').query("model=='R2' and seed==42")
 apr=q.row_id.to_numpy()
 assert shaidx(apr)==h['test_row_hash'] and shaidx(ids)==h['fit_row_hash']
 roles={'fit':ids,'april':apr};roll=pd.read_csv(base/'csv/09_rolling_gru.csv')
 for a,b,nt,nv,ht,hv in A.load(base/'checks/04_05_lock.json')['split']:
  rows=np.sort(roll.loc[roll.fold.eq(a),'row_id'].unique())
  assert len(rows)==nv and shaidx(rows)==hv
  roles[a]=rows
 return roles
def take(ids):
 with np.load(DATA,allow_pickle=False) as npz:ts=npz['issue'][ids].astype('datetime64[ns]');site=npz['site'][ids]
 names=np.load(Path(os.environ.get('BR_NAMES','D:/wind3/outputs/mainline/sp_holdout/dataset_sp.npz')),allow_pickle=False)['sites']
 assert set(names[site]).isdisjoint(c1.HOLDOUT)
 x,f,y,c=(ctx['rows_only'](DATA,k,ids,ids) for k in ['x','f','y','cap'])
 return x,f,y,c.reshape(-1),ts,site,names
def gate():
 roles=allowed();ids=np.unique(np.concatenate(list(roles.values())))
 x,f,y,c,ts,site,names=take(ids)
 X=c[:,None];met=pd.DataFrame(dict(row_id=ids,site_code=site,site=names[site],issue_utc=ts,missing4=~(x[:,:,6:10]>.5).any((1,2))))
 raw=np.empty_like(y,dtype=float);clean=raw.copy();night=np.zeros(y.shape,bool);isday=night.copy();gap=night.copy()
 out=[];hist=np.zeros_like(x)
 for k in sorted(np.unique(site)):
  ix=np.flatnonzero(site==k);ns=ts[ix].astype('i8')
  t=ns[:,None]+np.arange(96)*c1.STEP_NS
  prev=ns[:,None]+np.arange(-103,-7)*c1.STEP_NS
  times=pd.to_datetime(np.unique(np.r_[t.ravel(),prev.ravel()]),unit='ns',utc=True)
  p=Path(os.environ.get('BR_TRAIN','D:/wind3/outputs/stage1/cleaned'))/(names[k]+'.parquet')
  frame=pd.read_parquet(p,columns=list(c1.SOURCE_COLUMNS)+['p_ac_kw','flag_night_gen'],filters=[('split','==','train'),('datetime_utc','in',times.to_pydatetime().tolist())])
  assert frame.datetime_utc.is_unique
  frame.index=pd.DatetimeIndex(frame.pop('datetime_utc')).as_unit('ns').asi8
  cap=float(frame.capacity_mw.dropna().unique().item())*1000
  assert np.all(c[ix]==cap)
  hist[ix],ff,_=c1.delayed_inputs(frame,ns,cap)
  np.testing.assert_allclose(ff,f[ix],atol=1e-6,rtol=0)
  slab=frame.reindex(t.ravel())
  def fld(key):return slab[key].to_numpy().reshape(-1,96)
  raw[ix]=fld('p_ac_raw_kw')/cap;clean[ix]=fld('p_ac_kw')/cap
  night[ix]=fld('flag_night_gen')==1;isday[ix]=fld('is_day')==1;gap[ix]=fld('flag_data_gap')!=0
  out.append([names[k],A.sha(p),len(ix)])
 assert np.array_equal(hist,x)
 np.testing.assert_allclose(clean,y,atol=1.5e-7,rtol=0)
 assert np.isfinite(raw).all()
 cc=np.clip(raw,0,1.05)
 assert np.array_equal(night,(~isday)&(cc>.01))
 np.testing.assert_allclose(np.where(night,0,cc),y,atol=1.5e-7,rtol=0)
 m=f[:,:,4]>.05;fix=m&night
 yp=np.where(fix,cc,y).astype('f4')
 mx=lambda q:np.max(np.where(m,q,-np.inf),1)
 arg=lambda q:np.where(m,q,-np.inf).argmax(1)
 met['day_steps']=m.sum(1);met['legacy_gate_steps']=fix.sum(1);met['any_gate']=fix.any(1)
 met['day_gap']=(m&gap).any(1)
 met['archived_peak']=mx(y);met['sensitivity_peak']=mx(yp);met['raw_peak']=mx(raw)
 met['target_zero']=mx(y)==0;met['nonpositive_raw']=mx(raw)<=0
 met['artificial_zero']=met.target_zero&~met.nonpositive_raw
 met['peak_changed']=mx(y)!=mx(yp);met['time_changed']=arg(y)!=arg(yp)
 met['old_peak_slot']=arg(y);met['sensitivity_peak_slot']=arg(yp)
 assert np.array_equal(met.artificial_zero,(mx(y)==0)&(mx(yp)>0))
 met['fit']=np.isin(ids,roles['fit']);met['april']=np.isin(ids,roles['april'])
 met['rolling']=np.isin(ids,np.concatenate([roles[k] for k in roles if k.startswith('20')]))
 met.to_csv(D/'label_lineage.csv',index=False)
 pd.DataFrame(out,columns=['site','parquet_sha256','n_used']).to_csv(D/'parquet_sha256.csv',index=False)
 groups=[]
 for label,use in [('fit',met.fit),('april',met.april),('rolling',met['rolling'])]+[(k,np.isin(ids,roles[k])) for k in roles if k.startswith('20')]:
  for band,sel in [('all',use),('missing',use&met.missing4),('available',use&~met.missing4)]:
   z=met[sel];groups.append(dict(role=label,weather=band,n=len(z),sites=z.site.nunique(),day_steps=z.day_steps.sum(),gate_steps=z.legacy_gate_steps.sum(),affected=z.any_gate.sum(),peak_changed=z.peak_changed.sum(),time_changed=z.time_changed.sum(),original_zero=z.target_zero.sum(),zero_with_raw_positive=z.artificial_zero.sum(),still_no_raw_positive=z.nonpositive_raw.sum(),day_gap=z.day_gap.sum(),old_peak=z.archived_peak.mean(),new_peak=z.sensitivity_peak.mean()))
 pd.DataFrame(groups).to_csv(D/'gate_audit.csv',index=False);print(pd.DataFrame(groups)[:9].round(4).to_string(index=False))
 np.savez_compressed(Q/'gate.npz',ids=ids,y=yp)
if __name__=='__main__':gate()

