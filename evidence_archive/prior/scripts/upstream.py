"""Trace selected source TRAIN rows to the supplied BR-PVGen cleaned CSV. Decode only whitelisted power and weather records."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gate import *
def run():
 meta=pd.read_csv(D/'label_lineage.csv');z=meta[meta.fit].reset_index(drop=True)
 ids=allowed()['fit'];assert np.array_equal(ids,z.row_id)
 _,f,y,c,ts,site,names=take(ids)
 m=f[:,:,4]>.05;dates=ts[:,None]+np.arange(96)[None,:]*np.timedelta64(15,'m')
 assert np.array_equal(ts,pd.to_datetime(z.issue_utc).to_numpy(dtype='datetime64[ns]'))
 records=[];hashes=[]
 for name,q in z.groupby('site'):
  path=Path(os.environ.get('BR_UPSTREAM','D:/wind3/data/cleaned1/data/clean/br_pvgen_clean'))/(name+'_clean.csv')
  hashes.append((name,A.sha(path)))
  ix=q.index.to_numpy();wanted=dates[ix].ravel();assert len(wanted)==len(np.unique(wanted))
  tt=pd.read_csv(path,usecols=['datetime_utc','split'])
  allowed_times=pd.to_datetime(tt.datetime_utc,utc=True).dt.tz_localize(None).isin(wanted)
  rows=set((tt.index[allowed_times&tt.split.eq('train')]+1).to_numpy().tolist())
  assert len(rows)==len(wanted),(name,len(rows),len(wanted))
  cols=['datetime_utc','ps_id','p_ac_kw','p_dc_kw','is_day','poa','ghi','t_amb','wind_speed','interp_ac','interp_poa','split']
  v=pd.read_csv(path,skiprows=lambda i:i>0 and i not in rows,usecols=cols)
  assert (v.ps_id==name).all() and (v.split=='train').all()
  v.index=pd.to_datetime(v.datetime_utc,utc=True).dt.tz_localize(None);v=v.loc[wanted]
  def a(k):return v[k].to_numpy(float).reshape(-1,96)
  ac=a('p_ac_kw')/c[ix,None];day=a('is_day');missing=np.isnan(day)
  g=(np.nan_to_num(day)==0)&(ac>.01)
  np.testing.assert_allclose(y[ix],np.where(g,0,np.clip(ac,0,1.05)),rtol=0,atol=1.5e-7)
  fix=m[ix]&g;assert (fix.sum(1)==q.legacy_gate_steps).all()
  valid_poa=np.isfinite(a('poa'));valid_ghi=np.isfinite(a('ghi'));available=np.stack([np.isfinite(a(k)) for k in ['poa','ghi','t_amb','wind_speed']],-1).any(2)
  interp=np.nan_to_num(a('interp_ac'))>0;dcp=a('p_dc_kw')>0
  mx=np.where(m[ix],ac,-np.inf).argmax(1);ii=np.arange(len(mx))
  s=q[['row_id','site','issue_utc','missing4','artificial_zero','legacy_gate_steps','target_zero']].copy()
  for label,check in [('dayflag_missing',missing),('dayflag_zero',day==0),('poa_nan',~valid_poa),('ghi_nan',~valid_ghi),('all_met_nan',~available),('interp_ac',interp),('dc_positive',dcp)]:
   s[label+'_steps']=(fix&check).sum(1);s[label+'_at_raw_max']=check[ii,mx]
  s['ac_pu_at_raw_max']=ac[ii,mx]
  s['median_solar_sine_gated']=np.array([np.median(f[ix[i],s1,4]) if s1.any() else np.nan for i,s1 in enumerate(fix)])
  s['solar_sine_at_raw_max']=f[ix,mx,4]
  records.append(s)
 u=pd.concat(records,ignore_index=True)
 u.to_csv(D/'upstream_windows.csv',index=False)
 pd.DataFrame(hashes,columns=['site','sha256']).to_csv(D/'upstream_files.csv',index=False)
 k=[l for l in u if l.endswith('_steps') or l.endswith('_at_raw_max') and not l.startswith(('solar','ac_pu'))]
 result=[]
 for role,ix in [('all',u.index>=0),('erased',u.artificial_zero),('erased_history_missing',u.missing4&u.artificial_zero),('erased_history_available',~u.missing4&u.artificial_zero)]:
  b=u[ix];result.append(dict(group=role,n=len(b),**b[k].sum().to_dict(),median_peak_pu=b.ac_pu_at_raw_max.median(),median_sine_at_raw_max=b.solar_sine_at_raw_max.median()))
 r=pd.DataFrame(result);r.to_csv(D/'upstream.csv',index=False)
 print(r.T.to_string())
if __name__=='__main__':run()

