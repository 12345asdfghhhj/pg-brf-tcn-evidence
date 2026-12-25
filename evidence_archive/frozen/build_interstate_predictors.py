"""Predictor assembly only: no future labels or solar/weather measurements as forecasts."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,inspect,importlib.util,datetime as dt
O=Path(r'D:\wind3_peak_interstate_data_20261210');R=Path(r'D:\wind3')
J=lambda p:json.loads(p.read_text(encoding='utf8')); H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
M=J(O/'COHORT_GEOMETRY_LOCK.json'); assert (O/'EVAL_LOCK.json').exists()
src=R/'src/peak/c1_data.py';sp=importlib.util.spec_from_file_location('c1orig',src);c1=importlib.util.module_from_spec(sp);sp.loader.exec_module(c1)
def make_adapter(state):
 lat,lon=M['states'][state];zone={'GO':'America/Sao_Paulo','BA':'America/Bahia','MS':'America/Campo_Grande'}[state];src1=inspect.getsource(c1.calendar_and_reference)
 for old,new in [('America/Sao_Paulo',zone),('np.deg2rad(-22.5)',f'np.deg2rad({lat})'),('- 4 * 48',f'+ 4 * ({lon})')]:
  assert old in src1;src1=src1.replace(old,new)
 env=dict(np=np,pd=pd,STEPS=96,STEP_NS=c1.STEP_NS,DELAY_STEPS=8,OBS=c1.OBS);exec(src1,env);exec(inspect.getsource(c1.delayed_inputs),env)
 return env['calendar_and_reference'],env['delayed_inputs'],zone
def flags(code,start,end):
 raw=R/f'data/cleaned1/data/clean/br_pvgen_clean/PS_{code:03d}_clean.csv'
 part=pd.read_csv(raw,usecols=['datetime_utc','split','interp_ac']); t=pd.to_datetime(part.datetime_utc,utc=True);v=part[(part.split=='train') & (t>=start)&(t<=end)].copy();v.index=pd.to_datetime(v.datetime_utc,utc=True).astype('datetime64[ns, UTC]').array.asi8
 return v['interp_ac']
def pv_history(site,lo,hi):
 p=R/f'outputs/stage1/cleaned/PS_{site:03d}.parquet'
 d=pd.read_parquet(p,columns=['datetime_utc','capacity_mw',*c1.OBS,'flag_data_gap'],filters=[('split','==','train'),('datetime_utc','>=',lo.to_pydatetime()),('datetime_utc','<=',hi.to_pydatetime())])
 d.index=pd.to_datetime(d.datetime_utc,utc=True).astype('datetime64[ns, UTC]').array.asi8
 assert d.index.is_unique and len(d)>0 and d.index.max()<=hi.value
 return d
def build():
 z=np.load(O/'weather.npz');days=z['days'].tolist();W=z['hourly'];out={k:[] for k in ['x','f','w','rows','site','state','issue','cap','peak_pu','age']};logs=[];capa={}
 for code in range(42,52):
  state=M['site_states'][str(code)];cal,inp,tz=make_adapter(state);si=M['state_order'].index(state)
  first=pd.Timestamp(days[0],tz='UTC')-pd.Timedelta(days=3);last=pd.Timestamp(days[-1],tz='UTC')+pd.Timedelta(hours=10)
  fl=flags(code,first,last)
  for i,day in enumerate(days):
   if not z['usable'][i]:continue
   t=pd.Timestamp(day,tz='UTC')+pd.Timedelta(hours=12);tc=t-pd.Timedelta(hours=2);local=t.tz_convert(tz).normalize()
   d=pv_history(code,t-pd.Timedelta(hours=64),tc);cc=d.capacity_mw.unique();assert len(cc)==1;cap=cc[0]*1000;assert cap>0;capa[code]=cap
   x,f,_=inp(d,np.array([t.value],np.int64),cap);hist=(np.arange(-103,-7)*c1.STEP_NS+t.value); assert hist[0]==(t-pd.Timedelta(minutes=1545)).value and hist[-1]==tc.value
   rec=dict(site=code,date=day,state=state);sel=0;pk=np.nan
   for age in [1,2]:
    start=local-pd.Timedelta(days=age);tday=pd.date_range(start,periods=96,freq='15min').tz_convert('UTC').as_unit('ns').asi8
    needed=tday[cal(tday)[0][:,4]>0];sub=d.reindex(needed);r=sub.p_ac_raw_kw.to_numpy()/cap;v=np.isfinite(r)&(r>=-.01)&(r<=1.05)&(fl.reindex(needed).to_numpy()==0)&(sub.flag_data_gap.to_numpy()==0)
    complete=bool(v.all() and len(needed)>0 and needed.max()+pd.Timedelta(minutes=22.5).value<=tc.value);in_standard=(needed>=hist[0])&(needed<=hist[-1])
    rec.update({f'd{age}_expected':len(needed),f'd{age}_clean':int(v.sum()),f'd{age}_standard96':int(in_standard.sum()),f'd{age}_standard96_clean':int((in_standard&v).sum()),f'd{age}_full_verified':complete,f'd{age}_cutoff_margin_h':(tc.value-needed.max()-pd.Timedelta(minutes=22.5).value)/3.6e12})
    if sel==0 and complete:sel=age;pk=float(np.clip(r,0,1.05).max())
   rec['age']=sel;logs.append(rec)
   v=(x[0],f[0],W[i,:,si,:],code*1000+i,code,state,np.datetime64(t.tz_localize(None),'m'),cap,pk,sel)
   for k,a in zip(out,v):out[k].append(a)
  print('built',code,flush=True)
 for k,a in list(out.items()):out[k]=np.asarray(a)
 assert out['x'].shape[1:]==(96,15) and out['f'].shape[1:]==(96,5) and out['w'].shape[1:]==(24,8)
 for k in ['x','f','w','cap']:assert np.isfinite(out[k]).all()
 nm=O/'interstate_predictors_blind.npz'
 with nm.open('xb') as fi:np.savez_compressed(fi,**out)
 l=pd.DataFrame(logs);l.to_csv(O/'anchor_support.csv',index=False)
 m=dict(no_future_labels_in_packet=True,n=len(l),n_plants=len(capa),n_issues=len(l.date.unique()),rows_sha256=hashlib.sha256(out['rows'].astype('<i8').tobytes()).hexdigest(),packet_hash=H(nm),eval_hash=H(O/'EVAL_LOCK.json'),grid_hash=H(O/'COHORT_GEOMETRY_LOCK.json'),weather_hash=H(O/'weather.npz'),source_builder_hash=H(src),by_age=l.age.value_counts().to_dict(),by_state_age={k:{str(a):int((v.age==a).sum()) for a in [0,1,2]} for k,v in l.groupby('state')},hist_d1_coverage={k:{'geom':float(v.d1_standard96.sum()/v.d1_expected.sum()),'clean':float(v.d1_standard96_clean.sum()/v.d1_expected.sum())} for k,v in l.groupby('state')},min_selected_anchor_vs_history_cutoff_h=float(min(r[f'd{r["age"]}_cutoff_margin_h'] for r in logs if r['age'])))
 (O/'PREDICTORS_AUDIT.json').write_text(json.dumps(m,indent=2),encoding='utf8');print(m)
if __name__=='__main__':build()
