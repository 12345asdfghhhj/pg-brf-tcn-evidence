"""Optional, private AEMO replay. No optimizer, fit, test split, weather selection or score-based choices.
Inputs: byte-identical AEMO files from source/rev5/checks/06_source_urls.csv and the frozen models included here.
Use a new output directory. The default run.py requires no raw inputs or PyTorch.
"""
import os,sys,ast,inspect,json,datetime,hashlib,zipfile,argparse
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]; R=root/'source/rev5';C=R/'checks';F=root/'source/frozen'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding='utf8')
lock=load(C/'06_lock.json')['fingerprints']
def verify():
 for k,v in lock['scripts'].items():
  p=R/'scripts'/k if (R/'scripts'/k).is_file() else F/k
  assert p.is_file() and sha(p)==v,k
 for k,v in lock['models'].items():assert sha(F/k)==v,k
 for k,v in lock['windows_weather'].items():assert sha(C/k)==v,k
 assert sha(F/'au_forecasts.npz')==load(C/'06_forecast_commit.json')['pred_sha']
 assert sha(C/'06_before_scoring.zip')==load(C/'06_forecast_commit.json')['freeze']
def take(path,names,env):
 t=ast.parse(path.read_text(encoding='utf-8-sig'))
 parts=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(parts)==len(names)
 exec(compile(ast.Module(body=parts,type_ignores=[]),str(path),'exec'),env)
def prereqs():
 verify()
 sys.path.insert(0,str(F))
 import torch,field,r2_gru as G,shared_baselines as L,joblib,c1_data,score_independent as orig
 from threadpoolctl import threadpool_limits
 from types import SimpleNamespace as ns
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 env=dict(np=np,pd=pd,torch=torch,field=field,G=G,L=L,joblib=joblib,inspect=inspect,threadpool_limits=threadpool_limits,
          J=ns(c1=c1_data),bench=ns(orig=orig),F=F,B=F,FIT=F,C=C,windows=windows)
 take(R/'scripts/evaluate.py',['infer'],env)
 take(R/'scripts/external.py',['models','trees','geo','packet_au','predict'],env)
 take(R/'scripts/base.py',['rows'],env)
 return ns(**env)
def windows():return pd.read_csv(C/'06_windows.csv')
def read_capacity(a,output):
 import openpyxl
 p=a/'nem_gen.xlsx';assert sha(p)==lock['raw'][p.name]
 b=openpyxl.load_workbook(p,read_only=True,data_only=True)
 bg=list(b['Background Information'].values)
 ix,r=next((i,r) for i,r in enumerate(bg,1) if 'Nameplate Capacity' in r)
 statement=next(v for v in r if isinstance(v,str) and 'defined as AC only' in v)
 reg=list(b['ExistingGeneration&NewDevs'].values);assert reg[1][12]=='Nameplate Capacity (MW)'
 z=windows();sites=pd.read_csv(C/'06_sites.csv');lst=[]
 for duid,g in z.groupby('site'):
  matches=[(j,r) for j,r in enumerate(reg,1) if r[6]==duid and r[14]=='In Service' and r[15]=='SS' and r[5]=='Solar - Solar']
  assert len(matches)==1;row,r=matches[0]
  cap=float(r[12]);assert np.allclose(g.capacity_kw,1000*cap,atol=1e-7,rtol=0)
  assert np.allclose(g.capacity_kw.to_numpy('f4'),g.capacity_kw,rtol=1e-7,atol=1e-6)
  site=sites.set_index('duid').loc[duid];assert r[2]==site.site_name and r[0]==site.region
  lst.append(dict(DUID=duid,site=r[2],region=r[0],type=r[4],register_row=row,AC_nameplate_MW=cap,packet_kW=g.capacity_kw.iloc[0],delta_kW=1000*cap-g.capacity_kw.iloc[0],n_issues=len(g),GA_reference_MW_not_used_as_denominator=site.ga_capacity_mw))
 pd.DataFrame(lst).to_csv(output/'capacity.csv',index=False)
 write(output/'capacity_definition.json',dict(workbook=p.name,sha256=sha(p),sheet='Background Information',row=ix,statement_excerpt=statement[statement.index('The name plate capacity'):].split(', but')[0],capacity_column='ExistingGeneration&NewDevs!M',DUID_column='G',units='SCADAVALUE MW / Nameplate Capacity MW = pu. Output discrepancies converted to kW by 1000 * nameplate MW.'))
def read_scada(a,output):
 # NEM settlement timestamps are local fixed UTC+10. Work in market time independently of Rev5's UTC join.
 z=windows();order=z.site.to_numpy()
 market=pd.to_datetime(z.issue_utc,utc=True).dt.tz_convert(datetime.timezone(datetime.timedelta(hours=10))).dt.tz_localize(None)
 assert (market.dt.hour==22).all()
 issue=market.to_numpy('datetime64[s]')
 blocks=[];logs=[]
 for file in ['DISPATCH_UNIT_SCADA_08.zip','DISPATCH_UNIT_SCADA_09.zip','DISPATCH_UNIT_SCADA_10.zip']:
  path=a/file;assert sha(path)==lock['raw'][file]
  with zipfile.ZipFile(path) as h,h.open(h.namelist()[0]) as fp:
   for q in pd.read_csv(fp,skiprows=1,usecols=['DUID','SETTLEMENTDATE','SCADAVALUE','LASTCHANGED'],chunksize=300000,dtype=str):
    q=q.loc[q.DUID.isin(order)].copy()
    if q.empty:continue
    for name in ['SETTLEMENTDATE','LASTCHANGED']:q[name]=pd.to_datetime(q[name],format='%Y/%m/%d %H:%M:%S',errors='coerce')
    blocks.append(q)
  logs.append(dict(file=file,hash=lock['raw'][file]))
 d=pd.concat(blocks).set_index(['DUID','SETTLEMENTDATE']);d=d[~d.index.duplicated(keep=False)]
 v={};counts=[]
 for lag in (0,5):
  for role,idx in [('history',np.arange(-103,-7)),('target',np.arange(96))]:
   grid=issue[:,None]+idx*np.timedelta64(15,'m');label=grid+np.timedelta64(lag,'m')
   ii=pd.MultiIndex.from_arrays([np.repeat(order,96),label.ravel()])
   q=d.reindex(ii)
   mw=pd.to_numeric(q.SCADAVALUE,errors='coerce').to_numpy(float).reshape(len(z),96)
   ti=q.LASTCHANGED.to_numpy('datetime64[s]').reshape(len(z),96)
   sec=(label-ti)/np.timedelta64(1,'s')
   pu=mw/(z.capacity_kw.to_numpy()[:,None]/1000)
   ok=np.isfinite(pu)&(pu>=-.01)&(pu<=1.05)
   if role=='history':ok&=(ti<=issue[:,None])
   counts.append(dict(rule_offset_minutes=lag,role=role,records=pu.size,finite=int(np.isfinite(pu).sum()),valid=int(ok.sum()),label_minus_lastchanged_median_s=float(np.nanmedian(sec)),changed_before_label=int((sec>0).sum()),changed_after_issue=int((ti>issue[:,None]).sum()),first_physical_utc_min_relative=int(idx[0]*15+lag-5),last_physical_utc_min_relative=int(idx[-1]*15+lag-5)))
   v[role+str(lag)]=np.where(ok,pu,np.nan) if role=='history' else pu
 pd.DataFrame(counts).to_csv(output/'clock_checks.csv',index=False)
 write(output/'scada_inputs.json',logs)
 return v
def audit(wx,pkt,preds,tag,dest):
 z=windows();sun=pkt['f'][:,:,4];x=pkt['x'];g=sun>.05;w=pkt['w'];c=pkt['cap']
 raw=np.load(C/'06_weather.npy')
 assert np.count_nonzero(x[:,:,1:5])==0 and np.count_nonzero(x[:,:,6:10])==0
 assert np.isfinite(w).all() and np.array_equal(w,np.maximum(raw,0))
 # Independently reconstruct solar angle from UTC day, coordinates and the locked low-order solar model.
 ti=pd.to_datetime(z.issue_utc,utc=True).dt.tz_localize(None).to_numpy('datetime64[m]')[:,None]+np.arange(96)*np.timedelta64(15,'m')
 doy=(ti.astype('datetime64[D]')-ti.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)
 mins=(ti-ti.astype('datetime64[D]'))/np.timedelta64(1,'m')
 theta=np.pi*2*(doy+(mins-720)/1440)/365.25
 e=229.18*(.000075+.001868*np.cos(theta)-.032077*np.sin(theta)-.014615*np.cos(2*theta)-.040849*np.sin(2*theta))
 dec=.006918-.399912*np.cos(theta)+.070257*np.sin(theta)-.006758*np.cos(2*theta)+.000907*np.sin(2*theta)-.002697*np.cos(3*theta)+.00148*np.sin(3*theta)
 ha=np.radians((mins+e)/4+z.lon.to_numpy()[:,None]-180);la=np.radians(z.lat.to_numpy()[:,None])
 ref=np.maximum(0,np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha))
 assert np.array_equal(g,ref>.05) and np.allclose(ref,sun,atol=5e-8,rtol=0)
 _,reg,lagpack,_=wx.field.prep(x,pkt['f'],w)
 hist=lagpack.numpy()[:,:,0];mv=lagpack.numpy()[:,:,3]>.5
 _,sm,naive=wx.L.build(x,pkt['f'],w,c)
 elig=np.zeros_like(mv);elig[:,:89]=x[:,7:,5]>.5;assert np.array_equal(mv,elig)
 assert np.array_equal(hist[elig],naive[elig])
 proj=lambda v:np.where(sun>0,np.clip(v,0,1.05),0)
 assert np.array_equal(proj(naive),preds['lag24_fallback',-1])
 diff=np.abs(proj(hist)-proj(naive));delta=np.where(g,diff,0)
 aa=pd.DataFrame(dict(row_id=z.row_id,site=z.site,issue_utc=z.issue_utc,weather_finite=np.isfinite(w).sum((1,2)),weather_negative_clipped=(raw<0).sum((1,2)),day_steps=g.sum(1),missing_meter_channels=4,eligible_power=(x[:,:,5]>.5).sum(1),lag_direct=elig.sum(1),lag_fallback=(~elig).sum(1),fallback_day=((~elig)&g).sum(1),projected_max_difference_pu=diff.max(1),daylight_max_difference_pu=delta.max(1),eta=reg.numpy()[:,0]))
 aa.to_csv(dest/f'lag_mask_{tag}.csv',index=False)
 print(tag,'day steps',g.sum(),'fallback in daylight',aa.fallback_day.sum(),'max lag delta',delta.max(),'all',diff.max(),'negative weather',int((raw<0).sum()),'min',raw.min(),'eta',aa.eta.min(),aa.eta.max(),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 a=ap.parse_args();dest=a.output;dest.mkdir(parents=True,exist_ok=False)
 wx=prereqs();read_capacity(a.raw,dest);signals=read_scada(a.raw,dest)
 old=np.load(F/'au_forecasts.npz');z=windows();assert np.array_equal(z.row_id,old['row'])
 fingerprints=[]
 for tag,j in [('original','0'),('corrected','5')]:
  packet=wx.packet_au(signals['history'+j]);assert np.array_equal(packet['f'][:,:,4],old['day'])
  pp=wx.predict(packet,wx.models())
  for (arm,sd),p in pp.items():
   key=arm+'__'+str(sd);mx=abs(p-old[key]).max()
   if tag=='original':assert mx<1e-6,(key,mx)
   fingerprints.append(dict(grid=tag,arm=arm,seed=sd,sha256_float64=hashlib.sha256(p.astype('<f8').tobytes()).hexdigest(),max_diff_to_original=float(mx)))
  print(tag,'arm predictions',len(pp),'max difference from archived prediction',max(q['max_diff_to_original'] for q in fingerprints if q['grid']==tag))
  audit(wx,packet,pp,tag,dest)
  y=signals['target'+j];k=np.isfinite(y).all(1)&(y>=-.01).all(1)&(y<=1.05).all(1)
  print(tag,'eligible targets',k.sum(),'min and max pu',np.nanmin(y),np.nanmax(y))
  f=wx.rows(packet,np.clip(y,0,1.05),k,pp,'AU_strict' if tag=='original' else 'AU_corrected')
  if tag=='original':
   ref=pd.read_csv(R/'csv/06_external.csv');ref=ref[ref.fold=='AU_strict'].reset_index(drop=True)
   pd.testing.assert_frame_equal(f,ref,atol=1e-6,rtol=1e-10,check_dtype=False)
  else:f.to_csv(dest/'06_corrected.csv',index=False)
 pd.DataFrame(fingerprints).to_csv(dest/'model_output_hashes.csv',index=False)
 print('All frozen input identities and original window scores reproduced. No training.')
if __name__=='__main__':main()

