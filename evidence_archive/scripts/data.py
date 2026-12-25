import sys,os,datetime,time,platform,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1];O=P/'results';L=P/'logs';M=P/'models';V=P/'private'
B=Path(os.environ['B']);sys.path.insert(0,str(B/'scripts'))
from gate import *
import cross_loss_v2 as X
assert X.B is field and X.G is G
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fingerprint(net):
 return hashlib.sha256(b''.join(k.encode()+v.detach().numpy().tobytes() for k,v in net.state_dict().items())).hexdigest()
def final():
 i=allowed()['fit'];x,f,y,c,ts,s,_=take(i)
 with np.load(WX,allow_pickle=False) as w:
  lut=dict(zip(w['days'][w['usable']].astype('datetime64[D]'),np.flatnonzero(w['usable'])))
 wi=np.array([lut[d] for d in ts.astype('datetime64[D]')])
 return 'final',len(i),i,x,f,y,c,s,X.rows_only(WX,'hourly',wi,np.unique(wi))
def prep():
 folds=list(X.split())+[final()];ids=np.unique(np.concatenate([t[2][:t[1]] for t in folds]))
 x,f,y,c,ts,site,names=take(ids);m=f[:,:,4]>.05;dates=ts[:,None]+np.arange(96)*np.timedelta64(15,'m')
 miss=~(x[:,:,6:10]>.5).any((1,2));fr=[];rev=y.copy();broad=y.copy();files=[]
 assert (ts==ts.astype('datetime64[D]')+np.timedelta64(12,'h')).all()
 for k in sorted(set(site)):
  name=names[k];ix=np.flatnonzero(site==k);want=dates[ix].ravel()
  p=Path(os.environ.get('BR_UPSTREAM','D:/wind3/data/cleaned1/data/clean/br_pvgen_clean'))/(name+'_clean.csv')
  tt=pd.read_csv(p,usecols=['datetime_utc','split']);ok=pd.to_datetime(tt.datetime_utc,utc=True).dt.tz_localize(None).isin(want)
  rows=set(tt.index[ok&tt.split.eq('train')]+1);assert len(rows)==len(want)
  z=pd.read_csv(p,skiprows=lambda j:j>0 and j not in rows,usecols=['datetime_utc','datetime_local','p_ac_kw','p_dc_kw','ps_id','is_day','interp_ac','split','capacity_mw'])
  assert z.split.eq('train').all() and z.ps_id.eq(name).all()
  dt=pd.to_datetime(z.datetime_utc,utc=True)
  assert (dt.dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)==pd.to_datetime(z.datetime_local)).all()
  z.index=dt.dt.tz_localize(None);z=z.loc[want]
  clean=Path(os.environ.get('BR_TRAIN','D:/wind3/outputs/stage1/cleaned'))/(name+'.parquet')
  a=pd.read_parquet(clean,columns=['datetime_utc','flag_data_gap','flag_night_gen','p_ac_raw_kw'],filters=[('split','==','train'),('datetime_utc','in',pd.to_datetime(want,utc=True).to_pydatetime().tolist())])
  a.index=a.datetime_utc.dt.tz_localize(None);a=a.loc[want]
  files.append([name,A.sha(p),A.sha(clean)])
  ac=z.p_ac_kw.to_numpy(float);dc=z.p_dc_kw.to_numpy(float);cap=z.capacity_mw.to_numpy(float)*1000
  np.testing.assert_allclose(a.p_ac_raw_kw,ac,rtol=1e-6,atol=1e-5);assert np.array_equal(cap,np.repeat(c[ix],96))
  gated=(z.is_day.fillna(0).values==0)&(ac>.01*cap)
  assert np.array_equal(gated,a.flag_night_gen.values==1)
  np.testing.assert_allclose(np.where(gated,0,np.clip(ac/cap,0,1.05)),y[ix].ravel(),atol=1.5e-7,rtol=0)
  exposed=gated&m[ix].ravel()
  good=exposed&(z.is_day.values==0)&(z.interp_ac.values==0)&(a.flag_data_gap.values==0)&np.isfinite(dc)&(dc>0)&np.isfinite(ac)&(ac<=1.05*cap)
  for values,sel in [(rev,good),(broad,exposed)]:values[ix]=np.where(sel,np.clip(ac/cap,0,1.05),y[ix].ravel()).reshape(-1,96)
  fr.append(pd.DataFrame(dict(row_id=np.repeat(ids[ix],96),site=name,utc=z.datetime_utc.values,local=z.datetime_local.values,slot=np.tile(np.arange(96),len(ix)),cap_kw=cap,dayflag=z.is_day.values,solar=f[ix,:,4].ravel(),interp=z.interp_ac.values,gap=a.flag_data_gap.values,ac_kw=ac,dc_kw=dc,missing4=np.repeat(miss[ix],96),old=y[ix].ravel(),quality=rev[ix].ravel(),broad=broad[ix].ravel(),restored=good))[exposed])
 u=pd.concat(fr,ignore_index=True);u['final_fit']=u.row_id.isin(folds[-1][2]);u.to_csv(O/'point_audit.csv',index=False)
 pd.DataFrame(files,columns=['site','csv_sha','clean_sha']).to_csv(O/'source_hash.csv',index=False)
 peak=lambda v:np.where(m,v,-np.inf).max(1)
 win=pd.DataFrame(dict(row_id=ids,site=names[site],issue_utc=ts,missing4=miss,old=peak(y),quality=peak(rev),broad=peak(broad),quality_steps=(rev!=y).sum(1),all_steps=(broad!=y).sum(1)))
 hashes=[];roles=[]
 for tag,n,i,xx,ff,yy,cc,ss,w in folds:
  loc=np.searchsorted(ids,i[:n]);assert np.array_equal(yy[:n],y[loc]);win[tag]=np.isin(ids,i[:n])
  roles.extend([[tag,'fit' if j<n else 'development',k,int(ss[j])] for j,k in enumerate(i)])
  for label,z in dict(indices=i,history=xx,future=ff,weather=w,labels=yy,capacity=cc,quality=rev[loc],broad=broad[loc]).items():hashes.append([tag,label,str(z.shape),str(z.dtype),sha(z)])
 np.savez(V/'train.npz',ids=ids,old=y,quality=rev,broad=broad)
 win.to_csv(O/'source_windows.csv',index=False);pd.DataFrame(roles,columns=['fold','role','row_id','site']).to_csv(O/'roles.csv',index=False)
 pd.DataFrame(hashes,columns=['fold','element','shape','dtype','sha256']).to_csv(O/'training_hashes.csv',index=False)
 z=win[win.final];a=z[(z.old==0)&(z.broad>0)]
 assert len(a)==69 and a.missing4.sum()==61 and len(z)==2016
 print('flagged / recovered / other missing / remaining',u.final_fit.sum(),u.loc[u.final_fit,'restored'].sum(),z.missing4.sum()-61,len(z)-69)
 print(z.groupby('missing4')[['quality_steps','all_steps']].sum(),(a.quality>0).sum())
 lock=dict(time=stamp(),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,hashes={p.name:A.sha(p) for p in [P/'policy.txt',O/'source_windows.csv',O/'point_audit.csv',O/'training_hashes.csv',V/'train.npz',Path(__file__),Path(X.__file__),Path(field.__file__),Path(G.__file__)]})
 (L/'label_lock.json').write_text(json.dumps(lock,indent=2))
if __name__=='__main__':prep()

