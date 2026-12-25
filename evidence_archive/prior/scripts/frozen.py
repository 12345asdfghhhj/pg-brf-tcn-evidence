from pathlib import Path
import os,sys,hashlib,json
H=Path(__file__).resolve().parents[1];Q=H/'scratch';D=H/'results'
R=Path(os.environ['R']);sys.path.insert(0,str(R/'scripts'))
import audit_au as A
import numpy as np,pandas as pd
base=R/'source/rev5'
A.verify()
sys.path.insert(0,str(R/'source/frozen'))
import torch,field,r2_gru as G
from threadpoolctl import threadpool_limits
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def getnet(arm,seed):
 path=R/'source/frozen'/('april_primary40.pt' if arm=='PG40' else f'equal_{arm}_composite_{seed}.pt')
 ck=torch.load(path,map_location='cpu',weights_only=True)
 n=(G.Net() if arm=='GRU' else field.Net(40 if arm=='PG40' else 8))
 n.load_state_dict(ck['weights'] if 'weights' in ck else ck['state']);return n.eval()
def br_inputs():
 path=Path(os.environ.get('BR_PACKET','D:/wind3_peak_interstate_data_20261210/interstate_predictors_blind.npz'))
 assert A.sha(path)=='91f4904e72d0c53f32b2bbf07cd36492acd8c41a8618f6f48d9ebe73ae91cd1b'
 zz=np.load(path)
 return {k:zz[k].astype('f4') if k in ['x','w','f','cap'] else zz[k] for k in ('x','w','f','cap','rows','issue','site','state')}
def br():
 z=br_inputs();cov=pd.read_csv(base/'checks/02_coverage.csv');zidx=np.flatnonzero(np.isin(z['rows'],cov.row_id[cov.strict]))
 assert len(zidx)==114 and np.array_equal(z['rows'][zidx],cov.row_id[cov.strict])
 kept={k:v[zidx] for k,v in z.items()}
 fc=Path(os.environ.get('BR_PRED','D:/wind3/pg_rev5_validation/review/fits/three_state_predictions.npz'))
 assert A.sha(fc)==A.load(base/'checks/01_pred_commit.json')['sha']
 with np.load(fc) as pp:
  assert np.array_equal(pp['rows'],z['rows'])
  for arm in ('PG8','GRU'):
   for sd in range(42,47):kept[f'{arm}__{sd}']=pp[f'equal_{arm}_composite_{sd}'][zidx]
 # Explicit train filter and only the original 114 windows. No held-out label reads.
 y=np.empty((114,96),dtype='f8');source=Path(os.environ.get('BR_TRAIN','D:/wind3/outputs/stage1/cleaned'))
 for st in np.unique(kept['site']):
  ids=np.flatnonzero(kept['site']==st)
  ds=pd.to_datetime(kept['issue'][ids],utc=True)
  ts=pd.DatetimeIndex(np.concatenate([pd.date_range(t,periods=96,freq='15min').to_numpy() for t in ds]))
  assert ts.is_unique
  df=pd.read_parquet(source/f'PS_{st:03d}.parquet',columns=['datetime_utc','p_ac_raw_kw','flag_data_gap','capacity_mw'],filters=[('split','==','train'),('datetime_utc','in',ts.to_pydatetime().tolist())])
  assert df.datetime_utc.is_unique and len(df)==len(ts) and (df.flag_data_gap==0).all() and df.capacity_mw.eq(2.5).all()
  y[ids]=np.clip(df.set_index('datetime_utc').loc[ts,'p_ac_raw_kw'].to_numpy(float).reshape(len(ids),96)/2500,0,1.05)
 assert np.isfinite(y).all()
 kept['y']=y
 return kept
def au(tag='corrected'):
 z=dict(np.load(Q/(tag+'.npz')));w=A.windows()
 z.update(rows=w.row_id.to_numpy(),site=w.site.to_numpy(),issue=w.issue_utc.to_numpy(),state=w.region.to_numpy())
 return z
def prep(z,arm):
 x,f,w,c=[np.ascontiguousarray(z[k],dtype='f4') for k in ['x','f','w','cap']]
 return G.fields(x,f,w,c) if arm=='GRU' else field.prep(x,f,w)
@torch.inference_mode()
def trace(z,arm,sd,components=False):
 with torch.inference_mode(False):net=getnet(arm,sd);data=prep(z,arm)
 out={};buf={}
 if components:
  assert arm!='GRU'
  def hook(mod,inputs,o):buf['b']=inputs[0][:,:,-3:];buf['v']=o
  net.quarter.register_forward_hook(hook)
 for i in range(0,len(z['x']),96):
  group=tuple(t[i:i+96] for t in data);s=group[-1][:,:,4].clamp(0,1)
  y=net(*group);p=torch.where(s>0,y.clamp(0,1.05),0)
  row={'power':p}
  if components:
   b=buf['b'];v=buf['v'];weights=v[:,:,:3].softmax(2)
   mix=(weights*b).sum(2);res=.65*torch.sqrt(s.clamp_min(1e-6))*torch.tanh(v[:,:,3]);raw=mix+res
   assert torch.equal(p,torch.where(s>0,raw.clamp(0,1.05),0))
   row.update(mix=mix,res=res,raw=raw,irr=b[:,:,0],geo=b[:,:,1],lag=b[:,:,2],wirr=weights[:,:,0],wgeo=weights[:,:,1],wlag=weights[:,:,2],logit=v[:,:,3])
  elif arm=='GRU':row['raw']=y
  for k,t in row.items():out.setdefault(k,[]).append(t.numpy())
 return {k:np.concatenate(v).astype(float) for k,v in out.items()}
if __name__=='__main__':
 z=br();print('Train allowlist',z['y'].shape,z['y'].max())
 for u in (z,au()):
  for a in ('PG8','GRU'):
   rr=trace(u,a,42,a=='PG8');print(a,np.max(abs(rr['power']-u[a+'__42'])))


