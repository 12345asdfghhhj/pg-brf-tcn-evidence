from pathlib import Path
import sys,os,ast
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gate import *
def pred_roll(fold,ids,x,f,c,ts):
 f0=base/'scripts/rolling.py'
 assert A.sha(f0)==A.load(base/'checks/04_05_lock.json')['sha']
 env={'PG':field,'torch':torch,'fn':torch.nn.functional}
 tree=ast.parse(f0.read_text(encoding='utf-8-sig'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Decoder')
 exec(compile(ast.Module(body=[cls],type_ignores=[]),str(f0),'exec'),env)
 with np.load(WX,allow_pickle=False) as w:
  use=w['usable'];lut=dict(zip(w['days'][use].astype('datetime64[D]'),np.flatnonzero(use)))
 wi=np.array([lut[d] for d in ts.astype('datetime64[D]')]);weather=ctx['rows_only'](WX,'hourly',wi,np.unique(wi))
 pp=field.prep(x,f,weather);gg=G.fields(x,f,weather,c)
 log=pd.read_csv(base/'checks/04_05_fit_log.csv');q=Path(os.environ.get('ROLLBASE','D:/wind3/pg_sprint_20261218/replay54/cross_loss_r2'))
 hist=Path(os.environ.get('ROLLNEW','D:/wind3/pg_rev5_validation/review/fits'))
 for a in log[log.fold==fold].itertuples():
  k=a.arm;sd=a.seed;isgru=k.startswith('GRU')
  if a.archived:
   path=q/f"{fold}_{sd}_{'gru' if isgru else 'pg'}_{'gru' if k.endswith('_orig') else 'pg'}.pt"
   net=G.Net() if isgru else field.Net(8)
  else:
   path=hist/f'roll_{fold}_{sd}_{k}.pt'
   net=env['Decoder'](k)
  assert A.sha(path)==a.sha256
  net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state']);net.eval()
  args=gg if isgru else pp
  with torch.inference_mode():
   z=torch.cat([net(*(v[j] for v in args)).clamp(0,1.05) for j in np.array_split(np.arange(len(ids)),int(np.ceil(len(ids)/96)))]).numpy()
  h=hashlib.sha256(z.astype('<f4').tobytes()).hexdigest()
  assert h==a.prediction_sha256,(fold,k,sd,h)
  yield k,sd,z,h
def pred_april(ids):
 cfg=A.load(Path(os.environ.get('APRIL_CFG','D:/wind3_astra_r2_data_20261210/APRIL_PREDICTION_COMMITS.json')))
 allow=A.load(R/'source/april/accuracy_replay.json')['pred_array_hashes']
 for p in cfg['sources']:
  fn=Path(p['path']);h=A.sha(fn);assert h==p['sha256'] and h in allow
  with np.load(fn) as store:
   assert np.array_equal(store[p['row_key']],ids)
   for k,j in p['keys'].items():
    if k in ['primary40','secondary8','R1_fixed','R1_refit','CrossUnet','CrossUnet_compES','GRU','Ridge','HGBresid']:yield k,-1,store[j],h
 cfg=A.load(R/'source/april/CNN_PREDICTION_COMMIT.json')
 for model,fn,ref,prefix in [('PG40_matched',os.environ.get('APRIL_PG','D:/wind3_final_r2_fact_20261210/LOCAL_brazil_apr_pred.npz'),'R2_locked_prediction_sha','brazil_w40_learn_tanh_s'),('CNN_matched',os.environ.get('APRIL_CNN','D:/wind3_final_r2_matchedloss_20261210/LOCAL_common_loss_cnn40.npz'),'forecast_sha','cnn40_s')]:
  h=A.sha(Path(fn));assert h==cfg[ref]
  with np.load(fn) as store:
   assert np.array_equal(ids,store['rows'])
   for i in range(42,47):yield model,i,store[prefix+str(i)],h
def scores(fold,ids,site,ts,c,f,y,p,arm,seed,case):
 m=f[:,:,4]>.05;adj=m[:,1:]&m[:,:-1]
 y=y.astype(float);p=p.astype(float);error=p-y;step=abs(np.diff(error,axis=1))
 mx=lambda t:np.where(m,t,-np.inf).max(1)
 def im(t):
  if arm.endswith('_matched'):
   ties=m&(t==mx(t)[:,None]);return (ties*np.arange(96)).sum(1)/ties.sum(1)
  return np.where(m,t,-np.inf).argmax(1)
 both=(mx(y)>0)&(mx(p)>0);time=15*abs(im(p)-im(y))
 return pd.DataFrame(dict(case=case,fold=fold,row_id=ids,issue_utc=ts,site=site,capacity_kw=c,arm=arm,seed=seed,day_steps=m.sum(1),sse_pu=((error**2)*m).sum(1),sse_kw=((error**2)*m).sum(1)*c**2,peak_kw=abs(mx(y)-mx(p))*c,peak_time_min=time,positive=both,hit60_pct=100*(both&(time<=60)),ramp_kw=c*step.mean(1),day_steps_ramp=adj.sum(1),day_r_sum=(step*adj).sum(1)))
def main():
 arr=np.load(Q/'gate.npz');tables=[];hashes=[]
 for fold,ids in allowed().items():
  if fold=='fit':continue
  x,f,y,c,ts,site,names=take(ids)
  new=arr['y'][np.searchsorted(arr['ids'],ids)]
  assert np.isin(ids,arr['ids']).all()
  it=pred_april(ids) if fold=='april' else pred_roll(fold,ids,x,f,c,ts)
  for arm,sd,p,sha in it:
   hashes.append((fold,arm,sd,sha))
   for tag,yy in [('archived',y),('daylight_sensitivity',new)]:
    tables.append(scores(fold,ids,site,ts,c,f,yy,p,arm,sd,tag))
  print(fold,'hash checks',len(hashes),flush=True)
 z=pd.concat(tables)
 z.to_csv(D/'gate_sensitivity_windows.csv',index=False)
 pd.DataFrame(hashes,columns=['fold','arm','seed','prediction_array_or_archive_sha256']).to_csv(D/'gate_prediction_checks.csv',index=False)
 t=z.groupby(['case','fold','arm','seed','site'])
 b=t[['peak_time_min','peak_kw','ramp_kw','hit60_pct']].mean();b['nrmse_pct']=100*np.sqrt(t.sse_pu.sum()/t.day_steps.sum());b['rmse_kw']=np.sqrt(t.sse_kw.sum()/t.day_steps.sum());b['day_nramp_pct']=100*t.day_r_sum.sum()/t.day_steps_ramp.sum()
 h=b.groupby(level=[0,1,2,3]).mean();h.to_csv(D/'gate_sensitivity_seed.csv')
 l=h[h.index.get_level_values('fold')!='april'];r=l.groupby(level=[0,2]).mean()
 r.to_csv(D/'gate_sensitivity_rolling.csv')
 q=l.peak_time_min.unstack('arm');q['PG8_minus_GRU']=q.PG8-q.GRU;q.to_csv(D/'gate_timing_9.csv')
 v=r.loc['archived'];old=pd.read_csv(R/'results/Table7.csv',index_col='arm')
 keys=['peak_time_min','peak_kw','nrmse_pct','ramp_kw','day_nramp_pct']
 np.testing.assert_allclose(v[keys],old.loc[v.index,keys],atol=1e-7)
 a=h.xs('april',level=1).groupby(level=[0,1]).mean();a.to_csv(D/'gate_sensitivity_april.csv')
 old=pd.read_csv(R/'results/Table2.csv',index_col='model').rename(columns=dict(peak_mae_kw='peak_kw',peak_time_mae_min='peak_time_min',ramp_mae_kw='ramp_kw'))
 np.testing.assert_allclose(a.loc['archived'].loc[old.index,keys[:4]],old[keys[:4]],atol=1e-6)
 for tag,col in [('PG40_matched','PG40'),('CNN_matched','CNN')]:
  april=pd.read_csv(R/'results/April51_blocks.csv',index_col='metric')
  for key,k in [('peak_time_min','peak_timing_min'),('peak_kw','peak_mae_kw')]:
   assert abs(a.loc[('archived',tag),key]-april.loc[k,col])<1e-7
 print('Matches Rev7 on original labels')
 print(r[['peak_time_min','peak_kw','nrmse_pct','hit60_pct']].round(3).to_string())
 print(a.loc[(slice(None),['PG40_matched','CNN_matched','primary40','GRU']),['peak_time_min','peak_kw']].round(3).to_string())
 print(q.PG8_minus_GRU.groupby('case').agg(['min','max','mean']).round(3))
if __name__=='__main__':
 with threadpool_limits(1):main()
