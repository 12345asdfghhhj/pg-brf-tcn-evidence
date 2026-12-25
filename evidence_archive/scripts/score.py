from pathlib import Path
import sys,cProfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
from frozen import prep
import score_independent as orig
from types import SimpleNamespace
env=dict(bench=SimpleNamespace(orig=orig),np=np,pd=pd)
A.take(base/'scripts/base.py',['rows'],env)
def rows(z,cohort,arm,sd,p):
 y=z['y'];day=z['f'][:,:,4]>.05
 z=dict(z);z['issue']=pd.to_datetime(z['issue'],utc=True).tz_localize(None).to_numpy('datetime64[s]')
 a=env['rows'](z,y,np.ones(len(y),bool),{(arm,sd):p},cohort,cohort.startswith('20'))
 mx=lambda v:np.where(day,v,-np.inf).max(1)
 a['obs']=mx(y);a['pred']=mx(p);a['bias_pct']=100*(a.pred-a.obs);a['bias_kw']=(a.pred-a.obs)*a.capacity_kw
 a['miss']=(a.pred==0)&(a.obs>0);a['zero']=a.pred==0;a['point_bias_sum']=((p-y)*day).sum(1)
 a['hit60_pct']=100*((a.peak_positive_both>0)&(a.peak_time_ae_min<=60))
 return a
def agg(a,tag):
 k=['fold','arm','seed','site'];g=a.groupby(k);s=g.sum(numeric_only=True)
 t=g[['capacity_kw','peak_ae_kw','peak_time_ae_min','tail_mae_kw','longest_high_ae_min','max_ramp_amp_ae_kw','max_ramp_time_ae_min','bias_pct','bias_kw','hit60_pct','peak_positive_both']].mean()
 t['nrmse_pct']=100*np.sqrt(s.day_sse_pu2/s.day_steps);t['peak_pct']=100*s.peak_ae_pu/g.size();t['point_bias_pct']=100*s.point_bias_sum/s.day_steps
 t['rmse_kw']=np.sqrt(s.day_sse_kw2/s.day_steps);t['ramp_kw']=s.ramp_ae_sum_kw/s.ramp_steps;t['day_ramp_pct']=100*s.daylight_ramp_ae_sum_pu/s.daylight_ramp_steps
 t['day_ramp_kw']=s.daylight_ramp_ae_sum_kw/s.daylight_ramp_steps
 for e in [5,10,15]:
  for j in [30,60,120]:
   ok=(100*a.peak_ae_pu<=e)&(a.peak_time_ae_min<=j)
   for rule,valid in [('raw',ok),('positive',ok&(a.peak_positive_both==1))]:t[f'{rule}_{e}_{j}']=100*valid.groupby([a[x] for x in k]).mean()
 for name,lev in [('site_seed',[0,1,2,3]),('seed',[0,1,2]),('site',[0,1,3]),('mean',[0,1])]:
  q=t.groupby(level=lev).mean()
  b=a.groupby([k[i] for i in lev]);q['n_origins']=b.row_id.nunique();q['miss_count']=b.miss.sum();q['observed_positive_count']=b.obs.agg(lambda x:sum(x>0))
  q.to_csv(O/f'{tag}_{name}.csv')
  diff=[]
  for arm in q.index.get_level_values('arm').unique():
   if arm.endswith(('_quality','_broad')):
    ref=arm.rsplit('_',1)[0]+'_old';u=q.xs(arm,level='arm')-q.xs(ref,level='arm');u['arm']=arm;u['reference']=ref;diff.append(u)
  if diff:pd.concat(diff).to_csv(O/f'{tag}_changes_{name}.csv')
 a.to_csv(O/f'{tag}_windows.csv.gz',index=False,compression='gzip')
 return t.groupby(level=[0,1]).mean()
def logs(tag):
 a=pd.DataFrame([A.load(p) for p in L.glob(tag+'*.json')]);assert a.match.dropna().all()
 assert a.groupby(['fold','arch','seed']).initial.nunique().eq(1).all() and a.groupby(['fold','seed']).order.nunique().eq(1).all()
 return a
def dev():
 z=logs('202');assert len(z)==63 and z.match.count()==18
 a=[]
 for fold,n,i,x,f,y,c,s,w in X.split():
  u=dict(rows=i[n:],x=x[n:],f=f[n:],y=y[n:],cap=c[n:],site=s[n:],issue=take(i[n:])[4],state=np.repeat('SP',len(y)-n))
  for r in z[z.fold==fold].itertuples():
   a.append(rows(u,fold,r.arch+'_'+r.obj+'_'+r.label,r.seed,np.load(V/(r.key+'.npy')).astype(float)))
 t=agg(pd.concat(a,ignore_index=True),'dev').groupby(level=1).mean();t.to_csv(O/'development.csv')
 print(t[['nrmse_pct','peak_ae_kw','peak_time_ae_min','day_ramp_pct']].round(4).to_string())
 print('verified 18 archived predictions',stamp())
def extra():
 z=logs('final_');assert len(z)==50 and z.match.count()==20
 z.to_csv(O/'final_fits.csv',index=False);logs('202').to_csv(O/'dev_fits.csv',index=False)
 for k in z.itertuples():assert (M/(k.key+'.pt')).exists()
 (L/'model_commit.json').write_text(json.dumps(dict(at=stamp(),hashes={p.name:A.sha(p) for p in M.glob('*.pt')}),indent=2))
 a=[];br0=br();allbr=br_inputs();xy=au();bs=np.isin(allbr['rows'],br0['rows']);keep=pd.read_csv(R/'results/common79.csv').row_id.unique()
 def predict(ds):
  out={}
  for model in ['PG8','GRU']:
   args=prep(ds,model)
   for r in z[z.arch==model].itertuples():
    net=field.Net(8) if model=='PG8' else G.Net();net.load_state_dict(torch.load(M/(r.key+'.pt'),map_location='cpu',weights_only=True));net.eval()
    assert fingerprint(net)==r.trained
    with torch.inference_mode():p=torch.cat([net(*(v[j:j+96] for v in args)).clamp(0,1.05) for j in range(0,len(ds['x']),96)]).numpy()
    p=np.where(ds['f'][:,:,4]>0,p,0)
    out[r.key]=p
  return out
 for tag,inp,target,ix in [('BR114',allbr,br0,bs),('AU864',xy,xy,slice(None))]:
  print(tag,stamp(),flush=True);pred=predict(inp);np.savez_compressed(O/(tag+'_predictions.npz'),rows=target['rows'],**{k:v[ix] for k,v in pred.items()})
  for r in z.itertuples():
   p=pred[r.key][ix].astype(float)
   if r.label=='old' and r.obj=='composite':assert np.array_equal(p,target[r.arch+'__'+str(r.seed)])
   d=rows(target,tag,r.arch+'_'+r.obj+'_'+r.label,r.seed,p);a.append(d)
   if tag=='BR114':a.append(d[d.row_id.isin(keep)].assign(fold='BR79'))
 df=pd.concat(a,ignore_index=True)
 # retain original deterministic and historical controls on their original support
 for tag,path in [('BR79',R/'results/common79.csv'),('AU864',R/'source/clock/06_corrected.csv'),('BR114',base/'csv/01_loss.csv')]:
  g=pd.read_csv(path);g=g[g.arm.isin(['lag24_fallback','Ridge','PG40','GRU_archive','HistGB','CrossUnet','GRU'])]
  if tag=='AU864':g=g[g.arm!='GRU']
  g=g.copy();g['fold']=tag;g['hit60_pct']=100*((g.peak_positive_both==1)&(g.peak_time_ae_min<=60))
  g.to_csv(O/(tag+'_controls.csv'),index=False)
 res=agg(df,'external')
 old=pd.read_csv(R/'results/Table5_mean.csv').set_index('arm')
 for name in ['PG8','GRU']:
  for obj in ['composite','original']:
   k=name+'_'+obj
   np.testing.assert_allclose(res.loc[('BR114',k+'_old'),['nrmse_pct','peak_ae_kw','peak_time_ae_min','ramp_kw']],old.loc['equal_'+k,['nrmse_pct','peak_kw','peak_time_min','ramp_kw']].astype(float),atol=1e-6)
 print(res[['nrmse_pct','peak_pct','peak_ae_kw','peak_time_ae_min','bias_pct','positive_10_60']].round(3).to_string())
 print(stamp())
if __name__=='__main__':
 with threadpool_limits(1):
  if sys.argv[1]=='dev':dev()
  else:extra()


