"""Same-session frozen Ridge / PG-8 / GRU timing on all 200 issued Brazilian inputs. No outcomes used."""
from pathlib import Path
import sys,time,datetime,winreg,platform,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
import shared_baselines as L,joblib,sklearn
from threadpoolctl import threadpool_info
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
stamp=lambda:datetime.datetime.now().astimezone().isoformat(timespec='seconds')
pkt=br_inputs();seed=42
names=['PG8','GRU','Ridge'];orders=list(itertools.permutations(names))
rfile=R/'source/frozen/april_ridge.joblib';assert A.sha(rfile)==A.lock['models'][rfile.name]
nets={'PG8':getnet('PG8',seed),'GRU':getnet('GRU',seed),'Ridge':joblib.load(rfile)}
def forward(k,i):
 x,f,w,c=[pkt[a][i:i+1] for a in ['x','f','w','cap']]
 if k=='Ridge':
  xx,_,_=L.build(x,f,w,c);p=nets[k].predict(xx.reshape(-1,xx.shape[-1])).reshape(1,96)
 else:
  args=G.fields(x,f,w,c) if k=='GRU' else field.prep(x,f,w)
  p=nets[k](*args).cpu().numpy()
 return np.where(f[:,:,4]>0,np.clip(p,0,1.05),0)
with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as hw:cpu=winreg.QueryValueEx(hw,'ProcessorNameString')[0]
keys=['equal_PG8_composite_42.pt','equal_GRU_composite_42.pt',rfile.name]
log=dict(names=names,cpu=cpu,start=stamp(),platform=platform.platform(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,orders=orders,inputs=200,passes=6,neural_seed=42,warmup=12,batch=1,models={p:A.lock['models'][p] for p in keys},input_sha256=A.sha(Path(os.environ.get('BR_PACKET','D:/wind3_peak_interstate_data_20261210/interstate_predictors_blind.npz'))),script_sha256=A.sha(__file__),timed='data slice + per-model feature preparation + evaluation on CPU + projection to daylight and valid power range. Loaded estimators only.')
assert log['threads']==log['interop']==1 and len(pkt['x'])==len(set(pkt['rows']))==200
obs=[]
with threadpool_limits(1),torch.inference_mode():
 log['thread_pools']=[(v['internal_api'],v['num_threads']) for v in threadpool_info()]
 assert all(q[1]==1 for q in log['thread_pools'])
 with (H/'logs/cpu_ridge_lock.json').open('x') as f:json.dump(log,f,indent=2)
 for name in names:
  for i in range(12):forward(name,i)
 for run in range(6):
  for i in range(200):
   for j,k in enumerate(orders[(run+i)%6]):
    t=time.perf_counter_ns();p=forward(k,i);elapsed=time.perf_counter_ns()-t
    assert p.shape==(1,96) and np.isfinite(p).all()
    obs.append([run+1,j+1,k,seed if k!='Ridge' else -1,int(pkt['rows'][i]),int(pkt['site'][i]),str(pkt['state'][i]),str(pkt['issue'][i])+'Z',float(pkt['cap'][i]),elapsed,elapsed/1e6,hashlib.sha256(p.astype('<f4').tobytes()).hexdigest()])
print('start',log['start'],'end',stamp(),log['thread_pools'])
m=pd.DataFrame(obs,columns=['run','order','arm','seed','row_id','site','weather_group','issue_utc','capacity_kw','ns','ms','prediction_sha256'])
assert m.groupby(['row_id','arm']).prediction_sha256.nunique().eq(1).all() and m.groupby(['row_id','arm','order']).size().eq(2).all()
m.to_csv(D/'same_session_measurements.csv',index=False)
q=m.groupby('arm').ms.quantile([.05,.5,.95,.99]).unstack();q.columns=['p05_ms','p50_ms','p95_ms','p99_ms'];q['n']=m.groupby('arm').size()
q['ratio_to_PG8']=q.p50_ms/q.loc['PG8','p50_ms']
q.to_csv(D/'same_session_cpu.csv')
v=m.groupby(['run','arm']).ms.median().unstack()
v.to_csv(D/'same_session_pass.csv')
u=m.groupby(['row_id','arm']).ms.median().unstack()
u.to_csv(D/'same_session_input.csv')
print(q.round(7).to_string());print(v.round(6).to_string())
print('PG8 lower input medians vs GRU, Ridge',int((u.PG8<u.GRU).sum()),int((u.PG8<u.Ridge).sum()))

