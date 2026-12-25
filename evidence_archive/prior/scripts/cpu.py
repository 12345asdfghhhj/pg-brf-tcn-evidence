"""Independent timing session on 200 existing inputs. Only ratios within session."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
import time,platform,datetime,itertools,winreg
stamp=lambda:datetime.datetime.now().astimezone().isoformat(timespec='seconds')
z=br_inputs();nets={k:getnet(k,42) for k in ['PG8','GRU','PG40']}
orders=list(itertools.permutations(nets))
assert len(z['x'])==200 and len(orders)==6
def one(a,i):
 x,f,w,c=[z[k][i:i+1] for k in ['x','f','w','cap']]
 inp=G.fields(x,f,w,c) if a=='GRU' else field.prep(x,f,w)
 p=nets[a](*inp).cpu().numpy()
 return np.where(f[:,:,4]>0,np.clip(p,0,1.05),0.)
with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0]
spec=dict(cpu=cpu,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,thread=torch.get_num_threads(),interop=torch.get_num_interop_threads(),seed=42,batch=1,warmups=12,orders=orders,model_hash={k:A.lock['models']['april_primary40.pt' if k=='PG40' else 'equal_'+k+'_composite_42.pt'] for k in nets},utc_offset_start=stamp(),script_sha=A.sha(Path(__file__)),spec_sha=A.sha(H/'diagnostics.txt'))
assert spec['thread']==spec['interop']==1
with (H/'logs/cpu_lock.json').open('x') as fp:json.dump(spec,fp,indent=2)
data=[]
with threadpool_limits(1),torch.inference_mode():
 for a in nets:
  for i in range(12):one(a,i)
 for j in range(6):
  for i in range(200):
   order=orders[(j+i)%6]
   for pos,a in enumerate(order):
    t=time.perf_counter_ns();p=one(a,i);elapsed=time.perf_counter_ns()-t
    assert p.shape==(1,96) and np.isfinite(p).all()
    data.append((j+1,pos+1,a,42,int(z['rows'][i]),int(z['site'][i]),str(z['state'][i]),str(z['issue'][i])+'Z',z['cap'][i],elapsed/1e6,hashlib.sha256(p.astype('<f4').tobytes()).hexdigest()))
m=pd.DataFrame(data,columns=['repeat','order','arm','seed','row_id','site','weather_group','issue_utc','capacity_kw','cpu_ms','sha256_prediction'])
assert m.groupby(['arm','row_id']).sha256_prediction.nunique().eq(1).all()
m.to_csv(D/'cpu_measurements.csv',index=False)
p=m.groupby('arm').cpu_ms.quantile([.5,.95]).unstack();p.columns=['median_ms','p95_ms']
p['n']=m.groupby('arm').size()
p['parameters']=[sum(q.numel() for q in nets[a].parameters()) for a in p.index]
p['fp32_weight_bytes']=p.parameters*4
p['ratio_to_PG8']=p.median_ms/p.loc['PG8','median_ms']
p.to_csv(D/'cpu_session.csv')
m.groupby(['repeat','arm']).cpu_ms.median().unstack().to_csv(D/'cpu_per_pass.csv')
print(spec['utc_offset_start'],stamp());print(p.to_string())

