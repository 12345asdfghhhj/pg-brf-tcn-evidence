"""Direct replay of UART measurements and model-42 comparison. Output to a new directory."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1];h=root/'hardware';p=root/'results';out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
log=(h/'serial.log').read_bytes().decode('utf-8',errors='replace').splitlines()
def entry(k):
 v=[q for q in log if q.startswith(k+',')];assert len(v)==1
 return v[0].split(',')[1:]
config=entry('CONFIG');assert config[:4]==['9','2','16777216','240'] and config[5:]==['0','6144','8452','19200']
pre=list(map(int,entry('HEAP0')));post=list(map(int,entry('HEAP1')))
assert post[-1]==0 and log.count('DONE')==1 and any('offset 0x200000' in l for l in log)
assert not any('Guru Meditation' in l for l in log)
t=[];power=np.full((200,2,96),np.nan,dtype='f4')
for l in log:
 a=l.split(',')
 if a[0]=='T':t.append(list(map(int,a[1:])))
 if a[0]=='V':
  i,k=map(int,a[1:3]);assert len(a)==4 and len(a[3])==768 and np.isnan(power[i,k]).all()
  power[i,k]=np.frombuffer(bytes.fromhex(a[3]),dtype='>f4')
df=pd.DataFrame(t,columns='run packet model order net_us full_us'.split())
assert len(df)==2400 and ((df.run+df.packet+df.model)%2==df.order).all()
assert ((df.net_us>0)&(df.full_us>=df.net_us)).all() and (df.groupby(['run','model']).packet.nunique()==200).all()
assert np.isfinite(power).all() and power.min()>=0 and power.max()<=1.050001
pd.testing.assert_frame_equal(df,pd.read_csv(h/'measured/device_raw.csv'))
assert np.array_equal(power,np.load(h/'measured/device_power.npz')['outputs'])
pack=pd.read_csv(p/'device_packets.csv');q=np.fromfile(root/'board/main/packets.bin','<f4').reshape(200,-1);assert q.shape==(200,2113)
assert [hashlib.sha256(x.tobytes()).hexdigest() for x in q]==list(pack.packet_sha)
sol=q[:,1440:1920].reshape(200,96,5)[:,:,4];day=sol>.05
step=pd.read_csv(p/'BR114_decoder_steps.csv.gz',usecols=['row_id','seed','slot','measured','solar'])
labels=step[step.seed==42].pivot(index='row_id',columns='slot',values='measured').loc[pack[pack.strict].row_id].to_numpy('f4')
scores=pd.read_csv(h/'measured/device_mean.csv').set_index('arm');err=[];tim=[];s=pack.strict.to_numpy();rows=[]
for k,model in enumerate(['PG8','GRU']):
 v=power[:,k,:];ref=np.fromfile(root/'board'/(model+'.ref'),'<f4').reshape(200,96)
 e=np.abs(v-ref)
 peak=lambda a:np.where(day,a,-np.inf).argmax(1)
 jump=peak(v)-peak(ref)
 err.append([model,e.size,float(e.max()),float(e.mean()),int((jump!=0).sum()),int((jump[s]!=0).sum()),int(((v==0)!=(ref==0)).sum()),100*(v==0).mean(),100*(v[day]==0).mean()])
 for i in range(200):
  for j in range(96):rows.append([model,42,i,pack.row_id.iloc[i],j,day[i,j],float(ref[i,j]),float(v[i,j]),float(e[i,j])])
 for part in list(range(6))+['pooled']:
  a=df[df.model==k]
  if part!='pooled':a=a[a.run==part]
  assert len(a)==(1200 if part=='pooled' else 200)
  for name in ['net_us','full_us']:
   y=a[name].to_numpy()/1000
   tim.append([model,42,part,name,len(y),np.median(y),np.quantile(y,.95),y.max(),0])
 # Re-evaluate primary metrics with independently read labels.
 y=labels.astype(float);v=v[s].astype(float);mask=day[s];idx=pack.loc[s,'site'].to_numpy();c=pack.loc[s,'capacity_kw'].to_numpy()
 a=np.where(mask,y,-np.inf);b=np.where(mask,v,-np.inf)
 pk=abs(a.max(1)-b.max(1));dt=15*abs(a.argmax(1)-b.argmax(1))
 f=pd.DataFrame(dict(site=idx,pk=pk*c,dt=dt,err=((v-y)**2*mask).sum(1),n=mask.sum(1),ramp=np.abs(np.diff(v,axis=1)-np.diff(y,axis=1)).mean(1)*c,joint=100*((a.max(1)>0)&(b.max(1)>0)&(pk<=.1)&(dt<=60))))
 g=f.groupby('site');z=g[['pk','dt','ramp','joint']].mean().mean()
 calc=[100*np.sqrt(g.err.sum()/g.n.sum()).mean(),z.pk,z['dt'],z.ramp,z.joint]
 stored=scores.loc[model+'_device',['nrmse_pct','peak_ae_kw','peak_time_ae_min','ramp_kw','positive_10_60']].to_numpy(float)
 np.testing.assert_allclose(calc,stored,atol=.0002,rtol=0)
x=pd.DataFrame(tim,columns='arch seed pass scope n p50_ms p95_ms max_ms invalid_values'.split())
x.to_csv(out/'latency.csv',index=False);z=x[x['pass']=='pooled'].set_index(['arch','scope']);print(z.to_string())
print('GRU / PG8',z.loc['GRU'].p50_ms/z.loc['PG8'].p50_ms)
e=pd.DataFrame(err,columns='model points max_abs_pu mean_abs_pu time_jumps time_jumps_strict zero_mask_changes zeros_pct daylight_zeros_pct'.split())
print(e.to_string(index=False));e.to_csv(out/'errors.csv',index=False)
pd.DataFrame(rows,columns='arm seed packet row_id slot daylight torch_pu device_pu abs_diff_pu'.split()).to_csv(out/'vectors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(scores[['nrmse_pct','peak_ae_kw','peak_time_ae_min','ramp_kw','positive_10_60']].round(6).to_string())
print('heap free/min before',pre,'after',post[:2],'stack free min',post[2],'invalid scalar count',post[-1])


