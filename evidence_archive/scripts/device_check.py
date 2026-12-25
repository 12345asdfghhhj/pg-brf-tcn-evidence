from pathlib import Path
import sys,cProfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import *
def compare(p,tag,out):
 assert p.shape==(200,2,96) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1.050001
 z=br_inputs();d=br();strict=np.isin(z['rows'],d['rows'])
 assert sha(np.column_stack([z[k].reshape(200,-1) for k in ['x','f','w','cap']]).astype('<f4'))==A.sha(P/'board/main/packets.bin')
 metrics=[];windows=[];errors=[]
 for k,name in enumerate(['PG8','GRU']):
  ref=np.fromfile(P/'board'/(name+'.ref'),'<f4').reshape(200,96)
  assert np.array_equal(ref[strict],d[name+'__42'])
  day=z['f'][:,:,4]>.05;idx=lambda v:np.where(day,v,-np.inf).argmax(1)
  q=p[:,k];e=np.abs(q-ref)
  assert not q[z['f'][:,:,4]<=0].any()
  for src,v in [('torch',ref),(tag,q)]:
   r=rows(d,'BR114',name+'_'+src,42,v[strict].astype(float));windows.append(r)
  jump=idx(q)-idx(ref)
  errors.append(pd.DataFrame(dict(arm=name,row_id=z['rows'],site=z['site'],strict=strict,max_error=e.max(1),mean_error=e.mean(1),jump_slots=jump,zero_steps=(q==0).sum(1),ref_zeros=(ref==0).sum(1),mask_changes=((q==0)!=(ref==0)).sum(1))))
  metrics.append([name,42,tag,e.size,e.max(),e.mean(),(jump!=0).sum(),(jump[strict]!=0).sum(),(q==0).mean()*100,(ref==0).mean()*100,(q[day]==0).mean()*100,((q==0)!=(ref==0)).sum()])
 a=pd.DataFrame(metrics,columns=['arch','seed','backend','points','max_abs_pu','mean_abs_pu','time_jump_all','time_jump_strict','zeros_pct','torch_zeros_pct','day_zeros_pct','zero_mask_changes'])
 print(a.to_string(index=False))
 a.to_csv(out/(tag+'_parity.csv'),index=False);pd.concat(errors).to_csv(out/(tag+'_errors.csv'),index=False)
 np.savez_compressed(out/(tag+'_power.npz'),outputs=p,PG8=np.fromfile(P/'board/PG8.ref','<f4').reshape(200,96),GRU=np.fromfile(P/'board/GRU.ref','<f4').reshape(200,96),rows=z['rows'])
 import score
 score.O=out
 t=agg(pd.concat(windows),tag);print(t[['nrmse_pct','peak_ae_kw','peak_time_ae_min','ramp_kw','positive_10_60']].round(7))
def parse(path,out):
 log=Path(path).read_text(encoding='utf8',errors='replace').splitlines()
 out.mkdir(exist_ok=False);y=np.full((200,2,96),np.nan,dtype='f4');ts=[]
 assert 'DONE' in log and sum(s.startswith('CONFIG,') for s in log)==1
 for s in log:
  a=s.split(',')
  if a[0]=='V':
   i,k=map(int,a[1:3]);assert np.isnan(y[i,k]).all() and len(a[3])==768
   y[i,k]=np.frombuffer(bytes.fromhex(a[3]),dtype='>f4')
  if a[0]=='T':ts.append(list(map(int,a[1:])))
  if a[0]=='HEAP1':assert int(a[-1])==0
 df=pd.DataFrame(ts,columns=['run','packet','model','order','net_us','full_us'])
 df.to_csv(out/'device_raw.csv',index=False)
 assert len(df)==2400 and df.groupby(['packet','model','order']).size().eq(3).all() and not df.duplicated(['run','packet','model']).any()
 assert ((df.full_us>=df.net_us)&(df.net_us>0)).all()
 for key in [['model'],['model','run']]:
  df.groupby(key)[['net_us','full_us']].quantile([.5,.95,1.0]).to_csv(out/('device_'+'_'.join(key)+'.csv'))
 compare(y,'device',out)
if __name__=='__main__':
 if len(sys.argv)==1:compare(np.fromfile(P/'board/host.bin','<f4').reshape(200,2,96),'host',O)
 else:parse(sys.argv[1],Path(sys.argv[2]))

