"""Post-hoc 2x2 source-label decomposition. Only PG8, composite, all five seeds. Never choose a model from these results."""
import sys,cProfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train_pc as T
from data import *
from score import rows,agg
def train(sd):
 z=np.load(V/'train.npz');a=pd.read_csv(O/'source_windows.csv')
 k=a.final&(a.old==0)&(a.quality>0);assert sum(k)==69
 assert np.array_equal(a.row_id,z['ids'])
 q=V/str(sd);q.mkdir(exist_ok=True)
 np.savez(q/'train.npz',ids=z['ids'],old=z['old'],zero69=np.where(k.values[:,None],z['quality'],z['old']),others=np.where(k.values[:,None],z['old'],z['quality']))
 T.V=q
 t=final()
 for v in ['zero69','others']:T.fit(t,sd,'PG8','composite',v)
def check():
 output=[];z=np.load(O/'AU864_predictions.npz');a=pd.DataFrame([A.load(p) for p in L.glob('final_PG8_composite*.json')]);assert len(a)==25 and a.groupby('seed').initial.nunique().eq(1).all() and a.groupby('seed').order.nunique().eq(1).all()
 a.to_csv(O/'mechanism_fits.csv',index=False)
 for tag,raw,ds in [('BR114',br_inputs(),br()),('AU864',au(),au())]:
  args=field.prep(raw['x'],raw['f'],raw['w']);ix=np.isin(raw['rows'],ds['rows'])
  for r in a.itertuples():
   n=field.Net(8);n.load_state_dict(torch.load(M/(r.key+'.pt'),map_location='cpu',weights_only=True));n.eval()
   with torch.inference_mode():p=torch.cat([n(*(v[j:j+96] for v in args)) for j in range(0,len(ix),96)]).numpy()[ix]
   if tag=='AU864' and r.label in ['old','quality']:assert np.array_equal(z[r.key],p)
   output.append(rows(ds,tag,'PG8_'+r.label,r.seed,p.astype(float)))
 t=agg(pd.concat(output,ignore_index=True),'factor')
 print(pd.read_csv(O/'factor_mean.csv')[['fold','arm','nrmse_pct','peak_pct','peak_time_ae_min','miss_count']].round(4).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(1):
  if len(sys.argv)>1:train(int(sys.argv[1]))
  else:check()

