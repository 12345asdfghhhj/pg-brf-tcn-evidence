import sys,cProfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import *
def stage():
 a=[];steps=[];hdr=[]
 for name,ds,z in [('BR114',br_inputs(),br()),('AU864',au(),au())]:
  ix=np.isin(ds['rows'],z['rows']);day=z['f'][:,:,4]>.05
  for sd in range(42,47):
   q={k:v[ix] for k,v in trace(ds,'PG8',sd,True).items()}
   assert np.array_equal(q['power'],z['PG8__'+str(sd)])
   for k in ['mix','power']:a.append(rows(z,name,k,sd,q[k]))
   i,j=np.indices(day.shape);sl=np.s_[:]
   data=dict(row_id=z['rows'][i],seed=np.full(day.shape,sd),slot=j,measured=z['y'],solar=z['f'][:,:,4],day=day,**q)
   t=pd.DataFrame({k:v.ravel() for k,v in data.items()})
   steps.append(t)
  x=pd.concat(steps);steps=[]
  x.to_csv(O/(name+'_decoder_steps.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=3,mtime=0))
  if name=='AU864':
   y=x[x.day];g=y.groupby(['row_id','seed']);d=g[['measured','power']].max()
   bad=d[(d.measured>0)&(d.power==0)]
   b=y.merge(bad.reset_index()[['row_id','seed']],on=['row_id','seed'])
   assert (len(bad),len(b))==(1033,47477) and (b.mix>0).all() and (b.raw<0).all()
   zz=g.agg(min_mix=('mix','min'),raw_max=('raw','max'),n=('slot','size'))
   bad.join(zz).reset_index().merge(A.windows(),on='row_id').to_csv(O/'false_zero_index.csv',index=False)
   print(len(bad),len(b),b.raw.max())
 d=pd.concat(a,ignore_index=True);t=agg(d,'stages')
 print(t[['peak_pct','peak_ae_kw','nrmse_pct','peak_time_ae_min','bias_pct','point_bias_pct']].round(4).to_string())
 print('positive forecasts only',d.query("fold=='AU864' and arm=='power' and peak_positive_both==1").bias_pct.mean())
 # Time-only control recomputed from calendar, with no amplitude or joint event.
 out=[]
 for tag,ds in [('BR114',br()),('AU864',au())]:
  solar=ds['f'][:,:,4];m=solar>.05
  ix=solar.argmax(1);t=np.where(m,ds['y'],-np.inf).argmax(1)
  y=pd.DataFrame(dict(fold=tag,row_id=ds['rows'],site=ds['site'],issue=ds['issue'],first_peak=ix,observed=t,error_min=abs(ix-t)*15))
  out.append(y)
  if tag=='BR114':out.append(y[y.row_id.isin(pd.read_csv(R/'results/common79.csv').row_id)].assign(fold='BR79'))
 d=pd.concat(out,ignore_index=True);d.to_csv(O/'solar_only.csv',index=False);print(d.groupby(['fold','site']).error_min.mean().groupby(level=0).mean())
if __name__=='__main__':stage()

