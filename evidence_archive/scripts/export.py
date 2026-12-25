import sys,cProfile,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
d=P/'board/main';d.mkdir(exist_ok=True)
z=br_inputs();r=br()
x=np.column_stack([z[k].reshape(200,-1) for k in ['x','f','w','cap']]).astype('<f4')
assert x.shape==(200,2113) and np.isfinite(x).all()
x.tofile(d/'packets.bin')
pd.DataFrame(dict(index=range(200),row_id=z['rows'],issue=z['issue'],site=z['site'],region=z['state'],capacity_kw=z['cap'],strict=np.isin(z['rows'],r['rows']),common=np.isin(z['rows'],pd.read_csv(R/'results/common79.csv').row_id),packet_sha=[sha(v) for v in x])).to_csv(O/'device_packets.csv',index=False)
fields=[];meta=[]
for model in ['PG8','GRU']:
 n=getnet(model,42);t=trace(z,model,42)['power'];t.astype('<f4').tofile(d.parent/(model+'.ref'))
 assert np.array_equal(t[np.isin(z['rows'],r['rows'])],r[model+'__42'])
 for k,v in n.state_dict().items():
  key=re.sub(r'[^a-zA-Z0-9_]','_',k);w=v.numpy().astype('<f4');fields.append('static const float '+key+'[]={'+','.join(float(j).hex()+'f' for j in w.ravel())+'};')
  meta.append([model,42,k,key,str(w.shape),w.size,w.nbytes,sha(w),fingerprint(n),A.sha(R/'source/frozen'/f'equal_{model}_composite_42.pt')])
pd.DataFrame(meta,columns=['arch','seed','name','symbol','shape','scalars','bytes','tensor_sha','state_sha','checkpoint_sha']).to_csv(O/'device_weights.csv',index=False)
(d/'weights.h').write_text('\n'.join(fields)+'\n')
print([t.split('[]')[0].split()[-1] for t in fields]);print('source',sha(x))

