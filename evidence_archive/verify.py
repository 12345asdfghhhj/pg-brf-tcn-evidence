"""Offline check from extracted data. Python 3.11, numpy and pandas. No access to training workspace."""
from pathlib import Path
import hashlib,os,sys,ast,itertools,json
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError('Please run without -O')
p=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f,**kw):return pd.read_csv(p/f,low_memory=False,**kw)
def csv(name,**kw):return read('results/'+name+'.csv',**kw)
def close(a,b,t=1e-7):np.testing.assert_allclose(a,b,rtol=1e-8,atol=t)
files=(p/'SHA256SUMS.txt').read_text().splitlines()
for line in files:
 h,k=line.split('  ',1)
 assert sha(p/k)==h,k
print('SHA256',len(files),'files OK')
s=csv('source_windows');s=s[s.final];z=s.old.eq(0)&s.quality.gt(0)
assert [len(s),sum(z),s[z].missing4.sum(),s[~z].missing4.sum()]==[2016,69,61,117]
a=csv('point_audit');a=a[a.final_fit]
assert len(a)==8039 and a.restored.sum()==7953 and not a.duplicated(['row_id','slot']).any()
rule=(a.dayflag==0)&(a.interp==0)&(a.gap==0)&(a.solar>.05)&(a.dc_kw>0)&(a.ac_kw>a.cap_kw*.01)&(a.ac_kw<=1.05*a.cap_kw)
assert (a.restored==rule).all()
close(a.quality,np.where(rule,a.ac_kw/a.cap_kw,0),2e-7)
fits=pd.DataFrame([json.loads(f.read_text()) for f in (p/'logs').glob('*.json') if f.name.startswith(('20','final_'))])
f=fits[fits.fold=='final'];d=fits[fits.fold!='final']
assert len(f)==60 and len(d)==63 and (f.n==2016).all() and (f.steps==800).all()
assert fits.groupby(['fold','arch','seed']).initial.nunique().eq(1).all() and fits.groupby(['fold','seed']).order.nunique().eq(1).all()
assert f.match.count()==20 and d.match.count()==18 and fits.match.dropna().all()
for name,h in json.loads((p/'logs/model_commit.json').read_text())['hashes'].items():assert sha(p/'models'/name)==h
print('train 2016, whole-window 69, trusted points 7953/8039, fits 63+60, archived match records 18+20 OK')
for tag in ['external','factor','dev','stages','host']:
 w=read('results/'+tag+'_windows.csv.gz');keys=['fold','arm','seed','site']
 assert not w.duplicated(keys+['row_id']).any()
 g=w.groupby(keys);a=g[['peak_ae_kw','peak_time_ae_min','peak_ae_pu','bias_pct']].mean()
 a['nrmse_pct']=100*np.sqrt(g.day_sse_pu2.sum()/g.day_steps.sum())
 a['ramp_kw']=g.ramp_ae_sum_kw.sum()/g.ramp_steps.sum()
 a['peak_pct']=a.pop('peak_ae_pu')*100
 for e in [5,10,15]:
  for m in [30,60,120]:
   b=(w.peak_ae_pu*100<=e)&(w.peak_time_ae_min<=m)
   for rule,v in [('raw',b),('positive',b&w.peak_positive_both.eq(1))]:
    a[f'{rule}_{e}_{m}']=v.groupby([w[k] for k in keys]).mean()*100
 a=a.groupby(level=[0,1]).mean()
 a['miss_count']=w.assign(bad=(w.obs>0)&(w.pred==0)).groupby(keys[:2]).bad.sum()
 ref=csv(tag+'_mean').set_index(keys[:2]).sort_index()
 assert a.index.equals(ref.index)
 close(a.values,ref[a.columns].values)
 print(tag,len(w),'rows,',len(a),'arm-cohort means, including full joint grid OK')
 if tag=='external':ext=w;em=ref
 if tag=='factor':assert list(a.loc['AU864'].loc[['PG8_old','PG8_others','PG8_zero69','PG8_quality'],'miss_count'])==[1033,181,0,0]
t=read('rev7/Table5_mean.csv').set_index('arm')
for arch in ['PG8','GRU']:
 for obj in ['original','composite']:
  k=arch+'_'+obj
  close(em.loc[('BR114',k+'_old'),['nrmse_pct','peak_ae_kw','peak_time_ae_min','ramp_kw']].to_numpy(float),t.loc['equal_'+k,['nrmse_pct','peak_kw','peak_time_min','ramp_kw']].to_numpy(float),1e-6)
s=csv('solar_only')
for tag,n in [('AU864',864),('BR114',114)]:
 step=read('results/'+tag+'_decoder_steps.csv.gz')
 assert len(step)==n*96*5 and not step.duplicated(['row_id','slot','seed']).any()
 assert (step.day==(step.solar>.05)).all()
 obs=step[step.seed==42].sort_values(['row_id','slot'])
 sol=obs.solar.to_numpy('f4').reshape(n,96);y=obs.measured.to_numpy('f4').reshape(n,96)
 idx=np.unique(obs.row_id);u=s[s.fold==tag].set_index('row_id').loc[idx]
 assert (u.first_peak==sol.argmax(1)).all() and (u.observed==np.where(sol>.05,y,-np.inf).argmax(1)).all()
 data=np.load(p/'results'/(tag+'_predictions.npz'));order=np.argsort(data['rows']);assert np.array_equal(data['rows'][order],idx)
 for row in csv('final_fits').itertuples():
  pred=data[row.key][order].astype(float)
  valid=sol>.05;observed=np.where(valid,y,-np.inf);forecast=np.where(valid,pred,-np.inf)
  r=ext[(ext.fold==tag)&(ext.arm==row.arch+'_'+row.obj+'_'+row.label)&(ext.seed==row.seed)].set_index('row_id').loc[idx]
  close(r.peak_time_ae_min,15*abs(forecast.argmax(1)-observed.argmax(1)))
  close(r.peak_ae_pu,abs(forecast.max(1)-observed.max(1)),2e-7)
  close(r.day_sse_pu2,(((pred-y)**2)*valid).sum(1),2e-5)
 if tag=='AU864':
  day=step[step.day];g=day.groupby(['row_id','seed'])
  zz=g.measured.transform('max').gt(0)&g.power.transform('max').eq(0)
  bad=day[zz];assert len(bad)==47477 and (bad.mix>0).all() and (bad.raw<0).all()
  assert bad.groupby(['row_id','seed']).ngroups==1033
 # Check all relaxed peak indices, including ties and the day mask.
 t=step.sort_values(['seed','row_id','slot'])
 y0=t.solar.to_numpy('f4').reshape(-1,96).astype(float)
 mix=t.mix.to_numpy('f4').reshape(-1,96).astype(float)
 b=.65*np.sqrt(np.maximum(y0,1e-6));lo=np.where(y0>.05,(mix-b).clip(0,1.05),-np.inf);hi=np.where(y0>.05,(mix+b).clip(0,1.05),-np.inf)
 possible=np.zeros_like(lo,bool)
 for j in range(96):
  tmp=lo.copy();tmp[:,j]=hi[:,j];possible[:,j]=(tmp.argmax(1)==j)&(tmp[:,j]>0)
 m=read('prior/envelope_windows.csv');m=m[m.data==('AU5' if tag=='AU864' else tag)].sort_values(['seed','row_id'])
 assert list(m.candidate_mask_hex)==[row.tobytes().hex() for row in np.packbits(possible,axis=1,bitorder='little')]
 print(tag,'50 prediction matrices, peak heights and times, daylight SSE, solar control OK')
close(s.groupby(['fold','site']).error_min.mean().groupby(level=0).mean().loc[['BR114','BR79','AU864']],[153.48,189.44,161.25],.005)
a=read('prior/BR114_panel.csv');q=a[a.arm.isin(['PG8','GRU'])].pivot(index=['site','seed','row_id'],columns='arm',values=['peak_time_ae_min','other_segment'])
bad=q.other_segment.PG8.astype(bool);assert bad.sum()==41 and bad.equals(q.other_segment.GRU.astype(bool))
delta=q.peak_time_ae_min.PG8-q.peak_time_ae_min.GRU
close([delta.where(~bad,0).groupby(level=[0,1]).mean().mean(),delta.where(bad,0).groupby(level=[0,1]).mean().mean()],[-28.21603575,-3.62696833])
q=read('prior/envelope_windows.csv');close(100*q[q.data=='BR114'].fraction_candidates.mean(),96.2184534)
a=read('prior/gate_sensitivity_windows.csv');a=a[(a['case']=='archived')&(a.fold!='april')]
v=a.groupby(['arm','fold','seed','site']).peak_time_min.mean().groupby(level=[0,1,2]).mean().groupby(level=0).mean()
t=read('rev7/Table7.csv').set_index('arm');close(v.loc[t.index],t.peak_time_min,1e-5)
print('Table 5 x4 and 7 x9, segment decomposition, envelope OK')
for path,ms,n,ref,col in [('rev7/03_latency','cpu_ms',200,'rev7/Table4','p50_ms'),('prior/cpu_measurements','cpu_ms',1200,'prior/cpu_session','median_ms'),('prior/same_session_measurements','ms',1200,'prior/same_session_cpu','p50_ms')]:
 x=read(path+'.csv');g=x.groupby('arm')[ms];t=read(ref+'.csv').set_index('arm')
 assert g.size().eq(n).all()
 close(g.median().loc[t.index],t[col]);close(g.quantile(.95).loc[t.index],t.p95_ms)
 print(path,g.median().to_dict())
x=np.fromfile(p/'board/main/packets.bin','<f4').reshape(200,2113)
assert [hashlib.sha256(row.tobytes()).hexdigest() for row in x]==list(csv('device_packets').packet_sha)
y=np.fromfile(p/'board/host.bin','<f4').reshape(200,2,96)
for i,k in enumerate(['PG8','GRU']):
 ref=np.fromfile(p/'board'/(k+'.ref'),'<f4').reshape(200,96)
 assert np.isfinite(y[:,i]).all() and np.max(abs(ref-y[:,i]))<4e-7 and np.array_equal(ref==0,y[:,i]==0)
print('Host FP32 and 200 packet hashes OK. The S3 log is checked separately below.')
scope=dict(np=np,pd=pd,itertools=itertools)
for name,selection in [('rev7/paired.py',['compare','holm']),('scripts/paired_pc.py',['run'])]:
 src=ast.parse((p/name).read_text(encoding='utf-8-sig'))
 src.body=[node for node in src.body if isinstance(node,ast.FunctionDef) and node.name in selection or isinstance(node,ast.Assign) and getattr(node.targets[0],'id','')=='MET']
 if name.startswith('rev7'):exec(compile(src,name,'exec'),scope)
v=csv('paired')
for tag,b in ext.groupby('fold'):
 u=pd.concat([b,csv(tag+'_controls')],ignore_index=True);u['site']=u.site.astype(str)
 r=v[v.cohort==tag].reset_index(drop=True)
 dates=pd.date_range('2025-09-01','2025-10-12') if tag=='AU864' else pd.date_range('2025-04-19','2025-05-08')
 pairs=list(dict.fromkeys(zip(r.model,r.reference)))
 a=scope['compare'](u,dates.strftime('%Y-%m-%d'),pairs,tag)
 a['holm_all_in_cohort']=scope['holm'](a.p_exact_week_swap.to_numpy())
 for col in r:
  if r[col].dtype.kind in 'iuf':close(a[col],r[col])
  else:assert list(a[col])==list(r[col])
 print(tag,'paired comparisons',len(a),'valid draws',int(a.valid_draws.iloc[0]),'OK')
import tempfile,subprocess
with tempfile.TemporaryDirectory() as tmp:
 out=Path(tmp)/'extra'
 subprocess.run([sys.executable,'-I','-B',str(p/'scripts/extras.py'),str(out)],check=True,stdout=subprocess.PIPE)
 for name in ['AU_strata.csv','extra_pairs.csv']:
  pd.testing.assert_frame_equal(pd.read_csv(out/name),read('results/'+name),check_exact=False,atol=1e-8)
print('Subgroups and extra pairs OK')
with tempfile.TemporaryDirectory() as tmp:
 for name,sub in [('device_report','replay'),('first_capture','first/parsed')]:
  dest=Path(tmp)/name
  subprocess.run([sys.executable,'-I','-B',str(p/'scripts'/(name+'.py')),str(dest)],check=True)
  for f in dest.glob('*'):
   other=p/'hardware'/sub/f.name
   if f.suffix=='.npy':
    assert np.array_equal(np.load(f),np.load(other))
   else:pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(other),check_exact=False,atol=1e-8)
assert 'verify OK' in (p/'hardware/receipts/restore_restored.txt').read_text()
assert b'task_wdt' not in (p/'hardware/serial.log').read_bytes()
print('PASS for checks listed above. Historical device logs replayed. No retraining, new board run or prospective evaluation in this command.')

