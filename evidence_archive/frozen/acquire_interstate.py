"""Read-only 00 UTC NOAA GFS DSWRF retrieval for 17 prospective R2 dates.
Writes only newly created sibling result files. No target/forecast scores.
"""
import numpy as np
import os,json,sys,hashlib,datetime as dt,ctypes as C, time,argparse
from pathlib import Path
from urllib.request import Request,urlopen
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor,as_completed
from threading import Lock
R=Path(r'D:\wind3'); out=Path(r'D:\wind3_peak_interstate_data_20261210');groot=R/'outputs/gfs_vintage'
defs=groot/'definitions'; libs=groot/'deps/eccodes'
os.environ['ECCODES_DEFINITION_PATH']=str(defs); keep=os.add_dll_directory(str(libs));lib=C.CDLL(str(libs/'eccodes.dll'))
P=C.c_void_p;K=C.c_char_p;N=C.c_size_t;L=C.c_long;J=C.c_int;F=C.c_double
def sig(n,ret,*args):
 f=getattr(lib,n);f.restype=ret;f.argtypes=args;return f
new=sig('codes_handle_new_from_message_copy',P,P,P,N);close=sig('codes_handle_delete',J,P)
long=sig('codes_get_long',J,P,K,C.POINTER(L));double=sig('codes_get_double',J,P,K,C.POINTER(F))
elements=sig('codes_get_double_elements',J,P,K,C.POINTER(J),N,C.POINTER(F))
lock=Lock()
ref=json.loads((R/'outputs/hourly24/records/2024-10-01_13.json').read_text());pts=list(ref['regional']);grids=[ref['regional'][p]['grid'] for p in pts]
def decode(data,stamp,lead,start):
 h=new(None,data,len(data));assert h
 def get(k,typ,fun):
  val=typ();assert fun(h,k.encode(),C.byref(val))==0,k;return val.value
 try:
  obs={k:get(k,L,long) for k in ('dataDate','dataTime','startStep','endStep','Ni','Nj','iScansNegatively','jScansPositively','jPointsAreConsecutive','alternativeRowScanning','discipline','parameterCategory','parameterNumber')}
  assert obs==dict(zip(obs,[int(stamp),0,start,lead,1440,721,0,0,0,0,0,4,192])),obs
  geo={k:get(k,F,double) for k in ('latitudeOfFirstGridPointInDegrees','longitudeOfFirstGridPointInDegrees','iDirectionIncrementInDegrees','jDirectionIncrementInDegrees')}
  assert list(geo.values())==[90.0,0.0,0.25,0.25],geo
  ii=(J*len(pts))(*[round((90-y)*4)*1440+round((x%360)*4)%1440 for y,x in grids]);vals=(F*len(pts))()
  assert elements(h,b'values',ii,len(pts),vals)==0
  vv=list(vals);assert all(np.isfinite(v) and 0<=v<=1400 for v in vv)
  return vv
 finally: close(h)
def fetch(day,lead):
 stamp=day.replace('-','');issue=dt.datetime.fromisoformat(day+'T12:00:00+00:00');startblock=((lead-1)//6)*6
 key=f'gfs.{stamp}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03d}';url='https://noaa-gfs-bdp-pds.s3.amazonaws.com/'+key
 for attempt in range(3):
  try:
   with urlopen(url+'.idx',timeout=12) as f:
    assert f.status==200; ti=parsedate_to_datetime(f.headers['Last-Modified']); txt=f.read(512000); lines=txt.decode('ascii').splitlines()
   assert ti<=issue; needle=f':d={stamp}00:DSWRF:surface:{startblock}-{lead} hour ave fcst:'; ix=[i for i,r in enumerate(lines) if needle in r];assert len(ix)==1
   a,b=[int(lines[ix[0]+j].split(':')[1]) for j in (0,1)];assert 0<b-a<=3000000
   with urlopen(Request(url,headers={'Range':f'bytes={a}-{b-1}'}),timeout=18) as f:
    td=parsedate_to_datetime(f.headers['Last-Modified']);assert td<=issue and f.status==206 and f.headers.get('Content-Range','').startswith(f'bytes {a}-{b-1}/')
    dat=f.read(b-a+1)
   assert len(dat)==b-a and dat[:4]==b'GRIB' and dat[-4:]==b'7777' and int.from_bytes(dat[8:16],'big')==len(dat)
   with lock:v=decode(dat,stamp,lead,startblock)
   return dict(day=day,lead=lead,issue=issue.isoformat(),key=key,byte_range=[a,b-1],idx_time=ti.isoformat(),data_time=td.isoformat(),idx_sha256=hashlib.sha256(txt).hexdigest(),grib_sha256=hashlib.sha256(dat).hexdigest(),values=v)
  except Exception as e:
   if attempt==2: return dict(day=day,lead=lead,error=repr(e))
   time.sleep(.35*(attempt+1))

# Public IBGE 2024 table 1.1.2, SIRGAS2000 state capitals, not plant coordinates.
center={'GO':[-(16+40/60+48.82/3600),-(49+15/60+23.23/3600)], 'MS':[-(20+27/60+45.36/3600),-(54+36/60+30.96/3600)], 'BA':[-(12+58/60+27.12/3600),-(38+30/60+44.64/3600)]}
orig=grids.copy();origids=pts.copy()
# Use original decoder and common GFS latlon convention.
pts=[f'{s}:{p}' for s in center for p in origids]
grids=[tuple(round((xy[k]-orig[-1][k]+c[k])*4)/4 for k in (0,1)) for c in center.values() for xy in orig]
def main_interstate():
 days=[str(d) for d in np.arange(np.datetime64('2025-04-19'),np.datetime64('2025-05-09'))]
 # Include all 24 lead-end messages; leads 25..30 are midnight UTC hours, not imputed.
 leads=list(range(13,37)); records=out/'records';records.mkdir(exist_ok=True)
 proto={'dates':days,'states':center,'site_states':{str(k):('GO' if k in (42,43,44,48,49,50) else ('MS' if k in (45,46,47) else 'BA')) for k in range(42,52)},'state_order':list(center),'point_ids':pts,'points_latlon':grids,'source_grid_points':orig,'issue':'12 UTC','cycle':'00 UTC','lead_end':leads,'target_read':'none','publication_condition':'data.index HTTP dates <= noon issue; full range >= length; validated GRIB dataDate, dataTime, startStep, endStep, discipline, parameter, grid; hash raw range + index','geo_url':'https://anuario.ibge.gov.br/images/aeb/2024/s1/2_pdf/s1t1102.pdf','hold_policy':'No 264/PS001, no protected six or local val/test. Prior site-level data quality summary exists; no evidence before cohort lock of candidate training or evaluation on these 10 site IDs.'}
 meta=out/'COHORT_GEOMETRY_LOCK.json'; raw=json.dumps(proto,ensure_ascii=True,indent=2)
 if meta.exists(): assert meta.read_text()==raw
 else: meta.write_text(raw)
 lookup={}; todo={}
 with ThreadPoolExecutor(max_workers=15) as ex:
  for day in days:
   for lead in leads:
    fil=records/f'{day}_{lead}.json'
    if fil.exists():lookup[day,lead]=json.loads(fil.read_text())
    else:todo[ex.submit(fetch,day,lead)]=day,lead
  for fu in as_completed(todo):
   day,lead=todo[fu]; rec=fu.result();lookup[day,lead]=rec
   if 'error' not in rec:
    with (records/f'{day}_{lead}.json').open('x') as h:json.dump(rec,h)
   else: print('FAIL',day,lead,rec['error'],flush=True)
   if len(lookup)%60==0:print('progress',len(lookup),flush=True)
 H=np.full((len(days),24,len(pts)),np.nan);done=[];bydate={}
 for i,d in enumerate(days):
  if any('error' in lookup[d,l] for l in leads):continue
  for L0 in [12,18,24,30]:
   a=np.array([lookup[d,l]['values'] for l in range(L0+1,L0+7)])
   H[i,L0-12:L0-6]=np.diff(a*np.arange(1,7)[:,None],axis=0,prepend=np.zeros((1,len(pts))))
  done.append(d);bydate[d]=min((dt.datetime.fromisoformat(lookup[d,l]['issue'])-max(dt.datetime.fromisoformat(lookup[d,l][fld]) for fld in ['idx_time','data_time'])).total_seconds()/3600 for l in leads)
 assert len(done)>0, 'no eligible NOAA timetable'
 np.savez(out/'weather.npz',days=days,hourly=H.astype('f4').reshape(len(days),24,3,8),usable=np.isfinite(H).all((1,2)),pts=pts)
 result={'n_days':len(done),'days':done,'n_records':24*len(done),'min_margin_hours':min(bydate.values()),'bydate_gap_h':bydate,'raw_bytes':sum(1+x['byte_range'][1]-x['byte_range'][0] for x in lookup.values() if 'error' not in x),'min_deacc':float(np.nanmin(H)),'max_deacc':float(np.nanmax(H)),'min_midnight':float(np.nanmin(H[:,12:18])),'max_midnight':float(np.nanmax(H[:,12:18]))}
 (out/'weather_audit.json').write_text(json.dumps(result,indent=2))
 print(result,flush=True)
if __name__=='__main__':main_interstate()
