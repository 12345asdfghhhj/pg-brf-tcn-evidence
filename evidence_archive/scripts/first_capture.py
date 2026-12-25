"""Remove only contiguous watchdog diagnostic messages from the first post-timing UART dump. No predicted values inferred."""
from pathlib import Path
import re,sys,numpy as np,pandas as pd
h=Path(__file__).resolve().parents[1]/'hardware'
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
a=(h/'first/serial.log').read_bytes()
pattern=rb'(?:\x1b\[0;31mE \(\d+\) task_wdt: [^\n]*\x1b\[0m\r\n){6}\r\n\r\nBacktrace: [0-9xa-fA-F: ]+\r\n\r\n'
blocks=list(re.finditer(pattern,a));print('diagnostic blocks',len(blocks))
assert len(blocks)==8 and blocks[0].start()>a.index(b'HEAP1')
b=re.sub(pattern,b'',a);assert b'task_wdt' not in b
(out/'diagnostic_offsets.csv').write_text('start,end\n'+''.join('%d,%d\n'%m.span() for m in blocks))
ts=[];ys=np.full((200,2,96),np.nan,'f4')
for line in b.splitlines():
 if line.startswith(b'T,'):ts.append(list(map(int,line.split(b',')[1:])))
 if line.startswith(b'V,'):
  tag,i,k,hexdata=line.split(b',');assert len(hexdata)==768
  ys[int(i),int(k)]=np.frombuffer(bytes.fromhex(hexdata.decode()),dtype='>f4')
assert np.isfinite(ys).all() and len(ts)==2400
df=pd.DataFrame(ts,columns='run packet model order net_us full_us'.split())
assert df.groupby(['run','model']).packet.nunique().eq(200).all() and not df.duplicated(['run','packet','model']).any()
df.to_csv(out/'first_times.csv',index=False)
print(df.groupby('model')[['net_us','full_us']].quantile([.5,.95,1]))
np.save(out/'first_outputs.npy',ys)
if (h/'measured/device_power.npz').exists():
 p=np.load(h/'measured/device_power.npz')['outputs']
 print('identical two runs',np.array_equal(ys,p),'max abs difference',float(np.max(abs(ys-p))))

