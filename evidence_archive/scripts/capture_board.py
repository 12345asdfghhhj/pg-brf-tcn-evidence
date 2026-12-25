"""Capture ESP32-S3 UART0 after hardware reset. No commands sent."""
from pathlib import Path
import serial,sys,time,datetime
from serial.tools.list_ports import comports
port=sys.argv[1]
ps=[p for p in comports() if p.device==port and p.vid==0x1a86 and p.pid==0x55d3]
assert len(ps)==1 and ps[0].serial_number==sys.argv[3]
end=time.monotonic()+300
with Path(sys.argv[2]).open('xb') as log,serial.Serial(port,115200,timeout=.5) as ser:
 ser.dtr=False;ser.rts=True;time.sleep(.12);ser.reset_input_buffer();ser.rts=False
 print(datetime.datetime.now().astimezone().isoformat(),'reset',flush=True)
 buf=b'';t=v=0
 while time.monotonic()<end:
  part=ser.read(max(1,ser.in_waiting))
  if not part:continue
  log.write(part);log.flush();buf+=part
  while b'\n' in buf:
   line,buf=buf.split(b'\n',1);line=line.strip()
   if line.startswith(b'T,'):t+=1
   elif line.startswith(b'V,'):v+=1
   elif line.startswith((b'CONFIG,',b'HEAP',b'DONE',b'BAD_',b'Guru',b'E (')):print(datetime.datetime.now().astimezone().isoformat(),line[:150],flush=True)
   if line==b'DONE':
    print('time',t,'vectors',v);assert (t,v)==(2400,400);sys.exit(0)
   if line.startswith((b'Guru',b'BAD_')):raise RuntimeError(line)
 raise TimeoutError((t,v))

