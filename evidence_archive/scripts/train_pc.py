import cProfile
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
def fit(t,seed,arch,obj,label):
 tag,n,ids,x,f,orig,c,sites,w=t;dev=tag!='final'
 y=orig.copy();a=np.load(V/'train.npz');loc=np.searchsorted(a['ids'],ids[:n]);assert np.array_equal(y[:n],a['old'][loc])
 y[:n]=a[label][loc]
 key=f'{tag}_{arch}_{obj}_{seed}_{label}'
 if (L/(key+'.json')).exists():return
 pg=field.prep(x,f,w);inp=pg if arch=='PG8' else G.fields(x,f,w,c);sol=pg[-1][:,:,4]
 torch.manual_seed(seed);rg=np.random.default_rng(seed);net=field.Net(8) if arch=='PG8' else G.Net()
 ini=fingerprint(net);opt=torch.optim.AdamW(net.parameters(),lr=.002 if dev else .003,weight_decay=.001);ty=torch.from_numpy(y)
 sz={k:(sites[:n]==k).sum() for k in set(sites[:n])};ww=c[:n]/np.array([sz[k] for k in sites[:n]]);wt=torch.from_numpy((ww/ww.mean()).astype('f4'))
 it=0;log=[];start=stamp();perms=[]
 for e in range(6 if dev else 25):
  perm=rg.permutation(n);perms.append(perm);ls=[]
  for ii in ([perm[j:j+64] for j in range(0,n,64)] if dev else np.array_split(perm,32)):
   p=net(*(v[ii] for v in inp)).clamp(0,1.05);q=ty[ii];s=sol[ii]
   if obj=='composite':loss=field.loss(p,q,s,True)
   elif obj=='original':loss=X.old_objective(p,q,s,wt[ii])
   else:
    m=s>.05;u=p.masked_fill(~m,0);v=q.masked_fill(~m,0);F=torch.nn.functional
    rm=((p-q).square()*(.05+m.float())).sum()/(.05+m.float()).sum()
    diff=F.smooth_l1_loss(p.diff(),q.diff(),beta=.12)
    peak=F.smooth_l1_loss(u.amax(1),v.amax(1),beta=.16)
    top=F.smooth_l1_loss(u.topk(4).values.mean(1),v.topk(4).values.mean(1),beta=.16)
    loss=rm+(.0 if obj=='no_diff' else .10*diff)+.17*((0 if obj=='no_peak' else .4*peak)+(0 if obj=='no_top4' else .6*top))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step();it+=1;ls.append(loss.item())
  log.append(float(np.mean(ls)))
 assert np.isfinite(log).all()
 match=None
 if dev:
  net.eval()
  with torch.inference_mode():p=torch.cat([net(*(v[ii] for v in inp)).clamp(0,1.05) for ii in np.array_split(np.arange(n,len(y)),int(np.ceil((len(y)-n)/96)))]).numpy()
  if label=='old' and obj=='composite':
   r=pd.read_csv(base/'checks/04_05_fit_log.csv');match=sha(p)==r.loc[(r.fold==tag)&(r.arm==arch)&(r.seed==seed),'prediction_sha256'].item()
  np.save(V/(key+'.npy'),p)
 else:
  assert it==800
  if label=='old':
   f0=f'equal_{arch}_{obj}_{seed}.pt';path=R/'source/frozen'/f0 if obj=='composite' else Path('D:/wind3/pg_rev5_validation/review/fits')/f0
   assert A.sha(path)==A.load(base/'checks/01_fit_commit.json')['weights'][f0]
   ref=torch.load(path,map_location='cpu',weights_only=True)['state'];match=all(torch.equal(v,ref[k]) for k,v in net.state_dict().items())
  torch.save(net.state_dict(),M/(key+'.pt'))
 entry=dict(key=key,fold=tag,n=n,seed=seed,arch=arch,obj=obj,label=label,start=start,end=stamp(),steps=it,initial=ini,order=sha(np.array(perms)),trained=fingerprint(net),match=match,train_loss=log)
 (L/(key+'.json')).write_text(json.dumps(entry,indent=2));print(key,match,stamp(),flush=True)
if __name__=='__main__':
 assert A.sha(V/'train.npz')==A.load(L/'label_lock.json')['hashes']['train.npz']
 seed=int(sys.argv[1])
 with threadpool_limits(1):
  if seed<=44:
   for t in X.split():
    for label in ['old','quality']:
     for arch in ['PG8','GRU']:fit(t,seed,arch,'composite',label)
    for obj in ['no_peak','no_top4','no_diff']:fit(t,seed,'PG8',obj,'old')
  t=final()
  for label in ['old','quality','broad']:
   for obj in (['composite'] if label=='broad' else ['composite','original']):
    for arch in ['PG8','GRU']:fit(t,seed,arch,obj,label)


