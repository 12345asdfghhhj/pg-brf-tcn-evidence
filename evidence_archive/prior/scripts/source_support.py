from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mechanism import *
def main():
 df=pd.read_csv(R/'source/april/roles_metadata.csv').query('fit').reset_index(drop=True)
 idx=df.row.to_numpy('<i8');assert len(idx)==2016 and hashlib.sha256(idx.tobytes()).hexdigest()==A.load(base/'checks/01_lock.json')['fit']
 ctx=dict(np=np,zipfile=zipfile,struct=struct)
 A.take(R/'source/frozen/cross_loss_v2.py',['rows_only'],ctx)
 x,f,y=(ctx['rows_only'](Path(os.environ.get('BR_X','D:/wind3/outputs/c1_round1/data.npz')),k,idx,idx) for k in ['x','f','y'])
 assert x.shape==(2016,96,15) and f.shape==(2016,96,5) and np.isfinite(y).all()
 p=~(x[:,:,6]>.5).any(1);q=~(x[:,:,6:10]>.5).any((1,2));assert (p==q).all()
 ypk=(y*(f[:,:,4]>.05)).max(1);xpk=(x[:,:,0]*(x[:,:,14]>.05)).max(1)
 h=pd.DataFrame(dict(site=df.site,issue=df.issue_utc,row_id=idx,missing=p,zero_target=ypk==0,zero_hist=xpk==0,hist_pos=xpk>0,hi_hist=xpk>=.5,target_peak=ypk,hist_peak=xpk,all_hour_poa_zero=(x[:,:,1]==0).all(1),target_under10=ypk<.1))
 g=h.groupby(['site','missing']).agg(n=('site','size'),n_zero_hist=('zero_hist','sum'),n_zero_target=('zero_target','sum'),n_under_10pct=('target_under10','sum'),n_hist_half_or_above=('hi_hist','sum'),mean_hist_pu=('hist_peak','mean'),mean_target_pu=('target_peak','mean'),median_target_pu=('target_peak','median'),min_date=('issue','min'),max_date=('issue','max'))
 g.to_csv(D/'train_support_sites.csv')
 z=h.groupby('missing').agg(n=('site','size'),sites=('site','nunique'),days=('issue','nunique'),n_zero_hist=('zero_hist','sum'),n_zero_target=('zero_target','sum'),n_under_10pct=('target_under10','sum'),n_hist_half_or_above=('hi_hist','sum'),mean_hist_pu=('hist_peak','mean'),mean_target_pu=('target_peak','mean'),median_target_pu=('target_peak','median'),min_date=('issue','min'),max_date=('issue','max'))
 z.to_csv(D/'train_support.csv');print(z.round(4).to_string());print(g.reset_index().query('missing').round(4).to_string(index=False))
 print('AU externally',end=' ');u=au();x=u['x'];ps=(x[:,:,0]*(x[:,:,14]>.05)).max(1);tr=(u['y']*(u['f'][:,:,4]>.05)).max(1)
 print(sum(ps==0),sum(ps>=.5),ps.mean(),tr.mean())
 tab=[]
 for name,q in [('source',h),('AU',pd.DataFrame(dict(hist_peak=ps,target_peak=tr,missing=True)))]:
  for flag,t in q.groupby('missing'):
   for sub,k in [('all',np.full(len(t),True)),('zero',t.hist_peak.eq(0)),('positive',t.hist_peak.gt(0)),('at_least_half',t.hist_peak.ge(.5))]:
    u=t[k]
    tab.append([name,flag,sub,len(u),u.target_peak.eq(0).sum(),u.target_peak.gt(0).sum(),u.target_peak.mean(),u.target_peak.median()])
 pd.DataFrame(tab,columns=['data','missing','history_band','n','zero_target','positive_target','mean_target','median_target']).to_csv(D/'missingness_association.csv',index=False)
if __name__=='__main__':main()
