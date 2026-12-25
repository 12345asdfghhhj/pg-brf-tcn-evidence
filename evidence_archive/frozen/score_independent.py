"""Independent evaluator. Opens train-only target projection only after all-arm hash check. Writes aggregates only."""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,math
O=Path(r'D:\wind3_peak_interstate_data_20261210');L=Path(r'D:\wind3_r2_histpeak_20261210');R=Path(r'D:\wind3')
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def require():
 j=json.loads((L/'PREDICTION_COMMIT.json').read_text());pp=L/'LOCAL_new_period_predictions.npz';b=O/'interstate_predictors_blind.npz'
 for p,k in [(pp,'pred_hash'),(b,'release_hash'),(L/'gate_weights.json','weight_hash'),(L/'PRECOMMIT.md','precommit_hash')]:assert H(p)==j[k],k
 for k,h in j['code'].items():assert H(L/k)==h
 z=np.load(b);P=np.load(pp);assert np.array_equal(P['rows'],z['rows']);assert set(P.files)=={'rows','R2','fixed','weather','fitted_constant'}
 assert json.loads((O/'PREDICTORS_AUDIT.json').read_text())['eval_hash']==H(O/'EVAL_LOCK.json')
 return z,{k:P[k].astype(float) for k in P.files if k!='rows'},j
def targets(z):
 rows=z['rows'];ss=z['site'];ts=pd.to_datetime(z['issue'],utc=True);ys=np.full((len(rows),96),np.nan);ex=[];allflags=[]
 for s in range(42,52):
  ix=np.flatnonzero(ss==s);lo=ts[ix].min();hi=ts[ix].max()+pd.Timedelta(minutes=95*15)
  p=R/f'outputs/stage1/cleaned/PS_{s:03d}.parquet';d=pd.read_parquet(p,columns=['datetime_utc','p_ac_raw_kw','flag_data_gap','capacity_mw'],filters=[('split','==','train'),('datetime_utc','>=',lo.to_pydatetime()),('datetime_utc','<=',hi.to_pydatetime())]);d=d.set_index('datetime_utc');assert d.index.is_unique
  raw=R/f'data/cleaned1/data/clean/br_pvgen_clean/PS_{s:03d}_clean.csv';f=pd.read_csv(raw,usecols=['datetime_utc','split','interp_ac']);f.datetime_utc=pd.to_datetime(f.datetime_utc,utc=True);f=f.loc[(f.split=='train')&(f.datetime_utc>=lo)&(f.datetime_utc<=hi)].set_index('datetime_utc');assert f.index.is_unique
  for k in ix:
   t=pd.date_range(ts[k],periods=96,freq='15min');v=d.reindex(t);w=f.interp_ac.reindex(t);cap=z['cap'][k];assert np.all(v.capacity_mw.dropna()==cap/1000);yy=v.p_ac_raw_kw.to_numpy(float)/cap;nf=~np.isfinite(yy);oor=(yy<-.01)|(yy>1.05);gap=v.flag_data_gap.to_numpy()!=0;ip=w.to_numpy()!=0;valid=~(nf|oor|gap)
   strict=bool(valid.all() and not ip.any());relaxed=bool(valid.all());ys[k]=np.clip(yy,0,1.05)
   ex.append(dict(row=int(rows[k]),site=s,date=str(ts[k].date()),strict=strict,physically_valid=relaxed,nonfinite=int(nf.sum()),out_of_bounds=int(oor.sum()),missing_or_gap=int(gap.sum()),not_direct_or_flag_missing=int(ip.sum()),tiny_negative=int(((yy<0)&(yy>=-.01)).sum())))
 return ys,pd.DataFrame(ex).set_index('row').loc[rows].reset_index()
def longest(b):
 a=np.diff(np.r_[False,b,False].astype(int));x=np.flatnonzero(a==1);e=np.flatnonzero(a==-1);return np.max(e-x,initial=0)
def stats(p,y,g,cap):
 idx=np.flatnonzero(g);Y=y[idx];P=p[idx];e=P-Y;sc=15.;imax=int(idx[np.argmax(P)]);tmax=int(idx[np.argmax(Y)]);n=len(Y);ords=np.argsort(-Y,kind='stable');top=ords[:int(np.ceil(n*.10))];four=ords[:4];yy=np.arange(len(y));ys=(y>=.8)&g;ps=(p>=.8)&g;dp=np.diff(p);dy=np.diff(y);ip=int(np.argmax(abs(dp)));iy=int(np.argmax(abs(dy)))
 # numerator, denominator, optionally pooled within-plant square-root, all equal-sites afterward.
 tab={'nrmse':((e**2).sum(),n),'rmse_kw':(((cap*e)**2).sum(),n),'mae_pu':(abs(e).sum(),n),'mae_kw':(cap*abs(e).sum(),n),'peak_pu':(abs(P.max()-Y.max()),1),'peak_kw':(cap*abs(P.max()-Y.max()),1),'peak_time_min':(sc*abs(imax-tmax),1),'tail_top_decile_pu':(abs(e[top]).mean(),1),'tail_top_decile_kw':(cap*abs(e[top]).mean(),1),'top4_amp_pu':(abs(np.sort(P)[-4:].mean()-Y[four].mean()),1),'top4_truepos_pu':(abs(e[four]).mean(),1),'top4_truepos_kw':(cap*abs(e[four]).mean(),1),'longest_high_min':(sc*abs(longest(ps)-longest(ys)),1),'total_high_min':(sc*abs(ps.sum()-ys.sum()),1),'high_ge80_pu':(abs(p[ys]-y[ys]).sum(),ys.sum()),'ramp_all_pu':(abs(dp-dy).sum(),len(dp)),'ramp_all_kw':(cap*abs(dp-dy).sum(),len(dp)),'maxramp_amp_pu':(abs(abs(dp[ip])-abs(dy[iy])),1),'maxramp_amp_kw':(cap*abs(abs(dp[ip])-abs(dy[iy])),1),'maxramp_time_min':(sc*abs(ip-iy),1),'obs_high_window':(float(ys.any()),1),'pred_high_window':(float(ps.any()),1),'forecast_physviol':(int(((p<0)|(p>1.050001)).sum()),len(p))}
 return tab
def run(z,preds,y,qa,subset):
 mask=qa[subset].to_numpy(bool);sel=np.flatnonzero(mask);sites=np.unique(z['site'][sel]);cal=np.unique(z['issue'].astype('datetime64[D]'));K=len(sites);D=len(cal);S=len(preds);gg=z['f'][:,:,4]>.05
 if not K:return None
 arms=list(preds);regs=[]
 for k in sel:
  t=stats(preds[arms[0]][k],y[k],gg[k],z['cap'][k]);break
 metrics=list(t);V=np.zeros((D,K,S,len(metrics),2));siteid={v:i for i,v in enumerate(sites)};di={v:i for i,v in enumerate(cal)}
 for k in sel:
  for j,m in enumerate(arms):
   st=stats(preds[m][k],y[k],gg[k],z['cap'][k]);V[di[z['issue'][k].astype('datetime64[D]')],siteid[z['site'][k]],j,:,:]=list(st.values())
 sq=[metrics.index(v) for v in ['nrmse','rmse_kw']]
 def per_site(sums):
  den=sums[...,1];a=np.divide(sums[...,0],den,out=np.full(den.shape,np.nan),where=den>0);a[...,sq]=np.sqrt(a[...,sq]);return a
 T=per_site(V.sum(0))
 for i,s in enumerate(sites):
  for j,m in enumerate(arms):regs.append(dict(cohort=subset,site=int(s),n=int(np.sum(mask&(z['site']==s))),arm=m,**dict(zip(metrics,T[i,j]))))
 macro=pd.DataFrame([dict(cohort=subset,arm=m,n=len(sel),n_sites=K,**dict(zip(metrics,np.nanmean(T,axis=0)[j]))) for j,m in enumerate(arms)])
 # Shared 7 calendar day circular blocks; preserve all 20 calendar dates and equal station weights.
 rg=np.random.default_rng(20261210);a=rg.integers(0,D,size=(4000,math.ceil(D/7)));idx=(a[:,:,None]+np.arange(7))%D;ix=idx.reshape(4000,-1)[:,:D];ww=np.stack([(ix==i).sum(1) for i in range(D)],axis=1)
 point=macro.set_index('arm');paired=[]
 for p in range(0,len(ww),250):
  block=np.tensordot(ww[p:p+250],V,axes=(1,0));u=per_site(block);good=np.isfinite(u[:,:,:,0]).all((1,2));uu=u[good]
  with np.errstate(invalid='ignore',divide='ignore'): summary=np.nansum(uu,axis=1)/np.sum(np.isfinite(uu),axis=1)
  paired.append(summary)
 sims=np.concatenate(paired);ct=[]
 for other in ['R2','fixed','fitted_constant']:
  active=arms.index('weather');comp=arms.index(other);d=sims[:,active]-sims[:,comp]
  for k,f in enumerate(metrics):
   ok=np.isfinite(d[:,k]);er=point.loc['weather',f]-point.loc[other,f];lo,hi=np.nanpercentile(d[:,k],[2.5,97.5]) if ok.any() else (np.nan,np.nan);v=sims[:,comp,k];dr=np.divide(100*d[:,k],v,out=np.full(len(v),np.nan),where=np.abs(v)>1e-15);ok2=np.isfinite(dr);lr,hr=np.nanpercentile(dr,[2.5,97.5]) if ok2.any() else (np.nan,np.nan);v0=point.loc[other,f]
   ct.append(dict(cohort=subset,comparator=other,metric=f,delta=er,delta_lo=lo,delta_hi=hi,relative_pct=(100*er/v0 if abs(v0)>1e-15 else np.nan),relative_lo=lr,relative_hi=hr,improved_sites=int(np.sum(T[:,active,k]<T[:,comp,k])),worse_sites=int(np.sum(T[:,active,k]>T[:,comp,k])),n_sites=K,abs_draws=int(ok.sum()),rel_draws=int(ok2.sum())))
 return macro,pd.DataFrame(regs),pd.DataFrame(ct),dict(n=len(sel),sites=sites.tolist(),n_day_centers=int(gg[sel].sum()),daylight_80_n=int(((y[sel]>=.8)&gg[sel]).sum()),days_high=int((((y[sel]>=.8)&gg[sel]).any(1)).sum()),n_obs_centers=int(len(sel)*96),common_bootstrap_n=len(sims))
def main():
 z,p,j=require();y,qa=targets(z);qa.to_csv(O/'target_support_ledger.csv',index=False);mans={};out=[]
 for sub in ('strict','physically_valid'):
  v=run(z,p,y,qa,sub)
  if v is not None:out.append(v);mans[sub]=v[3]
 for i,file in enumerate(['independent_macro.csv','independent_site.csv','independent_paired.csv']):pd.concat([x[i] for x in out]).to_csv(O/file,index=False)
 audit={'support':mans,'source_pred_sha256':j['pred_hash'],'source_eval_sha256':H(O/'EVAL_LOCK.json'),'program_sha256':H(Path(__file__)),'invalid_center_reasons':qa[['nonfinite','out_of_bounds','missing_or_gap','not_direct_or_flag_missing','tiny_negative']].sum().to_dict(),'no_formal_test_read':True};(O/'score_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit,indent=1))
if __name__=='__main__':main()
