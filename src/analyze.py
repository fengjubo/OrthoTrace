import pathlib,json,collections,math,time,itertools
import numpy as np,pandas as pd
from scipy.stats import fisher_exact,chi2
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
R=pathlib.Path(__file__).resolve().parents[1];OUT=R/'results'
def bh(p):
 p=np.array(p);ix=np.argsort(p);q=np.empty(len(p));q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def occurs(p,s):
 it=iter(s);return all(any(x==v for x in it) for v in p)
def ngrams(s):return {tuple(s[i:i+n]) for n in [1,2,3] for i in range(len(s)-n+1)}
def prefixspan(seqs,minsup=.05,maxlen=3):
 """Singleton-itemset prefix projection; unlimited gaps; one support per trajectory."""
 out={};threshold=max(10,math.ceil(minsup*len(seqs)))
 def grow(pre,proj):
  ext=collections.defaultdict(list)
  for sid,pos in proj:
   seen=set()
   for j in range(pos,len(seqs[sid])):
    v=seqs[sid][j]
    if v not in seen:ext[v].append((sid,j+1));seen.add(v)
  for v,db in sorted(ext.items()):
   if len(db)<threshold:continue
   p=pre+(v,);out[p]=set(i for i,j in db)
   if len(p)<maxlen:grow(p,db)
 grow((),[(i,0) for i in range(len(seqs))]);return out

def stats(present,y):
 a=int(sum(present & (y==1)));b=int(sum(present & (y==0)));c=int(sum(~present & (y==1)));d=int(sum(~present & (y==0)))
 return dict(fail_support=a/max(1,a+c),success_support=b/max(1,b+d),odds_ratio=(a+.5)*(d+.5)/((b+.5)*(c+.5)),p=fisher_exact([[a,b],[c,d]])[1],support=int(a+b))
def cmh(x,y,strata):
 num=den=up=down=0.;valid=0
 for ids in strata.values():
  a=np.sum(x[ids] & (y[ids]==1));b=np.sum(x[ids] & (y[ids]==0));c=np.sum(~x[ids] & (y[ids]==1));d=np.sum(~x[ids] & (y[ids]==0));n=a+b+c+d
  if n<=1:continue
  var=(a+b)*(c+d)*(a+c)*(b+d)/(n*n*(n-1))
  if var<=0:continue
  num+=a-(a+b)*(a+c)/n;den+=var;up+=a*d/n;down+=b*c/n;valid+=1
 return (up/down if down else np.nan,chi2.sf(num*num/den,1) if den else np.nan,valid)
def split(df,seed):
 tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(df,groups=df.task_group));assert not set(df.iloc[tr].task_group)&set(df.iloc[te].task_group);return tr,te

def features(seq,repeats,mode,pats=()):
 n=len(seq);c=collections.Counter(seq);d={}
 if mode in ['stats','fusion']:d.update(events=n,unique=len(c),repeats=sum(repeats),switches=sum(a!=b for a,b in zip(seq,seq[1:])))
 if mode in ['bag','grams','fusion']:d.update({'a:'+a:v for a,v in c.items()})
 if mode in ['grams','fusion']:
  d.update({'n:'+','.join(p):1 for p in ngrams(seq) if len(p)>1})
 if mode in ['patterns','fusion']:d.update({'p:'+','.join(p):int(occurs(p,seq)) for p in pats})
 return d

def evaluate(df,tr,te,k,rep,mode,seed=2026,shuffle=False):
 if len(tr)<40 or len(te)<20 or df.iloc[tr].failure.nunique()<2 or df.iloc[te].failure.nunique()<2:return None,None
 y=df.failure.to_numpy();seq=[];reps=[];rng=np.random.default_rng(seed)
 for _,r in df.iterrows():
  inds=[i for i,s in enumerate(r.event_steps) if s<=k];s=[r[rep][i] for i in inds];rr=[r.repeats[i] for i in inds]
  if shuffle:rng.shuffle(s)
  seq.append(s);reps.append(rr)
 pats=[]
 if mode in ['patterns','fusion']:
  mined=prefixspan([seq[i] for i in tr],.05,3)
  ranked=[]
  for p,ids in mined.items():
   x=np.array([j in ids for j in range(len(tr))]);ss=stats(x,y[tr]);ranked.append((ss['p'],p))
  pats=[p for _,p in sorted(ranked)[:50]]
 if mode=='prior':prob=np.full(len(te),y[tr].mean())
 else:
  feats=[features(s,rr,'grams' if mode=='meta_grams' else mode,pats) for s,rr in zip(seq,reps)]
  if mode in ['meta','meta_grams']:
   for i,(_,row) in enumerate(df.iterrows()):feats[i].update({'domain='+row.benchmark:1,'model='+row.model:1,'harness='+row.harness:1})
  v=DictVectorizer();X=v.fit_transform([feats[i] for i in tr]);Z=v.transform([feats[i] for i in te]);clf=LogisticRegression(C=1,max_iter=1000,solver='liblinear',random_state=seed);clf.fit(X,y[tr]);prob=clf.predict_proba(Z)[:,1]
 result=dict(k=k,representation=rep,feature=mode,shuffle=shuffle,seed=seed,n_train=len(tr),n_test=len(te),coverage=len(te)/max(1,sum(df.partition=='test')),failure_prevalence=y[te].mean(),auroc=roc_auc_score(y[te],prob),auprc=average_precision_score(y[te],prob),f1=f1_score(y[te],prob>=.5))
 predictions=pd.DataFrame(dict(session_id=df.iloc[te].session_id,task_group=df.iloc[te].task_group,y=y[te],prob=prob));return result,predictions

def main():
 t=time.time();rows=[json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()];df=pd.DataFrame(rows);df['failure']=1-df.success.astype(int)
 assert df.session_id.is_unique
 df.loc[~df.task_id_verified].drop(columns=['fine','coarse','event_steps','repeats']).to_csv(OUT/'excluded_unverified_tasks.csv',index=False)
 df=df[df.task_id_verified].reset_index(drop=True);rows=df.to_dict('records')
 for field in ['benchmark','model','harness']:
  df.groupby(field).agg(n=('session_id','size'),tasks=('task_group','nunique'),success_rate=('success','mean'),median_calls=('n_spans','median'),mean_calls=('n_spans','mean')).to_csv(OUT/(field+'_summary.csv'))
 df.drop(columns=['fine','coarse','event_steps','repeats']).to_csv(OUT/'trajectory_metadata.csv',index=False)
 a=collections.Counter(x for r in rows for x in r['fine']);pd.Series(a).sort_values(ascending=False).to_csv(OUT/'action_counts.csv')
 tr,te=split(df,2026);df['partition']='train';df.loc[te,'partition']='test';df[['session_id','task_group','partition']].to_csv(OUT/'split_2026.csv',index=False)
 y=df.failure.to_numpy();seq=df.fine.tolist();grams_cache=[ngrams(s) for s in seq];discovery=[];validation=[]
 for family in ['ngram','subsequence']:
  if family=='subsequence':mined=prefixspan([seq[i] for i in tr])
  else:
   mined=collections.defaultdict(set)
   for j,i in enumerate(tr):
    for p in ngrams(seq[i]):mined[p].add(j)
   mined={p:ids for p,ids in mined.items() if len(ids)>=max(10,math.ceil(.05*len(tr)))}
  # Exact support-set dedup: keep longest; bounded redundancy filtering, not global closed mining.
  uniq={}
  for p,ids in sorted(mined.items(),key=lambda z:(-len(z[0]),z[0])):uniq.setdefault(tuple(sorted(ids)),p)
  for p in uniq.values():
   x=np.array([occurs(p,s) if family=='subsequence' else p in grams_cache[i] for i,s in enumerate(seq)]);ss=stats(x[tr],y[tr]);discovery.append(dict(family=family,pattern=' > '.join(p),**ss))
   vs=stats(x[te],y[te]);validation.append(dict(family=family,pattern=' > '.join(p),**vs))
 disc=pd.DataFrame(discovery);disc['q']=bh(disc.p);val=pd.DataFrame(validation);val['q']=bh(val.p)
 # CMH controls jointly original task, model and length bin. Sparse strata reported explicitly.
 strata=collections.defaultdict(list);st2=collections.defaultdict(list)
 for i,r in df.iterrows():
  strata[r.task_group].append(i);st2[(r.task_group,r.model,int(np.log2(max(1,r.n_spans))))].append(i)
 checks=[]
 for _,r in disc.sort_values('q').head(30).iterrows():
  p=tuple(r.pattern.split(' > '));x=np.array([occurs(p,s) if r.family=='subsequence' else p in grams_cache[i] for i,s in enumerate(seq)]);o,pv,n=cmh(x,y,strata);o2,p2,n2=cmh(x,y,st2);checks.append(dict(pattern=r.pattern,family=r.family,pooled_full_or=stats(x,y)['odds_ratio'],task_cmh_or=o,task_cmh_p=pv,task_strata=n,joint_cmh_or=o2,joint_cmh_p=p2,joint_strata=n2))
 disc.to_csv(OUT/'patterns_discovery.csv',index=False);val.to_csv(OUT/'patterns_holdout.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'patterns_controls.csv',index=False)
 # Held-out association consistency, selected solely on discovery p values.
 gen=[]
 for _,r in disc.sort_values('q').head(10).iterrows():
  p=tuple(r.pattern.split(' > '));x=np.array([occurs(p,s) if r.family=='subsequence' else p in grams_cache[i] for i,s in enumerate(seq)])
  for field in ['benchmark','model']:
   for name,g in df.iloc[te].groupby(field):
    ix=g.index.to_numpy();gen.append(dict(pattern=r.pattern,family=r.family,axis=field,group=name,n=len(ix),**stats(x[ix],y[ix])))
 pd.DataFrame(gen).to_csv(OUT/'pattern_generalization.csv',index=False)
 print('patterns',len(disc),'elapsed',time.time()-t,flush=True)
 metrics=[];pred=[]
 for seed in [2026,2027,2028]:
  tr0,te0=split(df,seed)
  for k in [3,5,10,20]:
   eligible=df.n_spans.to_numpy()>=k;tr=tr0[eligible[tr0]];te=te0[eligible[te0]]
   conditions=[('fine',m,False) for m in ['prior','stats','bag','grams','patterns','fusion','meta','meta_grams']]
   if seed==2026:conditions += [('coarse','grams',False),('fine','grams',True)]
   for rep,mode,sh in conditions:
    m,prediction=evaluate(df,tr,te,k,rep,mode,seed,sh)
    if m:
     m['coverage']=len(te)/len(te0);metrics.append(m)
     if seed==2026:prediction=prediction.assign(k=k,representation=rep,feature=mode,shuffle=sh);pred.append(prediction)
   print('early',seed,k,round(time.time()-t,1),flush=True)
 pd.DataFrame(metrics).to_csv(OUT/'early_metrics.csv',index=False);pd.concat(pred).to_csv(OUT/'early_predictions.csv',index=False)
 # Cold task AND cold domain/model: training excludes all test task IDs and the held-out axis value.
 cross=[];tr0,te0=split(df,2026);k=5;eligible=df.n_spans.to_numpy()>=k
 for field in ['benchmark','model']:
  for name in sorted(df[field].unique()):
   tr=tr0[eligible[tr0] & (df.iloc[tr0][field].to_numpy()!=name)];te=te0[eligible[te0] & (df.iloc[te0][field].to_numpy()==name)]
   for mode in ['prior','bag','grams']:
    m,_=evaluate(df,tr,te,k,'fine',mode)
    if m:m.update(axis=field,heldout=name);cross.append(m)
 pd.DataFrame(cross).to_csv(OUT/'cold_transfer.csv',index=False)
 (OUT/'run_summary.json').write_text(json.dumps(dict(rows=len(df),tasks=df.task_group.nunique(),success_rate=df.success.mean(),spans=int(df.n_spans.sum()),seconds=time.time()-t,pattern_tests=len(disc),discovery_q05=int(sum(disc.q<.05)),holdout_q05=int(sum(val.q<.05))),indent=2))
if __name__=='__main__':main()
