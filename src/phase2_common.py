import sys,json,pathlib,collections,math,time
import numpy as np,pandas as pd
from scipy.stats import norm
from analyze import prefixspan,ngrams,occurs,stats,cmh,bh,split
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_phase2';D=R/'data/processed_phase2'
def load():
 d=pd.DataFrame(map(json.loads,(D/'traces.jsonl').open()));d['failure']=1-d.success.astype(int);return d

def membership(seqs,patterns):
 ng=[ngrams(s) for s in seqs];return np.array([[p in ng[i] if family=='ngram' else occurs(p,s) for family,p in patterns] for i,s in enumerate(seqs)],dtype=bool)
def candidates(seqs,support=.05):
 out=[]
 for family in ['ngram','subsequence']:
  mined=prefixspan(seqs,support,3) if family=='subsequence' else collections.defaultdict(set)
  if family=='ngram':
   for i,s in enumerate(seqs):
    for p in ngrams(s):mined[p].add(i)
   mined={p:v for p,v in mined.items() if len(v)>=max(10,math.ceil(support*len(seqs)))}
  seen=set()
  for p,ids in sorted(mined.items(),key=lambda z:(-len(z[0]),z[0])):
   k=tuple(sorted(ids))
   if k in seen:continue
   seen.add(k);out.append((family,p))
 return out

def contrasts(df,X,cols):
 """Equal task-weighted failure-minus-success prevalence inside matched context groups.
 Zero contrasts are retained. No continuity-corrected ORs are averaged."""
 y=df.failure.to_numpy();taskdiff=collections.defaultdict(list);inform=collections.defaultdict(list);pergroup=[]
 for key,ix in df.groupby(cols,sort=True).indices.items():
  ix=np.asarray(ix);bad=ix[y[ix]==1];good=ix[y[ix]==0]
  if not len(bad) or not len(good):continue
  delta=X[bad].mean(0)-X[good].mean(0);task=df.iloc[ix[0]].task_group;taskdiff[task].append(delta);inform[task].append(X[ix].any(0)&~X[ix].all(0));pergroup.append(delta)
 if not taskdiff:
  n=X.shape[1];return dict(delta=np.zeros(n),se=np.full(n,np.inf),effective_tasks=np.zeros(n),n_tasks=0,task_deltas=np.zeros((0,n)),tasks=[])
 tasks=sorted(taskdiff);a=np.array([np.mean(taskdiff[t],axis=0) for t in tasks]);active=np.array([np.any(inform[t],axis=0) for t in tasks]);se=a.std(0,ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.full(X.shape[1],np.inf)
 return dict(delta=a.mean(0),se=se,effective_tasks=active.sum(0),n_tasks=len(a),task_deltas=a,tasks=tasks)

def evaluate_patterns(df,X):
 y=df.failure.to_numpy();records=[];tm=contrasts(df,X,['task_group','model']);th=contrasts(df,X,['task_group','harness']);ta=contrasts(df,X,['task_group']);context=[];context_valid=[];context_domains=[]
 # Fully fixed task/model/harness has no repeated runs. Consistency must be evaluated
 # across the two estimable partial-context families, never fictitious full strata.
 for axes in [['benchmark','model'],['benchmark','harness']]:
  for _,g in df.groupby(axes):
   if len(g)<30:continue
   ix=g.index.to_numpy();c=contrasts(g.reset_index(drop=True),X[ix],['task_group'])
   if c['n_tasks']>=5:
    context.append(c['delta']);context_valid.append(c['effective_tasks']>=5);context_domains.append(g.benchmark.iloc[0])
 ctx=np.array(context);pooled=X[y==1].mean(0)-X[y==0].mean(0);direction=np.sign(tm['delta']);agree=(np.sign(tm['delta'])==np.sign(th['delta']))&(direction!=0)
 valid=np.array(context_valid);ncontexts=valid.sum(0) if len(ctx) else np.zeros(X.shape[1]);cons=np.sum((np.sign(ctx)==direction)&valid,axis=0)/np.maximum(1,ncontexts) if len(ctx) else np.zeros(X.shape[1]);strength=np.maximum(0,np.minimum(np.abs(tm['delta'])-1.96*tm['se'],np.abs(th['delta'])-1.96*th['se']));eff=np.minimum(tm['effective_tasks'],th['effective_tasks'])
 score=strength*cons*np.log1p(eff)/np.log1p(max(1,df.task_group.nunique()));score[~agree|(eff<20)|(cons<.6)|(ncontexts<3)]=0
 for j in range(X.shape[1]):
  s=stats(X[:,j],y);dt=tm['delta'][j];dh=th['delta'][j]
  status='unidentified' if eff[j]<5 else 'reversed' if np.sign(pooled[j])!=np.sign(dt) else 'weakened' if abs(dt)<.5*abs(pooled[j]) else 'stable_point'
  rec=dict(support_rate=X[:,j].mean(),pooled_delta=pooled[j],**s,task_delta=ta['delta'][j],tm_delta=dt,tm_se=tm['se'][j],th_delta=dh,th_se=th['se'][j],tm_effective_tasks=tm['effective_tasks'][j],th_effective_tasks=th['effective_tasks'][j],context_consistency=cons[j],n_contexts=int(ncontexts[j]),n_domains=len({domain for domain,validctx in zip(context_domains,valid[:,j]) if validctx}) if len(ctx) else 0,cab_score=score[j],direction=direction[j],audit_status=status,uncertainty_lower=strength[j],adjusted_score=min(abs(dt),abs(dh)) if agree[j] else 0)
  records.append(rec)
 return pd.DataFrame(records),tm,th

def rank_patterns(summary,X,method,k):
 if method=='support':scores=summary.support_rate.to_numpy();directions=np.sign(summary.pooled_delta)
 elif method=='global_or':scores=np.abs(np.log(summary.odds_ratio));directions=np.sign(summary.pooled_delta)
 elif method=='adjusted':scores=summary.adjusted_score.to_numpy();directions=np.sign(summary.tm_delta)
 elif method=='cab_no_consistency':scores=summary.uncertainty_lower.to_numpy()*(summary.tm_delta*summary.th_delta>0)*(summary.tm_effective_tasks>=20)*(summary.th_effective_tasks>=20);directions=np.sign(summary.tm_delta)
 else:scores=summary.cab_score.to_numpy();directions=np.sign(summary.tm_delta)
 order=np.argsort(-np.asarray(scores),kind='stable');selected=[]
 for j in order:
  if method.startswith('cab') and scores[j]<=0:continue
  # Same redundancy rule for every ranking: presence Jaccard > .9 suppressed.
  if any(np.sum(X[:,j]&X[:,q])/max(1,np.sum(X[:,j]|X[:,q]))>.9 for q in selected):continue
  selected.append(j)
  if len(selected)==k:break
 return selected,np.asarray(directions)

def paired_concordance(df,scores,cols):
 bytask=collections.defaultdict(list);y=df.failure.to_numpy()
 for _,ix in df.groupby(cols).indices.items():
  bad=[i for i in ix if y[i]==1];good=[i for i in ix if y[i]==0]
  if not bad or not good:continue
  a=scores[bad,None]-scores[None,good];value=np.mean((a>0)+.5*(a==0));bytask[df.iloc[ix[0]].task_group].append(value)
 return {t:float(np.mean(v)) for t,v in bytask.items()}
