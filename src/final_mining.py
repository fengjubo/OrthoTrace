"""Final fair ranking comparisons; common TM directions, no terminal candidates."""
import json,pathlib,time,itertools,collections
import numpy as np,pandas as pd
from phase2_common import contrasts,evaluate_patterns,candidates,membership,paired_concordance,split
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final';D=R/'data/final'
METHODS=['support','global_or','task_only','dual_adjusted','cab_lite','no_consistency','cab']
def rank(a,X,method,k):
 if method=='support':score=a.support_rate.to_numpy()
 elif method=='global_or':score=np.abs(np.log(a.odds_ratio.to_numpy()))
 elif method=='task_only':score=abs(a.task_delta.to_numpy())
 elif method=='dual_adjusted':score=a.adjusted_score.to_numpy()
 elif method=='cab_lite':score=a.adjusted_score.to_numpy()*((a.tm_effective_tasks>=20)&(a.th_effective_tasks>=20)).to_numpy()
 elif method=='no_consistency':score=a.uncertainty_lower.to_numpy()*((a.tm_delta*a.th_delta>0)&(a.tm_effective_tasks>=20)&(a.th_effective_tasks>=20)).to_numpy()
 else:score=a.cab_score.to_numpy()
 chosen=[]
 for j in np.argsort(-score,kind='stable'):
  if method in ['cab','cab_lite','no_consistency'] and score[j]<=0:continue
  if any(np.sum(X[:,j]&X[:,q])/max(1,np.sum(X[:,j]|X[:,q]))>.9 for q in chosen):continue
  chosen.append(int(j))
  if len(chosen)==k:break
 return chosen,np.sign(a.tm_delta.to_numpy())
def unordered_candidates(seqs):
 alphabet=sorted({a for s in seqs for a in s if a!='finish'});counts=np.array([[s.count(a) for a in alphabet] for s in seqs]);pats=[];cols=[];seen=set()
 for n in [3,2,1]:
  for p in itertools.combinations_with_replacement(range(len(alphabet)),n):
   req=collections.Counter(p);x=np.all(np.array([counts[:,j]>=num for j,num in req.items()]),axis=0)
   if x.sum()<max(10,np.ceil(.05*len(seqs))):continue
   key=np.packbits(x).tobytes()
   if key in seen:continue
   seen.add(key);pats.append(('unordered',tuple(alphabet[j] for j in p)));cols.append(x)
 return pats,np.array(cols,dtype=bool).T
def unordered_membership(seqs,pats):
 cs=[collections.Counter(s) for s in seqs];return np.array([[not (collections.Counter(p)-c) for _,p in pats] for c in cs],bool)
def run(df,seed,rep='ordered',terminal=False):
 tr,te=split(df,seed);train=df.iloc[tr].reset_index(drop=True);test=df.iloc[te].reset_index(drop=True);A=train.agent_actions.tolist();B=test.agent_actions.tolist()
 if rep=='ordered':
  pats=candidates(A);pats=[p for p in pats if terminal or 'finish' not in p[1]];X=membership(A,pats);Z=membership(B,pats)
 else:pats,X=unordered_candidates(A);Z=unordered_membership(B,pats)
 a,_,_=evaluate_patterns(train,X);b,_,_=evaluate_patterns(test,Z)
 for s in [a,b]:s.insert(0,'pattern',[' > '.join(p) for _,p in pats]);s.insert(0,'family',[f for f,p in pats])
 tag='terminal' if terminal else rep;prefix=f'mining_{tag}_{seed}';a.to_csv(O/(prefix+'_train.csv'),index=False);b.to_csv(O/(prefix+'_test.csv'),index=False);pd.DataFrame(dict(session_id=df.session_id,task_group=df.task_group,partition=np.where(np.isin(np.arange(len(df)),tr),'train','test'))).to_csv(O/(prefix+'_split.csv'),index=False)
 results=[];pairrows=[];sels=[]
 for method in METHODS if rep=='ordered' else ['task_only','dual_adjusted','cab_lite','cab']:
  for k in [5,10,20]:
   ix,dirs=rank(a,X,method,k);n=len(ix);est=(b.iloc[ix].tm_effective_tasks.to_numpy()>=5)&(b.iloc[ix].th_effective_tasks.to_numpy()>=5);agree=(np.sign(b.iloc[ix].tm_delta.to_numpy())==dirs[ix])&(np.sign(b.iloc[ix].th_delta.to_numpy())==dirs[ix]);strong=(abs(b.iloc[ix].tm_delta.to_numpy())>1.96*b.iloc[ix].tm_se.to_numpy())&(abs(b.iloc[ix].th_delta.to_numpy())>1.96*b.iloc[ix].th_se.to_numpy());risk=Z[:,ix]@dirs[ix]/max(1,n)
   row=dict(representation=tag,seed=seed,method=method,k=k,candidates=len(pats),selected=n,replication=float(np.sum(est&agree)/k),strong_replication=float(np.sum(est&agree&strong)/k),estimable=int(sum(est)),mean_consistency=float(a.iloc[ix].context_consistency.mean()) if n else 0)
   for context,cols in [('task_model',['task_group','model']),('task_harness',['task_group','harness']),('task_model_length',['task_group','model','length_bin']),('task_harness_length',['task_group','harness','length_bin'])]:
    vals=paired_concordance(test,risk,cols);row[context]=np.mean(list(vals.values())) if vals else np.nan;row[context+'_tasks']=len(vals)
    pairrows.extend(dict(representation=tag,seed=seed,method=method,k=k,context=context,task_group=t,concordance=v) for t,v in vals.items())
   results.append(row)
   sels.extend(dict(representation=tag,seed=seed,method=method,k=k,candidate=j,family=pats[j][0],pattern=' > '.join(pats[j][1]),direction=dirs[j]) for j in ix)
 pd.DataFrame(sels).to_csv(O/(prefix+'_selection.csv'),index=False);return results,pairrows

def main():
 t=time.time();df=pd.DataFrame(map(json.loads,(D/'traces.jsonl').open()));df=df[df.n_spans>=3].reset_index(drop=True);results=[];pairs=[]
 for seed in [4101,4102,4103]:
  for rep in ['ordered','unordered']:
   a,b=run(df,seed,rep);results+=a;pairs+=b;print(rep,seed,round(time.time()-t,1),flush=True)
 a,b=run(df,4101,'ordered',True);results+=a;pairs+=b
 e=pd.DataFrame(results);pp=pd.DataFrame(pairs);e.to_csv(O/'mining_metrics.csv',index=False);pp.to_csv(O/'mining_pair_scores.csv',index=False)
 rng=np.random.default_rng(4101);cis=[]
 for (rep,seed,k,ctx),g in pp[pp.representation=='ordered'].groupby(['representation','seed','k','context']):
  z=g.pivot(index='task_group',columns='method',values='concordance')
  for method,base in [('cab','global_or'),('cab','task_only'),('cab','dual_adjusted'),('cab','cab_lite'),('cab_lite','task_only'),('cab_lite','global_or')]:
   v=(z[method]-z[base]).dropna().to_numpy();bs=v[rng.integers(0,len(v),size=(1000,len(v)))].mean(1);cis.append(dict(seed=seed,k=k,context=ctx,method=method,baseline=base,delta=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),tasks=len(v)))
 pd.DataFrame(cis).to_csv(O/'mining_paired_bootstrap.csv',index=False)
 repcis=[]
 for (seed,k,method,ctx),g in pp[pp.representation.isin(['ordered','unordered'])].groupby(['seed','k','method','context']):
  if set(g.representation)!= {'ordered','unordered'}:continue
  z=g.pivot(index='task_group',columns='representation',values='concordance');v=(z.ordered-z.unordered).dropna().to_numpy();bs=v[rng.integers(0,len(v),size=(1000,len(v)))].mean(1);repcis.append(dict(seed=seed,k=k,method=method,context=ctx,delta=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
 pd.DataFrame(repcis).to_csv(O/'ordered_vs_refit_unordered.csv',index=False)
 (O/'mining_summary.json').write_text(json.dumps(dict(rows=len(df),tasks=df.task_group.nunique(),seconds=time.time()-t),indent=2,default=int))
if __name__=='__main__':main()
