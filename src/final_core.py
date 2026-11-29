"""Re-run phase-1 core experiments on identity-harmonized, unchanged action logs."""
import json,pathlib,collections,time,sys
import numpy as np,pandas as pd
import analyze as old
from analyze import *
from prepare import coarse
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'results_final';DATA=ROOT/'data/final'
def canonical():
 phase2={r['session_id']:r for r in map(json.loads,(ROOT/'data/processed_phase2/traces.jsonl').open())};rows=[]
 for r in map(json.loads,(ROOT/'data/processed/traces.jsonl').open()):
  if not r.get('task_id_verified'):continue
  p=phase2[r['session_id']];assert p['task_group']==r['task_group'];r['legacy_model']=r['model'];r['model']=p['model'];r['success']=r['score']==1;r['failure']=int(not r['success']);r['agent_actions']=r['fine'];r['agent_chats']=r['n_spans'];r['length_bin']=int(np.log2(max(1,r['n_spans'])));r.update({k:p[k] for k in ['full_source_file','full_row_group','full_row_in_group']});r['task_excerpt']=p['task_excerpt'];rows.append(r)
 (DATA/'traces.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));return pd.DataFrame(rows)
def main():
 t=time.time();df=canonical();y=df.failure.to_numpy();seq=df.fine.tolist();ng=[ngrams(s) for s in seq]
 df.drop(columns=['fine','coarse','event_steps','repeats','agent_actions']).to_csv(OUT/'trajectory_metadata.csv',index=False)
 for field in ['benchmark','model','harness']:
  df.groupby(field).agg(n=('session_id','size'),tasks=('task_group','nunique'),success_rate=('success','mean'),mean_calls=('n_spans','mean'),median_calls=('n_spans','median')).to_csv(OUT/(field+'_summary.csv'))
 # EDA, transitions and all original 318 pattern strings are re-evaluated.
 pd.Series(collections.Counter(a for s in seq for a in s)).to_csv(OUT/'action_counts.csv')
 trans=[]
 for failure in [0,1]:
  counts=collections.Counter((a,b) for s in df.loc[df.failure==failure,'coarse'] for a,b in zip(s,s[1:]));den=collections.Counter()
  for (a,b),n in counts.items():den[a]+=n
  for (a,b),n in sorted(counts.items()):trans.append(dict(failure=failure,source=a,target=b,count=n,prob=n/den[a]))
 pd.DataFrame(trans).to_csv(OUT/'transitions.csv',index=False)
 tr,te=split(df,2026);df['partition']='train';df.loc[te,'partition']='test';df[['session_id','task_group','partition']].to_csv(OUT/'split_2026.csv',index=False)
 frozen=pd.read_csv(ROOT/'results/patterns_discovery.csv');checks=[];validation=[];generalization=[]
 contexts={name:collections.defaultdict(list) for name in ['task','task_model','task_harness','task_model_length']}
 for i,r in df.iterrows():
  for name,key in [('task',r.task_group),('task_model',(r.task_group,r.model)),('task_harness',(r.task_group,r.harness)),('task_model_length',(r.task_group,r.model,r.length_bin))]:contexts[name][key].append(i)
 for _,r in frozen.iterrows():
  p=tuple(r.pattern.split(' > '));x=np.array([occurs(p,s) if r.family=='subsequence' else p in ng[i] for i,s in enumerate(seq)]);v=dict(family=r.family,pattern=r.pattern,**stats(x[te],y[te]));validation.append(v);c=dict(family=r.family,pattern=r.pattern,pooled_or=stats(x,y)['odds_ratio'])
  for name,strata in contexts.items():o,pval,n=cmh(x,y,strata);c.update({name+'_or':o,name+'_p':pval,name+'_strata':n})
  checks.append(c)
  if r['q']<.05:
   for axis in ['benchmark','model']:
    for label,g in df.iloc[te].groupby(axis):ix=g.index.to_numpy();generalization.append(dict(family=r.family,pattern=r.pattern,axis=axis,group=label,**stats(x[ix],y[ix])))
 v=pd.DataFrame(validation);v['q']=bh(v.p);v.to_csv(OUT/'patterns_holdout.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'patterns_context_controls.csv',index=False);pd.DataFrame(generalization).to_csv(OUT/'pattern_generalization.csv',index=False)
 print('EDA and 318 patterns',round(time.time()-t,1),flush=True)
 metrics=[];preds=[]
 for seed in [2026,2027,2028]:
  tr0,te0=split(df,seed)
  for k in [3,5,10,20]:
   eligible=df.n_spans.to_numpy()>=k;tr=tr0[eligible[tr0]];te=te0[eligible[te0]]
   cond=[('fine',m,False) for m in ['prior','stats','bag','grams','patterns','fusion','meta','meta_grams']]
   if seed==2026:cond += [('coarse','grams',False),('fine','grams',True)]
   for rep,mode,sh in cond:
    m,p=evaluate(df,tr,te,k,rep,mode,seed,sh)
    if m:m['coverage']=len(te)/len(te0);metrics.append(m);preds.append(p.assign(seed=seed,k=k,representation=rep,feature=mode,shuffle=sh))
   print('early',seed,k,round(time.time()-t,1),flush=True)
 pd.DataFrame(metrics).to_csv(OUT/'early_metrics.csv',index=False);pd.concat(preds).to_csv(OUT/'early_predictions.csv',index=False)
 cross=[];tr0,te0=split(df,2026);eligible=df.n_spans.to_numpy()>=5
 for axis in ['benchmark','model']:
  for label in sorted(df[axis].unique()):
   tr=tr0[eligible[tr0]&(df.iloc[tr0][axis].to_numpy()!=label)];te=te0[eligible[te0]&(df.iloc[te0][axis].to_numpy()==label)]
   for mode in ['prior','bag','grams']:
    m,_=evaluate(df,tr,te,5,'fine',mode)
    if m:m.update(axis=axis,heldout=label);cross.append(m)
 pd.DataFrame(cross).to_csv(OUT/'cold_transfer.csv',index=False)
 oldm=pd.read_csv(ROOT/'results/early_metrics.csv');new=pd.DataFrame(metrics);diff=new.merge(oldm,on=['seed','k','representation','feature','shuffle'],suffixes=('_final','_phase1'));diff['auroc_change']=diff.auroc_final-diff.auroc_phase1;diff.to_csv(OUT/'phase1_correction_effect.csv',index=False)
 (OUT/'core_summary.json').write_text(json.dumps(dict(rows=len(df),tasks=df.task_group.nunique(),model_corrections=int(sum(df.model!=df.legacy_model)),success_rate=df.success.mean(),seconds=time.time()-t),indent=2,default=int))
if __name__=='__main__':main()
