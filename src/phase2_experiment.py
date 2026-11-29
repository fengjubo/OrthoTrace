from phase2_common import *
from sklearn.metrics import roc_auc_score

def run_one(df,representation,seed,tag='primary'):
 tr,te=split(df,seed);train=df.iloc[tr].reset_index(drop=True);test=df.iloc[te].reset_index(drop=True)
 assert not set(train.task_group)&set(test.task_group)
 pats=candidates(train[representation].tolist());pats=[p for p in pats if tag!='no_terminal' or 'finish' not in p[1]];X=membership(train[representation].tolist(),pats);Z=membership(test[representation].tolist(),pats);a,tm,th=evaluate_patterns(train,X);b,btm,bth=evaluate_patterns(test,Z)
 for s in [a,b]:s.insert(0,'pattern',[' > '.join(p) for family,p in pats]);s.insert(0,'family',[family for family,p in pats])
 a.to_csv(O/f'{tag}_{representation}_{seed}_train_patterns.csv',index=False);b.to_csv(O/f'{tag}_{representation}_{seed}_test_patterns.csv',index=False)
 results=[];pairs=[];sels=[]
 for method in ['support','global_or','adjusted','cab_no_consistency','cab']:
  for k in [5,10,20]:
   ix,dirs=rank_patterns(a,X,method,k);n=len(ix)
   for j in ix:sels.append(dict(tag=tag,representation=representation,seed=seed,method=method,k=k,candidate=j,family=pats[j][0],pattern=' > '.join(pats[j][1]),direction=dirs[j],score=a.iloc[j].cab_score))
   # Internal held-out evidence only; no test re-ranking or replacement.
   if n:
    est=(b.iloc[ix].tm_effective_tasks.to_numpy()>=5)&(b.iloc[ix].th_effective_tasks.to_numpy()>=5)
    consistent=(np.sign(b.iloc[ix].tm_delta.to_numpy())==dirs[ix])&(np.sign(b.iloc[ix].th_delta.to_numpy())==dirs[ix]);robust=(np.abs(b.iloc[ix].tm_delta.to_numpy())>1.96*b.iloc[ix].tm_se.to_numpy())&(np.abs(b.iloc[ix].th_delta.to_numpy())>1.96*b.iloc[ix].th_se.to_numpy())
    risk=Z[:,ix]@dirs[ix]/n
   else:est=np.array([],bool);consistent=est;robust=est;risk=np.zeros(len(test))
   metrics=dict(tag=tag,representation=representation,seed=seed,method=method,k=k,selected=n,candidates=len(pats),estimable_rate=float(np.mean(est)) if n else 0,direction_replication=float(np.sum(est&consistent)/k),robust_replication=float(np.sum(est&consistent&robust)/k),global_auroc=roc_auc_score(test.failure,risk))
   for label,cols in [('task_model',['task_group','model']),('task_harness',['task_group','harness']),('task_model_length',['task_group','model','length_bin']),('task_harness_length',['task_group','harness','length_bin'])]:
    concord=paired_concordance(test,risk,cols);metrics[label+'_concordance']=np.mean(list(concord.values())) if concord else np.nan;metrics[label+'_tasks']=len(concord)
    for task,val in concord.items():pairs.append(dict(tag=tag,representation=representation,seed=seed,method=method,k=k,context=label,task_group=task,concordance=val))
   results.append(metrics)
 pd.DataFrame(sels).to_csv(O/f'{tag}_{representation}_{seed}_selection.csv',index=False)
 pd.DataFrame(dict(session_id=df.session_id,task_group=df.task_group,partition=['train' if i in set(tr) else 'test' for i in range(len(df))])).to_csv(O/f'{tag}_{representation}_{seed}_split.csv',index=False)
 return results,pairs

def main():
 t=time.time();df=load();df['length_bin']=np.floor(np.log2(df.agent_chats.clip(lower=1))).astype(int)
 primary=df[(df.agent_chats>=3)&(df.model!='')].reset_index(drop=True);results=[];pairs=[]
 # Pilot ranking on one split; all configured baselines retained before inspecting outcome.
 for seed in [3101,3102,3103]:
  a,b=run_one(primary,'agent_actions',seed);results+=a;pairs+=b;print('primary',seed,len(primary),round(time.time()-t,1),flush=True)
 for seed in [3101,3102,3103]:
  a,b=run_one(primary,'agent_actions',seed,'no_terminal');results+=a;pairs+=b;print('no_terminal',seed,round(time.time()-t,1),flush=True)
 # Matched observability cohort: both representations on the EXACT same sessions/tasks/split.
 fine=df[(df.agent_calls>=5)&(df.linked_tools/df.agent_calls.clip(lower=1)>=.8)].reset_index(drop=True)
 for rep in ['tool_actions','feedback_actions']:
  for seed in [3101,3102,3103]:
   a,b=run_one(fine,rep,seed,'feedback');results+=a;pairs+=b;print('feedback',rep,seed,len(fine),round(time.time()-t,1),flush=True)
 a,b=run_one(fine,'feedback_id_actions',3101,'feedback');results+=a;pairs+=b;print('ID-only sensitivity',round(time.time()-t,1),flush=True)
 pd.DataFrame(results).to_csv(O/'ranking_evaluation.csv',index=False);pd.DataFrame(pairs).to_csv(O/'paired_concordance_by_task.csv',index=False)
 # Paired task bootstrap differences, no trajectory-level pseudo-replication.
 pp=pd.DataFrame(pairs);unc=[];rng=np.random.default_rng(3101)
 for (tag,rep,seed,k,ctx),g in pp.groupby(['tag','representation','seed','k','context']):
  z=g.pivot(index='task_group',columns='method',values='concordance')
  for baseline in ['support','global_or','adjusted','cab_no_consistency']:
   delta=(z.cab-z[baseline]).to_numpy();bs=np.mean(delta[rng.integers(0,len(delta),size=(500,len(delta)))],axis=1);unc.append(dict(tag=tag,representation=rep,seed=seed,k=k,context=ctx,baseline=baseline,delta=float(np.mean(delta)),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),n_tasks=len(delta)))
 pd.DataFrame(unc).to_csv(O/'ranking_paired_bootstrap.csv',index=False)
 # Matched-cohort incremental value of feedback, paired by held-out task.
 increments=[]
 for seed in [3101,3102,3103]:
  for rep in ['feedback_actions','feedback_id_actions']:
   if rep=='feedback_id_actions' and seed!=3101:continue
   for method in ['global_or','adjusted','cab']:
    for ctx in ['task_model','task_harness','task_model_length','task_harness_length']:
     base=pp[(pp.tag=='feedback')&(pp.representation=='tool_actions')&(pp.seed==seed)&(pp.method==method)&(pp.k==10)&(pp.context==ctx)].set_index('task_group').concordance
     new=pp[(pp.tag=='feedback')&(pp.representation==rep)&(pp.seed==seed)&(pp.method==method)&(pp.k==10)&(pp.context==ctx)].set_index('task_group').concordance
     delta=(new-base).dropna().to_numpy()
     if not len(delta):continue
     bs=delta[rng.integers(0,len(delta),size=(500,len(delta)))].mean(1);increments.append(dict(seed=seed,representation=rep,method=method,context=ctx,delta=float(delta.mean()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),n_tasks=len(delta)))
 pd.DataFrame(increments).to_csv(O/'feedback_increment_bootstrap.csv',index=False)
 (O/'experiment_summary.json').write_text(json.dumps(dict(primary_rows=len(primary),primary_tasks=primary.task_group.nunique(),feedback_rows=len(fine),feedback_tasks=fine.task_group.nunique(),seconds=time.time()-t),indent=2,default=int))
if __name__=='__main__':main()
