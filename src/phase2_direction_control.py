"""Separate contextual sign calibration from actual ranking quality."""
from phase2_common import *
def main():
 df=load();out=[];allpairs=[];order_tests=[]
 for tag in ['primary','no_terminal']:
  for seed in [3101,3102,3103]:
   prefix=f'{tag}_agent_actions_{seed}';a=pd.read_csv(O/(prefix+'_train_patterns.csv'));b=pd.read_csv(O/(prefix+'_test_patterns.csv'));sel=pd.read_csv(O/(prefix+'_selection.csv'));spl=pd.read_csv(O/(prefix+'_split.csv'));test=df[df.session_id.isin(spl.loc[spl.partition=='test','session_id'])].reset_index(drop=True);test['length_bin']=np.floor(np.log2(test.agent_chats.clip(lower=1))).astype(int)
   pats=[(r.family,tuple(r.pattern.split(' > '))) for _,r in a.iterrows()];Z=membership(test.agent_actions.tolist(),pats);dirs=np.sign(a.tm_delta.to_numpy())
   if tag=='no_terminal':
    for method in ['cab','adjusted']:
     sub=sel[(sel.method==method)&(sel.k==10)];ix=sub.candidate.astype(int).to_numpy();counts=[collections.Counter(seq) for seq in test.agent_actions];bag=np.array([[not (collections.Counter(pats[j][1])-c) for j in ix] for c in counts],dtype=float);ordered=Z[:,ix]@dirs[ix]/max(1,len(ix));unordered=bag@dirs[ix]/max(1,len(ix))
     for label,cols in [('task_model',['task_group','model']),('task_harness',['task_group','harness'])]:
      aa=paired_concordance(test,ordered,cols);bb=paired_concordance(test,unordered,cols);delta=np.array([aa[t]-bb[t] for t in sorted(aa)]);rng=np.random.default_rng(seed);bs=delta[rng.integers(0,len(delta),size=(500,len(delta)))].mean(1);order_tests.append(dict(seed=seed,method=method,context=label,ordered=np.mean(list(aa.values())),unordered=np.mean(list(bb.values())),delta=delta.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
   for method in ['support','global_or']:
    for k in [5,10,20]:
     sub=sel[(sel.method==method)&(sel.k==k)];ix=sub.candidate.astype(int).to_numpy();n=len(ix);risk=Z[:,ix]@dirs[ix]/max(1,n);est=(b.iloc[ix].tm_effective_tasks>=5)&(b.iloc[ix].th_effective_tasks>=5);agree=(np.sign(b.iloc[ix].tm_delta.to_numpy())==dirs[ix])&(np.sign(b.iloc[ix].th_delta.to_numpy())==dirs[ix]);robust=(abs(b.iloc[ix].tm_delta)>1.96*b.iloc[ix].tm_se)&(abs(b.iloc[ix].th_delta)>1.96*b.iloc[ix].th_se)
     r=dict(tag=tag,representation='agent_actions',seed=seed,method=method+'_ctxdir',k=k,selected=n,direction_replication=float(np.sum(est&agree)/k),robust_replication=float(np.sum(est&agree&robust)/k))
     for label,cols in [('task_model',['task_group','model']),('task_harness',['task_group','harness']),('task_model_length',['task_group','model','length_bin']),('task_harness_length',['task_group','harness','length_bin'])]:
      z=paired_concordance(test,risk,cols);r[label+'_concordance']=np.mean(list(z.values()))
      for task,val in z.items():allpairs.append(dict(tag=tag,seed=seed,method=r['method'],k=k,context=label,task_group=task,concordance=val))
     out.append(r)
 pd.DataFrame(order_tests).to_csv(O/'order_constraint_ablation.csv',index=False)
 pd.DataFrame(out).to_csv(O/'common_direction_evaluation.csv',index=False);pairs=pd.DataFrame(allpairs);base=pd.read_csv(O/'paired_concordance_by_task.csv');base=base[(base.tag.isin(['primary','no_terminal']))&(base.method=='cab')];p=pd.concat([pairs,base],ignore_index=True);unc=[];rng=np.random.default_rng(3101)
 for (tag,seed,k,ctx),g in p.groupby(['tag','seed','k','context']):
  z=g.pivot(index='task_group',columns='method',values='concordance')
  for m in ['support_ctxdir','global_or_ctxdir']:
   delta=(z.cab-z[m]).to_numpy();bs=delta[rng.integers(0,len(delta),size=(500,len(delta)))].mean(1);unc.append(dict(tag=tag,seed=seed,k=k,context=ctx,baseline=m,delta=delta.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
 pd.DataFrame(unc).to_csv(O/'common_direction_bootstrap.csv',index=False)
 print('common direction controls complete')
if __name__=='__main__':main()
