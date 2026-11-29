"""Task-cluster uncertainty, paired ablations, and mining support sensitivity."""
from analyze import *
def main():
 df=pd.DataFrame([json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()]);df=df[df.task_id_verified].reset_index(drop=True);tr,te=split(df,2026)
 disc=pd.read_csv(OUT/'patterns_discovery.csv');top=disc.sort_values('q').head(12);g=df.iloc[te];groups=g.groupby('task_group').indices;ids=list(groups);rng=np.random.default_rng(2026);res=[]
 for _,r in top.iterrows():
  p=tuple(r.pattern.split(' > '));x=np.array([occurs(p,s) if r.family=='subsequence' else p in ngrams(s) for s in g.fine]);y=(~g.success).to_numpy();ors=[]
  for _ in range(400):
   ix=np.concatenate([groups[ids[i]] for i in rng.integers(0,len(ids),len(ids))]);ors.append(stats(x[ix],y[ix])['odds_ratio'])
  res.append(dict(pattern=r.pattern,family=r.family,holdout_or=stats(x,y)['odds_ratio'],cluster_ci_low=np.quantile(ors,.025),cluster_ci_high=np.quantile(ors,.975)))
 pd.DataFrame(res).to_csv(OUT/'pattern_cluster_ci.csv',index=False)
 pred=pd.read_csv(OUT/'early_predictions.csv');diff=[]
 for k in [3,5,10,20]:
  def get(rep,mode,sh=False):return pred[(pred.k==k)&(pred.representation==rep)&(pred.feature==mode)&(pred.shuffle==sh)].set_index('session_id')
  for contrast,left,right in [('order_vs_bag',get('fine','grams'),get('fine','bag')),('ordered_vs_shuffled',get('fine','grams'),get('fine','grams',True)),('fine_vs_coarse',get('fine','grams'),get('coarse','grams'))]:
   m=left.join(right[['prob']],rsuffix='_right');groups=m.groupby('task_group').indices;ids=list(groups);y=m.y.to_numpy();a=m.prob.to_numpy();b=m.prob_right.to_numpy();d=[]
   for _ in range(400):
    ix=np.concatenate([groups[ids[i]] for i in rng.integers(0,len(ids),len(ids))])
    if len(np.unique(y[ix]))==2:d.append(roc_auc_score(y[ix],a[ix])-roc_auc_score(y[ix],b[ix]))
   diff.append(dict(k=k,contrast=contrast,delta_auroc=roc_auc_score(y,a)-roc_auc_score(y,b),ci_low=np.quantile(d,.025),ci_high=np.quantile(d,.975)))
 pd.DataFrame(diff).to_csv(OUT/'ablation_cluster_ci.csv',index=False)
 sensitivity=[];trainseq=df.iloc[tr].fine.tolist()
 for support in [.02,.05,.1]:
  mined=prefixspan(trainseq,support,3);sensitivity.append(dict(min_support=support,patterns=len(mined),top12_subsequence_retained=sum(tuple(r.pattern.split(' > ')) in mined for _,r in top[top.family=='subsequence'].iterrows())))
 pd.DataFrame(sensitivity).to_csv(OUT/'support_sensitivity.csv',index=False)
 print('cluster bootstrap and support checks complete')
if __name__=='__main__':main()
