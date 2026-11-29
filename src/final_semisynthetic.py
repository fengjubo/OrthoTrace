"""Explicitly semi-synthetic ranking stress test, never mixed with real outcomes."""
import json,pathlib,hashlib,time,sys
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from phase2_common import evaluate_patterns,membership,split
from final_mining import rank
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final';D=R/'data/final'
def generate(real,rep,strength,regime):
 rng=np.random.default_rng(61000+rep);df=real[['session_id','task_group','benchmark','model','harness']].copy();roles=np.array(['direct']*4+['context_only']*4+['noise']*4);rng.shuffle(roles)
 task={t:rng.normal() for t in sorted(df.task_group.unique())};model={m:rng.normal() for m in sorted(df.model.unique())};harness={h:rng.normal() for h in sorted(df.harness.unique())};inter={(m,h):rng.normal() for m in sorted(model) for h in sorted(harness)}
 z=np.array([task[t] if regime=='task' else .3*task[t]+model[m]+harness[h]+.6*inter[m,h] for t,m,h in zip(df.task_group,df.model,df.harness)]);z=(z-z.mean())/z.std();offset=brentq(lambda b:expit(b+strength*z).mean()-.3,-30,30);prob=expit(offset+strength*z);u=rng.random((len(df),12));X=np.column_stack([u[:,j]<(prob if roles[j]=='context_only' else .3) for j in range(12)])
 beta=np.zeros(12);beta[np.flatnonzero(roles=='direct')]=[1.1,-1.1,1.1,-1.1];logits=strength*z+X@beta;df['failure']=(rng.random(len(df))<expit(logits)).astype(int);df['success']=~df.failure.astype(bool)
 pats=[('subsequence',(f'probe{j}a',f'probe{j}b')) for j in range(12)];seqs=[]
 for i,bg in enumerate(real.fine):
  s=list(bg[:12])
  for j in np.flatnonzero(X[i]):pos=int(rng.integers(0,len(s)+1));s[pos:pos]=list(pats[j][1])
  seqs.append(s)
 # Ground-truth roles are inaccessible to the rankers. Verify injection by actual matching.
 observed=membership(seqs,pats);assert np.array_equal(observed,X)
 # Oracle reference conditions on the known generative context, marginalizing 4 true exposures.
 import itertools
 mu=np.zeros(len(df))
 for values in itertools.product([0,1],repeat=4):
  v=np.array(values);weight=.3**v.sum()*.7**(4-v.sum());mu+=weight*expit(strength*z+v@beta[roles=='direct'])
 prop=np.column_stack([prob if roles[j]=='context_only' else np.full(len(df),.3) for j in range(12)])
 return df,X,pats,roles,beta,seqs,mu,prop

def main():
 t=time.time();real=pd.DataFrame(map(json.loads,(D/'traces.jsonl').open()));pilot='--pilot' in sys.argv;reps=2 if pilot else 10;out=[];records=[]
 for regime in ['task','joint']:
  for strength in [0,1.5,3]:
   for rep in range(reps):
    df,X,pats,roles,beta,seqs,mu,prop=generate(real,rep,strength,regime);tr,te=split(df,6100+rep);train=df.iloc[tr].reset_index(drop=True);test=df.iloc[te].reset_index(drop=True);a,_,_=evaluate_patterns(train,X[tr]);b,_,_=evaluate_patterns(test,X[te]);eligible=(X[tr].mean(0)>=.05);assert eligible.all()
    for method in ['support','global_or','task_only','dual_adjusted','cab_lite','no_consistency','cab']:
     ix,dirs=rank(a,X[tr],method,4);direct=np.array([roles[j]=='direct' for j in ix]);pseudo=np.array([roles[j]=='context_only' for j in ix]);replicated=(np.sign(b.iloc[ix].tm_delta.to_numpy())==dirs[ix])&(np.sign(b.iloc[ix].th_delta.to_numpy())==dirs[ix]);out.append(dict(regime=regime,strength=strength,rep=rep,method=method,selected=len(ix),precision_at4=float(sum(direct)/4),false_context_at4=float(sum(pseudo)/4),yield_rate=len(ix)/4,direct_correct_sign_at4=float(sum(roles[j]=='direct' and np.sign(beta[j])==dirs[j] for j in ix)/4),heldout_direction=float(np.sum(replicated)/4)))
    residual=(X[tr]-prop[tr])*(df.failure.to_numpy()[tr,None]-mu[tr,None]);oracle=residual.mean(0);ix=np.argsort(-abs(oracle))[:4];out.append(dict(regime=regime,strength=strength,rep=rep,method='oracle_context_reference',selected=4,precision_at4=float(sum(roles[j]=='direct' for j in ix)/4),false_context_at4=float(sum(roles[j]=='context_only' for j in ix)/4),yield_rate=1,direct_correct_sign_at4=float(sum(roles[j]=='direct' and np.sign(beta[j])==np.sign(oracle[j]) for j in ix)/4),heldout_direction=np.nan))
    records.append(dict(regime=regime,strength=strength,rep=rep,source_rows=len(df),failure_rate=float(df.failure.mean()),exposures=X.mean(0).tolist(),roles=roles.tolist(),beta=beta.tolist(),sequence_sha256=hashlib.sha256(json.dumps(seqs,separators=(',',':')).encode()).hexdigest()))
    if rep==0 and strength==3 and regime=='joint':
     (O/'semisynthetic_examples.json').write_text(json.dumps([dict(synthetic=True,parent_task=df.iloc[i].task_group,sequence=seqs[i],synthetic_failure=int(df.iloc[i].failure),note='Synthetic outcome, not an observed agent result') for i in range(30)],indent=2))
   print(regime,strength,round(time.time()-t,1),flush=True)
 prefix='semisynthetic_pilot' if pilot else 'semisynthetic';pd.DataFrame(out).to_csv(O/(prefix+'.csv'),index=False);(O/(prefix+'_dgp.json')).write_text(json.dumps(dict(synthetic=True,scope='ranking over the same 12 known injected candidate definitions; not end-to-end discovery',equal_marginal_target=.3,roles='4 direct logit, 4 context-only, 4 independent noise',context='real task-model-harness graph; no original outcome labels used',runs=records,seconds=time.time()-t),indent=2))
if __name__=='__main__':main()
