"""Synthesize an explicitly exploratory, evidence-indexed real-pattern knowledge base."""
import pathlib,json,collections,hashlib
import numpy as np,pandas as pd
from phase2_common import evaluate_patterns,membership,occurs,ngrams,contrasts
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final';D=R/'data/final'
def positions(p,s,family):
 if family=='ngram':
  for i in range(len(s)-len(p)+1):
   if tuple(s[i:i+len(p)])==p:return list(range(i,i+len(p)))
  return []
 out=[];j=0
 for i,x in enumerate(s):
  if x==p[j]:out.append(i);j+=1
  if j==len(p):return out
 return []
def interpretation(tokens):
 t=set(tokens)
 if 'api_error' in t:return 'API execution footprint. Check provider/harness logging and retry filtering before relating it to task failure; a local API error is not a validated root cause.'
 if 'auth' in t:return 'Authentication-led workflow. Login can be a domain prerequisite; inspect comparable tasks and actual arguments rather than interpreting pooled odds as a harmful action.'
 if 'read' in t and 'search' in t:return 'Retrieval alternation. A plausible pattern of inspecting results and expanding information search; inspect the linked tools and count-only controls before treating this as a successful strategy.'
 if any(x.startswith('code_') for x in t):return 'Code-process footprint. Inspect the actual command, file and test target. Code-like text or exit code zero does not establish that a patch is correct.'
 if 'modify' in t and 'read' in t:return 'State interaction followed by observation. This may be checking a change, but the category sequence does not prove the same entity or requirement was verified.'
 if len(t)==1:return 'Repeated operation category. It can reflect pagination or necessary work across entities; compare arguments and feedback before diagnosing an execution loop.'
 return 'Observed action-category motif. Its meaning depends on tool interface and task context; use the opposite-outcome examples to inspect concrete evidence rather than infer a causal diagnosis.'

def main():
 df=pd.DataFrame(map(json.loads,(D/'traces.jsonl').open()));universe={};trains={};tests={};selected={}
 for seed in [4101,4102,4103]:
  a=pd.read_csv(O/f'mining_ordered_{seed}_train.csv');b=pd.read_csv(O/f'mining_ordered_{seed}_test.csv');trains[seed]={(r.family,r.pattern):r for _,r in a.iterrows()};tests[seed]={(r.family,r.pattern):r for _,r in b.iterrows()};s=pd.read_csv(O/f'mining_ordered_{seed}_selection.csv');selected[seed]=set(zip(s[(s.method=='cab')&(s.k==10)].family,s[(s.method=='cab')&(s.k==10)].pattern))
  for _,r in a.iterrows():universe[(r.family,r.pattern)]=(r.family,tuple(r.pattern.split(' > ')))
 keys=sorted(universe);pats=[universe[k] for k in keys];X=membership(df.fine.tolist(),pats);summary,_,_=evaluate_patterns(df.reset_index(drop=True),X)
 context=[]
 for axis in ['benchmark','model','harness']:
  for label,g in df.groupby(axis):
   ix=g.index.to_numpy();v=contrasts(g.reset_index(drop=True),X[ix],['task_group'])
   if v['n_tasks']<5:continue
   context.append((axis,label,v))
 taskmodel=df.groupby(['task_group','model']).indices;library=[]
 for j,key in enumerate(keys):
  family,text=key;p=pats[j][1];r=summary.iloc[j];replicated=eligible=selectedn=0;splits=[]
  for seed in [4101,4102,4103]:
   if key not in trains[seed]:continue
   a=trains[seed][key];b=tests[seed][key];direction=np.sign(a.tm_delta);valid=min(b.tm_effective_tasks,b.th_effective_tasks)>=5;agree=valid and direction!=0 and np.sign(b.tm_delta)==direction and np.sign(b.th_delta)==direction;eligible+=bool(valid);replicated+=bool(agree);selectedn+=key in selected[seed];splits.append(dict(seed=seed,direction=float(direction),replicated=bool(agree),selected=key in selected[seed],tm_delta=float(b.tm_delta),th_delta=float(b.th_delta),tm_se=float(b.tm_se),th_se=float(b.th_se)))
  examples=[]
  # Contrasting same-task/same-model examples (harness may differ).
  for _,ids in taskmodel.items():
   g=df.iloc[ids];good=g[g.success];bad=g[~g.success]
   if good.empty or bad.empty:continue
   pairs=[(a,b) for a in good.index for b in bad.index if X[a,j]!=X[b,j]]
   if pairs:
    a,b=pairs[0]
    for i in [a,b]:examples.append(dict(session_id=df.iloc[i].session_id,success=bool(df.iloc[i].success),positions=positions(p,df.iloc[i].fine,family),match=bool(X[i,j]),pair_context='same task and model; harness can differ'))
    break
  # Include present examples of both outcomes, to make exceptions inspectable.
  for success in [True,False]:
   ids=np.flatnonzero(X[:,j]&(df.success.to_numpy()==success))
   if len(ids):
    i=int(ids[0])
    if not any(z['session_id']==df.iloc[i].session_id for z in examples):examples.append(dict(session_id=df.iloc[i].session_id,success=success,positions=positions(p,df.iloc[i].fine,family),match=True,pair_context='present example; not an independently matched causal contrast'))
  cx=[dict(axis=axis,group=label,delta=float(v['delta'][j]),se=float(v['se'][j]),tasks=int(v['effective_tasks'][j])) for axis,label,v in context if v['effective_tasks'][j]>=5]
  domains=[z['group'] for z in cx if z['axis']=='benchmark'];status='internally replicated' if replicated>=2 and selectedn>=1 else 'context-sensitive' if r.audit_status in ['reversed','weakened'] else 'exploratory'
  definition=('Contiguous actions: ' if family=='ngram' else 'Ordered actions, gaps allowed: ')+text
  library.append(dict(id=hashlib.sha256((family+'|'+text).encode()).hexdigest()[:12],family=family,pattern=text,tokens=list(p),definition=definition,interpretation=interpretation(p),interpretation_source='deterministic curator template; hypothesis, not semantic gold',global_or=float(r.odds_ratio),global_delta=float(r.pooled_delta),tm_delta=float(r.tm_delta),tm_se=float(r.tm_se),th_delta=float(r.th_delta),th_se=float(r.th_se),effective_tasks=int(min(r.tm_effective_tasks,r.th_effective_tasks)),context_consistency=float(r.context_consistency),domains=domains,status=status,replicated_splits=replicated,eligible_splits=eligible,selected_splits=selectedn,examples=examples,contexts=cx,splits=splits,cab_score=float(r.cab_score),simple_score=float(r.adjusted_score),caveat='Retrospective, internally reanalysed association. Partial controls do not identify a jointly unconfounded causal mechanism.'))
 library.sort(key=lambda z:(-z['selected_splits'],-z['replicated_splits'],-z['cab_score'],z['id']));(O/'pattern_knowledge.json').write_text(json.dumps(library,indent=2));pd.DataFrame([{k:v for k,v in p.items() if k not in ['examples','contexts','splits','tokens']} for p in library]).to_csv(O/'pattern_knowledge.csv',index=False)
 (O/'knowledge_summary.json').write_text(json.dumps(dict(patterns=len(library),internally_replicated=sum(x['status']=='internally replicated' for x in library),note='Post-hoc synthesis; no external confirmation or causal labels.'),indent=2));print('knowledge entries',len(library))
if __name__=='__main__':main()
