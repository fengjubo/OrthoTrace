from phase2_common import *
import re

def main():
 df=load();eligible=[]
 for key,g in df.groupby(['task_group','harness']):
  good=g[g.success & g.tool_feature_counts.map(lambda x:x.get('explicit_recovery',0)>0)];bad=g[~g.success & g.tool_feature_counts.map(lambda x:x.get('tool_error',0)>0)]
  for _,a in good.iterrows():
   for _,b in bad.iterrows():
    priority=(a.benchmark=='swebench')*100+min(b.tool_feature_counts.get('tool_error',0),10)-abs(a.agent_calls-b.agent_calls)/20
    eligible.append((priority,a.session_id,b.session_id))
 choices=sorted(eligible,reverse=True)[:20];wanted={x for _,a,b in choices for x in [a,b]};tools=collections.defaultdict(list)
 for ln in (D/'tools.jsonl').open():
  e=json.loads(ln)
  if e['session_id'] in wanted and e['link']!='unmatched':tools[e['session_id']].append(e)
 cases=[]
 for priority,sid1,sid0 in choices:
  success=df[df.session_id==sid1].iloc[0];failure=df[df.session_id==sid0].iloc[0];good=tools[sid1];bad=tools[sid0];rec=[e for e in good if e['recovery_explicit_ok'] and e['link']=='id']
  if not rec:continue
  r=rec[0];prior=next((e for e in good if e['tool_index']==r['previous_same_tool']),None)
  if not prior:continue
  scripts=lambda e:set(re.findall(r'[A-Za-z0-9_./-]+\.(?:py|sh|js)',str(e['arguments'])))
  shared=scripts(prior)&scripts(r)
  if not shared:continue
  baderr=[e for e in bad if e['feedback']=='error' and e['link']=='id']
  if not baderr:continue
  meta=lambda z:{k:z[k] for k in ['session_id','task_group','model','harness','benchmark','score','full_source_file','full_row_group','full_row_in_group','task_excerpt']}
  cases.append(dict(shared_script_files=sorted(shared),success=meta(success),failure=meta(failure),success_error=prior,success_retry=r,failure_errors=baderr[:3],success_timeline=[{k:e[k] for k in ['tool_index','action','feedback','repeated','adjusted','span_id','chat_step','link']} for e in good],failure_timeline=[{k:e[k] for k in ['tool_index','action','feedback','repeated','adjusted','span_id','chat_step','link']} for e in bad]))
  if len(cases)==3:break
 (O/'evidence_cases.json').write_text(json.dumps(cases,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
 # Training-only pattern library -> held-out-task contrastive evidence index.
 sel=pd.read_csv(O/'no_terminal_agent_actions_3101_selection.csv');sel=sel[(sel.method=='cab')&(sel.k==10)];spl=pd.read_csv(O/'no_terminal_agent_actions_3101_split.csv');test=df[df.session_id.isin(spl.loc[spl.partition=='test','session_id'])];hits=[]
 for _,p in sel.iterrows():
  pat=tuple(p.pattern.split(' > '))
  matched=test[test.agent_actions.map(lambda seq:pat in ngrams(seq) if p.family=='ngram' else occurs(pat,seq))]
  for _,z in matched.head(20).iterrows():hits.append(dict(pattern=p.pattern,family=p.family,direction=p.direction,session_id=z.session_id,task_group=z.task_group,success=z.success,model=z.model,harness=z.harness,source_file=z.full_source_file,row_group=z.full_row_group,row_in_group=z.full_row_in_group))
 pd.DataFrame(hits).to_csv(O/'heldout_pattern_evidence_index.csv',index=False)
 print('cases',len(cases),'index hits',len(hits))
if __name__=='__main__':main()
