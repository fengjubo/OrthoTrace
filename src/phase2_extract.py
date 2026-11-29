"""Full-corpus, role-aware tool/feedback evidence extraction; no outcome-based parsing."""
import sys,json,pathlib,collections,hashlib,re,argparse,time
import pyarrow.parquet as pq
from prepare import classify,coarse,decode,parts
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_phase2';D=R/'data/processed_phase2'
ATTR=['gen_ai.operation.name','gen_ai.request.model','gen_ai.output.messages','gen_ai.tool.name','gen_ai.tool.call.id','gen_ai.tool.call.arguments','gen_ai.tool.call.result','error.type','exgentic.actor.role','exgentic.tool.call.id_original','exgentic.tool.result_source','exgentic.tool.result_unrecoverable','exgentic.validation.valid','exgentic.validation.args_valid','exgentic.session.task_id','exgentic.session.task','gen_ai.agent.name']
def canonical(x):return (x or '').split('/')[-1]
def namecanon(x):return (x or '').split('mcp__environment__')[-1].removeprefix('functions.')
def obj(x):
 try:return json.loads(x) if isinstance(x,str) else x
 except (ValueError,TypeError):return None
def callkey(c):return c['span_id']+':'+str(c['mi'])+':'+str(c['pi'])
def cleanargs(a):return {k:v for k,v in a.items() if k.lower() not in ['access_token','token','password','authorization','api_key']} if isinstance(a,dict) else a
def sig(n,a):return namecanon(n)+'|'+json.dumps(a,sort_keys=True,default=str)
def feedback(x):
 """Only explicit JSON flags and numeric exit codes; never keyword search in prose."""
 errors=[];codes=[];ok=[]
 def walk(v,path='',depth=0):
  if depth>10:return
  if isinstance(v,str):
   q=obj(v)
   if isinstance(q,(dict,list)):walk(q,path,depth+1)
  elif isinstance(v,list):
   for i,z in enumerate(v):walk(z,path+f'[{i}]',depth+1)
  elif isinstance(v,dict):
   # Data records may contain "error" fields; retain exact evidence and avoid broad validity flags.
   for k,z in v.items():
    pp=path+'.'+k
    if k in ['isError','is_error'] and z is True:errors.append(pp)
    if k in ['returncode','exit_code'] and isinstance(z,(int,float)):
     codes.append(z)
     if z!=0:errors.append(pp+'='+str(z))
     else:ok.append(pp)
    if k=='validation' and isinstance(z,dict) and z.get('valid') is False:errors.append(pp+'.valid=false')
    if k=='error' and z not in [None,False,'',0,[],{}] and isinstance(z,(str,dict)):errors.append(pp)
    walk(z,pp,depth+1)
 walk(obj(x))
 return ('error' if errors else 'ok' if ok else 'observed' if x is not None else 'missing'),errors[:12],codes

def main(pilot=False):
 t=time.time();old={x['session_id']:x for x in map(json.loads,(R/'data/processed/traces.jsonl').open())};taskmap=json.loads((R/'data/processed/task_map.json').read_text());rows=[];counts=collections.Counter();toolout=(D/('pilot_tools.jsonl' if pilot else 'tools.jsonl')).open('w');selected=None
 if pilot:
  import pandas as pd
  df=pd.DataFrame(old.values());selected=set(df.groupby(['benchmark','harness','model'],group_keys=False).head(1).session_id)
 for f in sorted((R/'data/raw_full').glob('*.parquet')):
  pf=pq.ParquetFile(f);cols=['session_id','benchmark','harness','models','config_path','score','success','run_id','spans.list.element.span_id','spans.list.element.parent_span_id','spans.list.element.name','spans.list.element.start_time','spans.list.element.end_time','spans.list.element.status']+['spans.list.element.attributes.'+k for k in ATTR]
  for rg in range(pf.num_row_groups):
   meta=pf.read_row_group(rg,columns=['session_id']).column(0).to_pylist()
   if pilot and not any(s in selected for s in meta):continue
   for ri,r in enumerate(pf.read_row_group(rg,columns=cols).to_pylist()):
    sid=r['session_id']
    if sid not in old or not old[sid]['task_id_verified'] or (pilot and sid not in selected):continue
    spans=r['spans'];root=next((s for s in spans if (s.get('attributes') or {}).get('gen_ai.operation.name')=='invoke_agent' and not s.get('parent_span_id')),None)
    root=root or next((s for s in spans if (s.get('attributes') or {}).get('gen_ai.operation.name')=='invoke_agent'),None)
    rm=canonical((root or {}).get('attributes',{}).get('gen_ai.request.model'))
    if not rm:
     rm=next((canonical(s['attributes'].get('gen_ai.request.model')) for s in spans if s['attributes'].get('gen_ai.operation.name')=='invoke_agent' and s['attributes'].get('gen_ai.request.model')),'')
    chats=[];calls=[];badroles=collections.Counter();models=collections.Counter();fulltask=None
    for si,s in enumerate(spans):
     a=s.get('attributes') or {};fulltask=fulltask or a.get('exgentic.session.task')
     if a.get('gen_ai.operation.name')!='chat':continue
     msgs=decode(a.get('gen_ai.output.messages'));roles={m.get('role') for m in msgs} if isinstance(msgs,list) else set();model=canonical(a.get('gen_ai.request.model'));actor=a.get('exgentic.actor.role');models[(model,','.join(sorted(str(z) for z in roles)))]+=1
     own=actor not in ['judge','user_simulator'] and ('assistant' in roles) and (not model or not rm or model==rm)
     if not own:
      for role in roles:badroles[role]+=1
      continue
     chats.append((si,s));step=len(chats)
     for mi,pi,p in parts(msgs):
      if p.get('type')=='tool_call':calls.append(dict(id=p.get('id'),name=p.get('name',''),arguments=p.get('arguments'),span_id=s['span_id'],span_index=si,step=step,mi=mi,pi=pi))
    if not rm:counts['missing_root_model']+=1
    # Link by exact IDs first; signature fallback is reported separately, never silently upgraded.
    idmap=collections.defaultdict(list);sigmap=collections.defaultdict(list)
    for c in calls:
     if c['id']:idmap[c['id']].append(c)
     sigmap[sig(c['name'],c['arguments'])].append(c)
    used=set();tools=[];prevbyname={};last=None;lastmod=None
    for si,s in enumerate(spans):
     a=s.get('attributes') or {}
     if a.get('gen_ai.operation.name')!='execute_tool':continue
     n=a.get('gen_ai.tool.name') or s.get('name','').removeprefix('execute_tool ')
     if n=='initial_observation':continue
     args=obj(a.get('gen_ai.tool.call.arguments'));tid=a.get('gen_ai.tool.call.id');orig=a.get('exgentic.tool.call.id_original');cand=[];link='unmatched'
     for k in [tid,orig]:
      if k and len(idmap[k])==1 and callkey(idmap[k][0]) not in used:cand=idmap[k];link='id';break
     if not cand:
      cc=[c for c in sigmap.get(sig(n,args),[]) if callkey(c) not in used]
      if len(cc)==1:cand=cc;link='signature_unique'
     call=cand[0] if cand else None
     if call:used.add(callkey(call))
     state,evidence,codes=feedback(a.get('gen_ai.tool.call.result'))
     if a.get('exgentic.validation.valid') in ['false',False] or a.get('exgentic.validation.args_valid') in ['false',False]:state='error';evidence.append('span.validation=false')
     if a.get('error.type') or (s.get('status') or {}).get('code')==2:state='error';evidence.append('span.error')
     act=classify(n,args);norm=namecanon(n);prev=prevbyname.get(norm);repeated=bool(prev and cleanargs(prev['arguments'])==cleanargs(args));adjust=bool(prev and cleanargs(prev['arguments'])!=cleanargs(args));recovery=bool(prev and prev['feedback']=='error' and state!='error' and a.get('gen_ai.tool.call.result') is not None)
     e=dict(session_id=sid,tool_index=len(tools),span_id=s['span_id'],span_index=si,name=n,action=act,arguments=args,argument_hash=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest(),feedback=state,error_evidence=evidence,returncodes=codes,result_excerpt=str(a.get('gen_ai.tool.call.result'))[:1800],result_present=a.get('gen_ai.tool.call.result') is not None,result_source=a.get('exgentic.tool.result_source'),result_unrecoverable=a.get('exgentic.tool.result_unrecoverable'),link=link,matched_call_key=callkey(call) if call else None,call_id=tid,chat_span_id=call['span_id'] if call else None,chat_step=call['step'] if call else None,repeated=repeated,adjusted=adjust,recovery_observed=recovery,source_file=f.name,row_group=rg,row_in_group=ri,previous_same_tool=prev['tool_index'] if prev else None)
     # Tool result existence alone is not proof of successful recovery.
     e['recovery_explicit_ok']=bool(prev and prev['feedback']=='error' and state=='ok')
     e['read_after_modify']=bool(lastmod and act in ['read','search'] and '__' in norm and norm.split('__')[0]==namecanon(lastmod['name']).split('__')[0])
     if call and act=='modify':lastmod=e
     if call:prevbyname[norm]=e
     last=e;tools.append(e);toolout.write(json.dumps(e)+'\n')
    linked=[e for e in tools if e['link']!='unmatched'];strictlinked=[e for e in tools if e['link']=='id'];linkmap={e['chat_span_id']:[] for e in linked}
    for e in linked:linkmap[e['chat_span_id']].append(e)
    seq=[];fseq=[];idseq=[]
    for c in calls:
     act=classify(c['name'],c['arguments']);seq.append(act)
     candidates=[e for e in linkmap.get(c['span_id'],[]) if e['matched_call_key']==callkey(c)]
     e=candidates[0] if len(candidates)==1 else None
     tags=[]
     if e:
      if e['feedback']=='error':tags.append('ERROR')
      if e['repeated']:tags.append('SAME')
      if e['adjusted']:tags.append('CHANGED')
      if e['recovery_explicit_ok']:tags.append('EXIT0_RECOVERY')
      if e['read_after_modify']:tags.append('READ_AFTER_MODIFY')
     # One symbol per actual call: no fictitious ordering among same-call flags.
     fseq.append(act+(':'+':'.join(tags) if tags else ''))
     idseq.append(act+(':'+':'.join(tags) if tags and e['link']=='id' else ''))
    # Include no-tool assistant turns for actor-corrected actions, independently of tool-span coverage.
    chatseq=[]
    for si,s in chats:
     cs=[c for c in calls if c['span_id']==s['span_id']]
     if cs:chatseq.extend(classify(c['name'],c['arguments']) for c in cs)
     else:
      at=s['attributes'];text=at.get('gen_ai.output.messages') or '';chatseq.append('code_text' if re.search(r'"code"\s*:|```python|Calling tools:',text) else 'text')
    oldrow=old[sid];rec={k:oldrow[k] for k in ['session_id','task_group','benchmark','harness','score','success','run_id','model','fine','n_spans']};rec['legacy_model']=rec.pop('model');rec.update(model=rm,model_from_config=r['config_path'].split('/')[-2],model_mismatch=rm!=oldrow['model'],full_source_file=f.name,full_row_group=rg,full_row_in_group=ri,agent_chats=len(chats),agent_calls=len(calls),tools=len(tools),linked_tools=len(linked),id_linked_tools=len(strictlinked),unmatched_calls=len(calls)-len(used),foreign_roles=dict(badroles),task_excerpt=str(fulltask)[:1500],agent_actions=chatseq,tool_actions=seq,feedback_actions=fseq,feedback_id_actions=idseq,tool_feature_counts=dict(collections.Counter(token for e in linked for token,yes in [('tool_error',e['feedback']=='error'),('same_args',e['repeated']),('changed_args',e['adjusted']),('explicit_recovery',e['recovery_explicit_ok']),('read_after_modify',e['read_after_modify'])] if yes)),chat_model_roles={str(k):v for k,v in models.items()})
    rows.append(rec)
  print(f.name,len(rows),round(time.time()-t,1),flush=True)
 toolout.close();(D/('pilot_traces.jsonl' if pilot else 'traces.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows));(O/('pilot_extraction.json' if pilot else 'extraction.json')).write_text(json.dumps(dict(rows=len(rows),seconds=time.time()-t,counts=counts),indent=2))
if __name__=='__main__':main('--pilot' in sys.argv)
