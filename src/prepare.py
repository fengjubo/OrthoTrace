"""Streaming OTel adapter. No labels are consulted by behavior mapping."""
import pathlib,json,re,hashlib,collections,time,argparse
import pyarrow.parquet as pq
ROOT=pathlib.Path(__file__).resolve().parents[1]
def decode(x):
 if not x:return []
 try:return json.loads(x) if isinstance(x,str) else x
 except (ValueError,TypeError):return []
def parts(msgs):
 return [(mi,pi,p) for mi,m in enumerate(msgs or []) for pi,p in enumerate(m.get('parts',[]) or [])]
def classify(name,args):
 n=name.lower().split('mcp__environment__')[-1]; leaf=n.split('__')[-1].lower()
 if re.search(r'finish|complete_task|submit|final_answer|task_completed',leaf):return 'finish'
 if re.search(r'^message$|communicate|ask_user',leaf):return 'communicate'
 if re.search(r'login|authenticate|logout',leaf):return 'auth'
 if re.search(r'search|find|grep|glob',leaf):return 'search'
 if re.search(r'get|show|list|read|view|fetch|open|inspect|check|status|lookup|query',leaf):return 'read'
 if re.search(r'create|update|delete|send|add|remove|write|edit|cancel|book|pay|transfer|set_|change|exchange|return|refund',leaf):return 'modify'
 if re.search(r'bash|shell|terminal|execute|python|code|run',leaf):
  s=str(args).lower()
  if re.search(r'pytest|unittest|test_',s):return 'code_test'
  if re.search(r'sed -i|write_text|apply_patch|replace\(|open\(.+[wa][\x27\x22]|git apply',s):return 'code_edit'
  if re.search(r'grep|find |cat |head |ls\b|read',s):return 'code_inspect'
  return 'code_other'
 if re.search(r'todo|plan|task|think',leaf):return 'plan'
 return 'other_tool'
def coarse(x):
 return {'search':'retrieve','read':'retrieve','auth':'access','modify':'modify','code_test':'code','code_edit':'code','code_inspect':'code','code_other':'code','api_error':'api_error','text':'text','code_text':'code','finish':'finish','plan':'plan','other_tool':'other_tool'}.get(x,x)
def main(limit=0):
 t=time.time();out=ROOT/'data/processed';traces=[];tools=collections.Counter();missing=collections.Counter();nsp=0
 ef=(out/('pilot_events.jsonl' if limit else 'events.jsonl')).open('w'); count=0
 for f in sorted((ROOT/'data/raw').glob('*.parquet')):
  pf=pq.ParquetFile(f)
  for rg in range(pf.num_row_groups):
   for ri,r in enumerate(pf.read_row_group(rg).to_pylist()):
    spans=r.get('spans') or [];nsp+=len(spans);events=[];seenresp=set();prev=None;ids=[];prompt=''
    for k in ['success','score','models','session_id']:missing[k]+=r.get(k) is None
    for si,s in enumerate(spans):
     a=s.get('attributes') or {}; inp=decode(a.get('gen_ai.input.messages'));op=decode(a.get('gen_ai.output.messages'))
     if si==0:
      prompt='\n'.join(str(p.get('content','')) for mi,pi,p in parts(inp) if inp[mi].get('role')=='user' and p.get('type')=='text')
     cid=a.get('gen_ai.conversation.id')
     if cid:ids.append(cid)
     # Feedback is available at the start of this LLM call; input history is deduplicated by response ID.
     feedback=0
     for mi,pi,p in parts(inp):
      if p.get('type')=='tool_call_response':
       key=p.get('id') or hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
       if key not in seenresp:seenresp.add(key);feedback+=1
     calls=[(mi,pi,p) for mi,pi,p in parts(op) if p.get('type')=='tool_call']; es=[]
     if (s.get('status') or {}).get('code')==2 or a.get('error.type'):es=[('api_error',None,None,None,None)]
     else:
      for mi,pi,p in calls:
       name=p.get('name','unknown');args=p.get('arguments');act=classify(name,args);tools[name]+=1
       sig=(name,json.dumps(args,sort_keys=True));repeat=sig==prev;prev=sig
       es.append((act,name,repeat,mi,pi))
      if not calls:
       text=' '.join(str(p.get('content','')) for _,_,p in parts(op) if p.get('type')=='text')
       act='missing_output' if not op else ('code_text' if re.search(r'"code"\s*:|```python|Calling tools:',text) else 'text')
       es=[(act,None,None,None,None)]
     for act,name,repeat,mi,pi in es:
      e=dict(session_id=r['session_id'],step=si+1,span_id=s.get('span_id'),action=act,coarse=coarse(act),tool=name,repeat=repeat,feedback_count=feedback,output_message=mi,output_part=pi,source_file=f.name,row_group=rg,row_in_group=ri)
      events.append(e);ef.write(json.dumps(e)+'\n')
    # Session suffix + exact task text both used for conservative group union later.
    task=prompt
    for marker in ['Task from supervisor:', 'Task description:', 'Issue description:']:
     if marker in task:task=task.split(marker)[-1]
    task=re.sub(r'\s+',' ',task).strip();ph=hashlib.sha256(task.encode()).hexdigest() if task else None
    rec={k:r.get(k) for k in ['session_id','run_id','benchmark','benchmark_subset','harness','score','success','status','steps','action_count','total_tokens']}
    rec['raw_success']=rec['success'];rec['success']=rec['score']==1.0
    rec.update(model='|'.join(r.get('models') or []),task_suffix=r['session_id'].split('_',1)[-1],prompt_hash=ph,n_spans=len(spans),n_events=len(events),fine=[e['action'] for e in events],coarse=[e['coarse'] for e in events],event_steps=[e['step'] for e in events],repeats=[bool(e['repeat']) for e in events],source_file=f.name,row_group=rg,row_in_group=ri)
    traces.append(rec);count+=1
    if limit and count>=limit:break
   if limit and count>=limit:break
  print(f.name,count,round(time.time()-t,1),flush=True)
  if limit and count>=limit:break
 ef.close()
 # Verified original task IDs are recovered separately from the full corpus.
 mp=out/'task_map.json';mapping=json.loads(mp.read_text()) if mp.exists() else {}
 for r in traces:
  r['task_group']=mapping.get(r['session_id']);r['task_id_verified']=r['task_group'] is not None
 name='pilot_traces.jsonl' if limit else 'traces.jsonl'
 (out/name).write_text(''.join(json.dumps(r)+'\n' for r in traces))
 (ROOT/'results'/('pilot_audit.json' if limit else 'data_audit.json')).write_text(json.dumps(dict(rows=count,spans=nsp,missing=dict(missing),tools=tools,seconds=time.time()-t,task_groups=len({r['task_group'] for r in traces})),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);main(p.parse_args().limit)
