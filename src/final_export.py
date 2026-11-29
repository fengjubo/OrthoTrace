"""Build derived static Explorer data; raw logs stay local, snapshots explicitly bounded."""
import json,pathlib,collections,functools,hashlib,re,shutil
import numpy as np,pandas as pd,pyarrow.parquet as pq
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final';DATA=R/'data/final';DIST=R/'explorer/dist';WEB=DIST/'data';WEB.mkdir(parents=True,exist_ok=True);(WEB/'evidence').mkdir(exist_ok=True)
SENSITIVE={'access_token','password','token','authorization','api_key','username','email','phone_number','address'}
def safe(v,key='',swe=False):
 if key.lower() in SENSITIVE:return '[redacted in hosted snapshot]'
 if isinstance(v,dict):return {k:safe(x,k,swe) for k,x in v.items()}
 if isinstance(v,list):return [safe(x,key,swe) for x in v[:30]]
 if isinstance(v,str):
  v=re.sub(r'eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+','[redacted token]',v)
  if key in ['thinking','text','content'] and not swe:return '[text omitted from hosted snapshot; open local original evidence]'
  return v[:1600]+(' [snapshot truncated]' if len(v)>1600 else '')
 return v

def main():
 source_rev=json.loads((R/'data/manifest.json').read_text())['revision'];full_rev=json.loads((R/'data/manifest_full.json').read_text())['revision'];rows=list(map(json.loads,(DATA/'traces.jsonl').open()));byid={r['session_id']:r for r in rows};library=json.loads((O/'pattern_knowledge.json').read_text());traces=[]
 for r in rows:
  traces.append(dict(session_id=r['session_id'],task_group=r['task_group'],benchmark=r['benchmark'],model=r['model'],harness=r['harness'],success=r['success'],score=r['score'],n_spans=r['n_spans'],actions=r['fine'],coarse=r['coarse'],steps=r['event_steps'],legacy_model=r['legacy_model'],source=dict(dataset='Exgentic/agent-llm-traces-v2',revision=source_rev,file=r['source_file'],row_group=r['row_group'],row_in_group=r['row_in_group'])))
 (WEB/'traces.json').write_text(json.dumps(traces,separators=(',',':')));(WEB/'patterns.json').write_text(json.dumps(library,separators=(',',':')))
 # Curated snapshots: sources for 20 leading library entries plus verified phase-2 cases.
 wanted=set()
 for p in library[:20]:wanted.update(e['session_id'] for e in p['examples'])
 for c in json.loads((R/'results_phase2/evidence_cases.json').read_text()):wanted.update([c['success']['session_id'],c['failure']['session_id']])
 offsets=json.loads((DATA/'tool_offsets.json').read_text())['offsets'];TOOLS=R/'data/processed_phase2/tools.jsonl'
 for sid in sorted(wanted):
  r=byid[sid];swe=r['benchmark']=='swebench';pf=pq.ParquetFile(R/'data/raw'/r['source_file']);cols=['spans.list.element.span_id','spans.list.element.attributes.gen_ai.output.messages'];raw=pf.read_row_group(r['row_group'],columns=cols).slice(r['row_in_group'],1).to_pylist()[0];spans=[];stepmap={}
  for step,s in enumerate(raw['spans'],1):
   stepmap[s['span_id']]=step
   try:out=json.loads(s['attributes'].get('gen_ai.output.messages') or '[]')
   except ValueError:out=[]
   spans.append(dict(step=step,span_id=s['span_id'],output=safe(out,swe=swe),source=dict(dataset='Exgentic/agent-llm-traces-v2',revision=source_rev,file=r['source_file'],row_group=r['row_group'],row_in_group=r['row_in_group'])))
  tools=[]
  if sid in offsets:
   start,end=offsets[sid]
   with TOOLS.open('rb') as fh:fh.seek(start);lines=fh.read(end-start).splitlines()
   for ln in lines[:120]:
    e=json.loads(ln);e['source_dataset']='Exgentic/traces-v2';e['source_revision']=full_rev;e['full_assistant_step']=e['chat_step'];e['chat_step']=stepmap.get(e['chat_span_id']);e['arguments']=safe(e['arguments'],swe=swe);e['result_excerpt']=safe(e['result_excerpt'],swe=True) if swe else '[Feedback body omitted from hosted snapshot; use local source evidence.]';tools.append(e)
  meta={k:r[k] for k in ['session_id','task_group','benchmark','model','harness','score','success','n_spans','legacy_model']};meta['source']=dict(dataset='Exgentic/agent-llm-traces-v2',revision=source_rev,file=r['source_file'],row_group=r['row_group'],row_in_group=r['row_in_group']);payload=dict(metadata=meta,spans=spans,tools=tools,mode='snapshot',note='Bounded/redacted evidence snapshot. No original input histories; ≤120 tool records; text/argument limits. Local API provides exact original spans.');(WEB/'evidence'/(sid+'.json')).write_text(json.dumps(payload,separators=(',',':')))
 (WEB/'evidence_manifest.json').write_text(json.dumps(dict(snapshot_sessions=sorted(wanted),note='Static snapshots are bounded/redacted. Complete original evidence is available through explorer/serve.py on localhost.'),indent=2))
 early=pd.read_csv(O/'early_metrics.csv');early=early[(early.representation=='fine')&(~early.shuffle)].groupby(['k','feature'])[['auroc','auprc','f1','coverage']].mean().reset_index();m=pd.read_csv(O/'mining_metrics.csv');m=m[(m.representation=='ordered')&(m.k==10)].groupby('method')[['replication','strong_replication','task_model','task_harness']].mean().reset_index();rev=json.loads((R/'data/manifest.json').read_text())['revision'];overview=dict(runs=len(rows),tasks=len({r['task_group'] for r in rows}),success_rate=float(np.mean([r['success'] for r in rows])),model_corrections=sum(r['model']!=r['legacy_model'] for r in rows),dataset_revision=rev,early_summary=early.to_dict('records'),method_summary=m.to_dict('records'),notes=['Observed associations, not causal diagnoses.','No repeated fully fixed task/model/harness runs.','All final rankings use common task+model directions and task-disjoint splits.','Semi-synthetic samples never enter the real-data graph, pattern library, or retrieval. Method-validation figures are separately labeled.','Hosted snapshots are bounded/redacted; the local service exposes original raw records.'],figures=[])
 for f in sorted((R/'figures_final').glob('*.png')):
  dest=DIST/'assets/figures'/f.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest);overview['figures'].append(dict(title=re.sub(r'^\d+_','',f.stem).replace('_',' ').capitalize(),path='assets/figures/'+f.name))
 (WEB/'overview.json').write_text(json.dumps(overview,indent=2));(O/'explorer_export.json').write_text(json.dumps(dict(real_traces=len(traces),patterns=len(library),snapshot_sessions=len(wanted),synthetic_traces=0,scope='derived real data plus bounded/redacted snapshots; full original evidence local only'),indent=2));print('Exported',len(traces),'real traces,',len(library),'patterns,',len(wanted),'snapshots')
if __name__=='__main__':main()
