"""Check canonical selected spans against full-corpus actor/role provenance."""
import json,pathlib,collections
import pyarrow.parquet as pq
R=pathlib.Path(__file__).resolve().parents[1];rows={r['session_id']:r for r in map(json.loads,(R/'data/final/traces.jsonl').open())};selected={};out=collections.Counter();foreign=[]
cols=['session_id','spans.list.element.span_id','spans.list.element.attributes.gen_ai.output.messages']
for f in sorted((R/'data/raw').glob('*.parquet')):
 for b in pq.ParquetFile(f).iter_batches(batch_size=20,columns=cols):
  for r in b.to_pylist():
   if r['session_id'] not in rows:continue
   selected[r['session_id']]={s['span_id'] for s in r['spans']}
   for s in r['spans']:
    for m in json.loads(s['attributes'].get('gen_ai.output.messages') or '[]'):out['canonical_output_role_'+str(m.get('role'))]+=1
cols=['session_id','spans.list.element.span_id','spans.list.element.status','spans.list.element.attributes.gen_ai.output.messages','spans.list.element.attributes.exgentic.actor.role','spans.list.element.attributes.gen_ai.operation.name','spans.list.element.attributes.error.type'];seen={}
for f in sorted((R/'data/raw_full').glob('*.parquet')):
 for b in pq.ParquetFile(f).iter_batches(batch_size=20,columns=cols):
  for r in b.to_pylist():
   sid=r['session_id']
   if sid not in selected:continue
   seen[sid]=set()
   for s in r['spans']:
    if s['span_id'] not in selected[sid]:continue
    seen[sid].add(s['span_id']);a=s['attributes'];actor=a.get('exgentic.actor.role');roles={m.get('role') for m in json.loads(a.get('gen_ai.output.messages') or '[]')};out['selected_source_spans_found']+=1
    if actor in ['judge','user_simulator'] or (roles and 'assistant' not in roles):out['explicit_foreign_actor_or_role']+=1;foreign.append(dict(session_id=sid,span_id=s['span_id'],actor=actor,roles=list(roles)))
    elif 'assistant' in roles:out['assistant_output_confirmed_in_full']+=1
    elif a.get('error.type') or (s.get('status') or {}).get('code')==2:out['source_error_without_assistant_output']+=1
    else:out['source_output_unavailable_or_reconstructed']+=1
out['canonical_spans']=sum(len(v) for v in selected.values());out['source_span_id_unmatched']=sum(len(ids-seen.get(sid,set())) for sid,ids in selected.items());(R/'results_final/span_actor_lineage_audit.json').write_text(json.dumps(dict(counts=out,foreign_examples=foreign[:30],note='Checks explicit actor/role provenance, not semantic attribution or provider weight identity.'),indent=2));print(out)

root_rows=list(map(json.loads,(R/'data/processed_phase2/traces.jsonl').open()));bad=[dict(session_id=x['session_id'],model=x['model'],config=x['model_from_config']) for x in root_rows if x['model'].lower() not in x['model_from_config'].lower()];assert not bad
(R/'results_final/root_config_audit.json').write_text(json.dumps(dict(rows=len(root_rows),root_name_consistent_with_config=len(root_rows)-len(bad),mismatches=bad),indent=2))
