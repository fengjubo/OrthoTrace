"""Recover true task IDs from full OTel provenance, never from session hashes."""
import pathlib,json,pyarrow.parquet as pq,collections
R=pathlib.Path(__file__).resolve().parents[1];mapping={};audit=[]
for f in sorted((R/'data/raw_full').glob('*.parquet')):
 p=pq.ParquetFile(f)
 cols=['session_id','benchmark','success','spans.list.element.attributes.exgentic.session.task_id']
 for batch in p.iter_batches(batch_size=20,columns=cols):
  for r in batch.to_pylist():
   ids={s['attributes'].get('exgentic.session.task_id') for s in r['spans'] if s.get('attributes')};ids.discard(None)
   assert len(ids)<=1,(r['session_id'],ids)
   tid=next(iter(ids),None)
   if tid:mapping[r['session_id']]=r['benchmark']+':'+str(tid)
   audit.append(dict(session_id=r['session_id'],benchmark=r['benchmark'],success=r['success'],task_id=tid))
 print(f.name,len(mapping),flush=True)
(R/'data/processed/task_map.json').write_text(json.dumps(mapping,indent=2))
(R/'results/full_corpus_audit.json').write_text(json.dumps(dict(rows=len(audit),with_task_id=len(mapping),by_benchmark=dict(collections.Counter(r['benchmark'] for r in audit))),indent=2))
p=R/'data/processed/traces.jsonl'
if p.exists():
 rows=[json.loads(x) for x in p.read_text().splitlines()]
 for r in rows:r['task_group']=mapping.get(r['session_id']);r['task_id_verified']=r['task_group'] is not None
 p.write_text(''.join(json.dumps(r)+'\n' for r in rows));print('matched',sum(r['task_id_verified'] for r in rows),'/',len(rows))
