from analyze import *
import pyarrow.parquet as pq
rows=[json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()];df=pd.DataFrame(rows)
df['label_disagreement']=df.success!=df.raw_success
df.groupby('benchmark').agg(n=('session_id','size'),raw_success=('raw_success','mean'),score_one_success=('success','mean'),disagreements=('label_disagreement','sum'),task_id_missing=('task_id_verified',lambda x:sum(~x))).to_csv(OUT/'label_audit.csv')
a=collections.Counter()
cols=['spans.list.element.attributes.gen_ai.input.messages','spans.list.element.attributes.gen_ai.output.messages','spans.list.element.attributes.error.type']
for f in sorted((R/'data/raw').glob('*.parquet')):
 for b in pq.ParquetFile(f).iter_batches(batch_size=10,columns=cols):
  for r in b.to_pylist():
   for s in r['spans']:
    at=s['attributes'];a['spans']+=1
    for k in ['gen_ai.input.messages','gen_ai.output.messages','error.type']:
     a[k+'_null']+=at.get(k) is None
     if k.endswith('messages'):
      try:json.loads(at.get(k) or 'null')
      except (ValueError,TypeError):a[k+'_invalid_json']+=1
(OUT/'span_field_audit.json').write_text(json.dumps(a,indent=2))
print(a)
