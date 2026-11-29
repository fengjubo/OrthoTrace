"""Inspect actual raw spans behind any abstract sequence or mined pattern."""
import pathlib,argparse,json,sys
import pyarrow.parquet as pq
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from analyze import occurs
p=argparse.ArgumentParser();p.add_argument('--session');p.add_argument('--pattern');p.add_argument('--step',type=int);args=p.parse_args()
rows=[json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()]
if args.session:rows=[r for r in rows if r['session_id']==args.session]
if args.pattern:rows=[r for r in rows if occurs(tuple(args.pattern.split(' > ')),r['fine'])]
for r in rows[:5]:
 print(json.dumps({k:r[k] for k in ['session_id','task_group','benchmark','model','harness','success','raw_success','score','source_file','row_group','row_in_group']},indent=2));print(' > '.join(r['fine']))
 if args.step:
  raw=pq.ParquetFile(R/'data/raw'/r['source_file']).read_row_group(r['row_group']).to_pylist()[r['row_in_group']];print(json.dumps(raw['spans'][args.step-1],indent=2))
