"""Local evidence lookup. No model calls or remote service."""
import sys,pathlib,json,argparse
import pandas as pd
R=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--pattern');p.add_argument('--session');p.add_argument('--span');a=p.parse_args()
if a.pattern:
 d=pd.read_csv(R/'results_phase2/heldout_pattern_evidence_index.csv');print(d[d.pattern==a.pattern].head(10).to_string(index=False))
else:
 if not a.session:p.error('--session or --pattern is required')
 count=0
 for ln in (R/'data/processed_phase2/tools.jsonl').open():
  e=json.loads(ln)
  if e['session_id']!=a.session or (a.span and e['span_id']!=a.span):continue
  print(json.dumps(e,indent=2));count+=1
  if count>=5:break
 if count==0:print('No matching full-corpus tool span.')
