import pathlib,sys,json,hashlib,collections
import numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from final_mining import rank
from phase2_common import candidates,membership,evaluate_patterns,split
from analyze import evaluate
from final_semisynthetic import generate
rows=list(map(json.loads,(R/'data/final/traces.jsonl').open()));df=pd.DataFrame(rows);legacy={r['session_id']:r for r in map(json.loads,(R/'data/processed/traces.jsonl').open())};roots={r['session_id']:r['model'] for r in map(json.loads,(R/'data/processed_phase2/traces.jsonl').open())}
assert len(rows)==10038 and df.session_id.is_unique
for r in rows:
 old=legacy[r['session_id']];assert r['fine']==old['fine'] and r['event_steps']==old['event_steps'];assert r['model']==roots[r['session_id']];assert r['failure']==int(r['score']!=1);assert r['task_group']==old['task_group']
assert not df.duplicated(['task_group','model','harness']).any()
diff=pd.read_csv(R/'results_final/phase1_correction_effect.csv');assert np.allclose(diff.loc[~diff.feature.isin(['meta','meta_grams']),'auroc_change'],0)
for f in (R/'results_final').glob('mining_*_split.csv'):
 s=pd.read_csv(f);assert not set(s[s.partition=='train'].task_group)&set(s[s.partition=='test'].task_group)
s=pd.read_csv(R/'results_final/mining_ordered_4101_split.csv');train=df[df.session_id.isin(s.loc[s.partition=='train','session_id'])].reset_index(drop=True);pats=[p for p in candidates(train.fine.tolist()) if 'finish' not in p[1]];X=membership(train.fine.tolist(),pats);a,_,_=evaluate_patterns(train,X);sel=pd.read_csv(R/'results_final/mining_ordered_4101_selection.csv')
for method in ['global_or','task_only','dual_adjusted','cab_lite','cab']:
 ix,dirs=rank(a,X,method,10);saved=sel[(sel.method==method)&(sel.k==10)];assert saved.pattern.tolist()==[' > '.join(pats[j][1]) for j in ix];assert np.allclose(saved.direction,dirs[ix])
# Perturb all test labels/future steps: fitted early predictions must remain identical.
tr,te=split(df,2026);df['partition']='train';df.loc[te,'partition']='test';valid=df.n_spans.to_numpy()>=5;tr=tr[valid[tr]];te=te[valid[te]];_,p=evaluate(df,tr,te,5,'fine','meta_grams');other=df.copy(deep=True)
for i in te:
 other.at[i,'failure']=1-other.at[i,'failure'];other.at[i,'score']=-9;other.at[i,'total_tokens']=-99;other.at[i,'fine']=[a if step<=5 else 'future_leak_probe' for a,step in zip(df.at[i,'fine'],df.at[i,'event_steps'])]
_,q=evaluate(other,tr,te,5,'fine','meta_grams');assert np.allclose(p.prob,q.prob)
# Synthetic DGP must not consult original outcome labels; planted roles are known only to evaluation.
small=df.copy();small['success']=~df.success;small['failure']=1-df.failure
u=generate(df,0,1.5,'joint');v=generate(small,0,1.5,'joint');assert np.array_equal(u[0].failure,v[0].failure);assert np.array_equal(u[1],v[1]);assert collections.Counter(u[3])=={'direct':4,'context_only':4,'noise':4}
# Verify all knowledge examples and hosted data against real source sequences.
lib=json.loads((R/'results_final/pattern_knowledge.json').read_text());lookup={r['session_id']:r for r in rows}
for pat in lib:
 for e in pat['examples']:
  r=lookup[e['session_id']];pos=e['positions']
  if e['match']:
   assert [r['fine'][i] for i in pos]==pat['tokens'];assert all(a<b for a,b in zip(pos,pos[1:]))
   if pat['family']=='ngram':assert all(b-a==1 for a,b in zip(pos,pos[1:]))
web=R/'explorer/dist/data';wt=json.loads((web/'traces.json').read_text());assert len(wt)==len(rows);assert not any('probe' in a for t in wt for a in t['actions'])
manifest=json.loads((web/'evidence_manifest.json').read_text());assert set(manifest['snapshot_sessions'])<=set(lookup)
for f in web.rglob('*.json'):json.loads(f.read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Invalid JSON '+x)))
for n in ['manifest.json','manifest_full.json']:
 for f in json.loads((R/'data'/n).read_text())['files']:assert hashlib.sha256((R/f['file']).read_bytes()).hexdigest()==f['sha256']
print('PASS: canonical lineage and labels, model identity, all task splits, common-direction train-only ranking, early future/label perturbation, synthetic-label independence, every KB occurrence, real-only Explorer JSON, input hashes')

lineage=json.loads((R/'results_final/span_actor_lineage_audit.json').read_text());assert lineage['counts']['source_span_id_unmatched']==0 and not lineage['foreign_examples'];assert lineage['counts']['canonical_spans']==sum(r['n_spans'] for r in rows)
print('PASS: all canonical span IDs linked to full source; no explicit foreign output roles.')
