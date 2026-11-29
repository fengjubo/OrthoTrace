import sys,pathlib,json,itertools,hashlib
import numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from analyze import prefixspan,occurs,bh
seq=[list('ababa'),list('baca'),list('aaa')]*4
mined=prefixspan(seq,.1,3)
for n in [1,2,3]:
 for p in itertools.product('abc',repeat=n):
  truth={i for i,s in enumerate(seq) if occurs(p,s)}
  assert mined.get(p,set())==(truth if len(truth)>=10 else set())
assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
for name in ['manifest.json','manifest_full.json']:
 m=json.loads((R/'data'/name).read_text())
 for f in m['files']:assert hashlib.sha256((R/f['file']).read_bytes()).hexdigest()==f['sha256']
s=pd.read_csv(R/'results/split_2026.csv');assert not set(s[s.partition=='train'].task_group)&set(s[s.partition=='test'].task_group)
p=pd.read_csv(R/'results/early_predictions.csv');assert p.prob.between(0,1).all();assert not p.isna().any().any()
print('PASS: source hashes, prefix projection vs brute force, BH, task split, prediction integrity')
from analyze import evaluate,split
rows=[json.loads(x) for x in (R/'data/processed/traces.jsonl').read_text().splitlines()];df=pd.DataFrame(rows);df=df[df.task_id_verified].reset_index(drop=True);df['failure']=1-df.success.astype(int);tr,te=split(df,2026);df['partition']='train';df.loc[te,'partition']='test';ok=df.n_spans.to_numpy()>=5;tr=tr[ok[tr]];te=te[ok[te]]
_,original=evaluate(df,tr,te,5,'fine','grams')
changed=df.copy(deep=True)
for i in te:
 changed.at[i,'failure']=1-changed.at[i,'failure'];changed.at[i,'score']=-999;changed.at[i,'status']='changed';changed.at[i,'total_tokens']=-999
 changed.at[i,'fine']=[a if step<=5 else 'future_leak_sentinel' for a,step in zip(df.at[i,'fine'],df.at[i,'event_steps'])]
_,perturbed=evaluate(changed,tr,te,5,'fine','grams')
assert np.allclose(original.prob,perturbed.prob)
byid={r['session_id']:r for r in rows};positions=__import__('collections').Counter()
for line in (R/'data/processed/events.jsonl').open():
 ev=json.loads(line);sid=ev['session_id'];i=positions[sid];rec=byid[sid]
 assert ev['action']==rec['fine'][i] and ev['step']==rec['event_steps'][i];positions[sid]+=1
assert all(positions[r['session_id']]==len(r['fine']) for r in rows)
print('PASS: test-label/future-suffix perturbation leaves predictions unchanged; all event mappings agree')
