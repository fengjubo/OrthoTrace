import sys,pathlib,json,collections,hashlib
import numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from phase2_common import *
from phase2_extract import feedback
# Context contrast analytic ground truth: one success and failure per task/model.
df=pd.DataFrame([dict(task_group='t'+str(t),model='m'+str(m),harness='h'+str(h),failure=h) for t in range(3) for m in range(2) for h in range(2)])
X=(1-df.failure.to_numpy())[:,None];c=contrasts(df,X,['task_group','model']);assert np.allclose(c['delta'],[-1]);assert c['n_tasks']==3;assert c['effective_tasks'][0]==3
assert feedback('{"result":{"returncode":1}}')[0]=='error';assert feedback('{"result":{"returncode":0}}')[0]=='ok';assert feedback('{"result":"error word in ordinary prose"}')[0]=='observed';assert feedback(None)[0]=='missing';assert feedback('{"validation":{"valid":false}}')[0]=='error'
# Failure label flipping reverses contrasts, not support.
df2=df.copy();df2.failure=1-df2.failure;assert np.allclose(contrasts(df2,X,['task_group','model'])['delta'],[1])
# Evidence linkage one-to-one; no composite marker creates artificial tool events.
real=load();seen=set();n=0
for line in (D/'tools.jsonl').open():
 e=json.loads(line)
 if e['link']!='unmatched':
  key=(e['session_id'],e['matched_call_key']);assert key not in seen;seen.add(key)
 n+=1
assert all(len(r.tool_actions)==len(r.feedback_actions)==len(r.feedback_id_actions)==r.agent_calls for _,r in real.iterrows())
assert not real.duplicated(['task_group','model','harness']).any()
for f in O.glob('*_split.csv'):
 s=pd.read_csv(f);assert not set(s[s.partition=='train'].task_group)&set(s[s.partition=='test'].task_group),str(f)
# Reproduce training-only discovery/selection for one split; test outcomes are unused.
spl=pd.read_csv(O/'no_terminal_agent_actions_3101_split.csv');ids=set(spl.loc[spl.partition=='train','session_id']);train=real[real.session_id.isin(ids)].reset_index(drop=True);pats=[p for p in candidates(train.agent_actions.tolist()) if 'finish' not in p[1]];M=membership(train.agent_actions.tolist(),pats);summary,_,_=evaluate_patterns(train,M);ix,_=rank_patterns(summary,M,'cab',10);saved=pd.read_csv(O/'no_terminal_agent_actions_3101_selection.csv');saved=saved[(saved.method=='cab')&(saved.k==10)];assert list(saved.pattern)==[' > '.join(pats[i][1]) for i in ix]
# Source artifacts of phase 1 remain pinned and hash-correct.
for name in ['manifest.json','manifest_full.json']:
 for f in json.loads((R/'data'/name).read_text())['files']:assert hashlib.sha256((R/f['file']).read_bytes()).hexdigest()==f['sha256']
print('PASS: analytic context contrasts, structured feedback rules, one-to-one evidence links, equal event counts, true identity uniqueness, task isolation, train-only selection reproducibility, raw hashes')
