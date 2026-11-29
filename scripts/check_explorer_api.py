"""HTTP data/API integration checks. Does not claim browser rendering verification."""
import urllib.request,urllib.error,json,pathlib
R=pathlib.Path(__file__).resolve().parents[1];base='http://127.0.0.1:8767'
def get(path):
 with urllib.request.urlopen(base+path,timeout=30) as r:return r.status,json.load(r)
status,overview=get('/data/overview.json');assert status==200 and overview['runs']==10038
_,traces=get('/data/traces.json');_,patterns=get('/data/patterns.json');_,manifest=get('/data/evidence_manifest.json');assert len(traces)==10038 and len(patterns)==303
for sid in [manifest['snapshot_sessions'][0],manifest['snapshot_sessions'][-1]]:
 _,record=get('/api/trace?session='+sid);assert record['mode']=='local' and record['metadata']['session_id']==sid;assert record['metadata']['source']['dataset']=='Exgentic/agent-llm-traces-v2';assert len(record['spans'])==record['metadata']['n_spans']
 _,raw=get('/api/span?session='+sid+'&step=1');assert raw['span_id']==record['spans'][0]['span_id'];assert 'attributes' in raw
 mapping={sp['span_id']:sp['step'] for sp in record['spans']}
 for e in record['tools']:assert e['chat_step']==mapping.get(e['chat_span_id']) and e['source_dataset']=='Exgentic/traces-v2'
 if record['tools']:
  sp=record['tools'][0]['span_id'];_,tool=get('/api/tool?session='+sid+'&span='+sp);assert tool['span_id']==sp
 _,snapshot=get('/data/evidence/'+sid+'.json');assert snapshot['mode']=='snapshot' and snapshot['metadata']['session_id']==sid
try:get('/api/span?session=../../etc/passwd&step=1');raise AssertionError('Unknown session accepted')
except urllib.error.HTTPError as e:assert e.code==404
print('PASS: overview/data contracts, original raw chat and tool APIs, exact span-ID step mapping, static snapshot fallback payloads, unknown-session rejection. Browser visual QA not executed: access host unavailable.')
