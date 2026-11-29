"""Loopback-only Explorer + exact original evidence API. Standard-library server."""
import pathlib,json,argparse,urllib.parse,http.server,functools,gzip,collections
ROOT=pathlib.Path(__file__).resolve().parents[1];DIST=ROOT/'explorer/dist';DATA=ROOT/'data/final';TOOLS=ROOT/'data/processed_phase2/tools.jsonl'
def build_offsets():
 index={};position=0
 with TOOLS.open('rb') as fh:
  for ln in fh:
   e=json.loads(ln);sid=e['session_id'];end=position+len(ln)
   if sid not in index:index[sid]=[position,end]
   else:index[sid][1]=end
   position=end
 payload=dict(bytes=TOOLS.stat().st_size,mtime=TOOLS.stat().st_mtime,offsets=index);(DATA/'tool_offsets.json').write_text(json.dumps(payload));return payload

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8767);p.add_argument('--index-only',action='store_true');a=p.parse_args();path=DATA/'tool_offsets.json';idx=json.loads(path.read_text()) if path.exists() else None
 if not idx or idx['bytes']!=TOOLS.stat().st_size or idx['mtime']!=TOOLS.stat().st_mtime:idx=build_offsets()
 if a.index_only:print('Indexed',len(idx['offsets']),'real sessions');return
 import pyarrow.parquet as pq
 source_rev=json.loads((ROOT/'data/manifest.json').read_text())['revision'];full_rev=json.loads((ROOT/'data/manifest_full.json').read_text())['revision'];rows={r['session_id']:r for r in map(json.loads,(DATA/'traces.jsonl').open())}
 def source_row(sid,full=False,columns=None):
  r=rows[sid];key='full_' if full else '';f=r[key+'source_file'];rg=r[key+'row_group'];ri=r[key+'row_in_group'];return pq.ParquetFile(ROOT/'data'/('raw_full' if full else 'raw')/f).read_row_group(rg,columns=columns).slice(ri,1).to_pylist()[0]
 @functools.lru_cache(maxsize=12)
 def trace(sid):
  r=rows[sid];cols=['spans.list.element.span_id','spans.list.element.attributes.gen_ai.output.messages'];raw=source_row(sid,columns=cols);spans=[];byid={}
  for step,sp in enumerate(raw['spans'],1):
   byid[sp['span_id']]=step
   try:output=json.loads(sp['attributes'].get('gen_ai.output.messages') or '[]')
   except ValueError:output=[]
   spans.append(dict(step=step,span_id=sp['span_id'],output=output,source=dict(dataset='Exgentic/agent-llm-traces-v2',revision=source_rev,file=r['source_file'],row_group=r['row_group'],row_in_group=r['row_in_group'])))
  tools=[]
  if sid in idx['offsets']:
   start,end=idx['offsets'][sid]
   with TOOLS.open('rb') as fh:fh.seek(start);records=fh.read(end-start).splitlines()
   for ln in records:
    e=json.loads(ln);e['source_dataset']='Exgentic/traces-v2';e['source_revision']=full_rev;e['full_assistant_step']=e['chat_step'];e['chat_step']=byid.get(e['chat_span_id']);tools.append(e)
  metadata={k:r[k] for k in ['session_id','task_group','benchmark','model','harness','score','success','n_spans','legacy_model']};metadata['source']=dict(dataset='Exgentic/agent-llm-traces-v2',revision=source_rev,file=r['source_file'],row_group=r['row_group'],row_in_group=r['row_in_group']);return dict(metadata=metadata,spans=spans,tools=tools,mode='local',note='Original local records. Full-corpus feedback aligns to canonical steps only via matching span IDs.')
 class Handler(http.server.SimpleHTTPRequestHandler):
  def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(DIST),**kwargs)
  def send_json(self,obj,status=200):
   body=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store')
   if 'gzip' in self.headers.get('Accept-Encoding',''):body=gzip.compress(body);self.send_header('Content-Encoding','gzip')
   self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  def do_GET(self):
   u=urllib.parse.urlparse(self.path)
   if not u.path.startswith('/api/'):return super().do_GET()
   q=urllib.parse.parse_qs(u.query);sid=q.get('session',[''])[0]
   if sid not in rows:return self.send_json(dict(error='Unknown session ID'),404)
   try:
    if u.path=='/api/trace':return self.send_json(trace(sid))
    if u.path=='/api/span':
     step=int(q.get('step',['1'])[0]);r=rows[sid]
     if step<1 or step>r['n_spans']:return self.send_json(dict(error='Step outside original trace'),400)
     raw=source_row(sid,columns=['spans']);return self.send_json(raw['spans'][step-1])
    if u.path=='/api/tool':
     span=q.get('span',[''])[0];raw=source_row(sid,full=True,columns=['spans']);result=next((s for s in raw['spans'] if s['span_id']==span),None);return self.send_json(result if result else dict(error='Unknown full-corpus span'),200 if result else 404)
    return self.send_json(dict(error='Unknown evidence endpoint'),404)
   except (ValueError,IndexError,KeyError) as e:return self.send_json(dict(error=str(e)),400)
  def end_headers(self):self.send_header('X-Content-Type-Options','nosniff');super().end_headers()
 server=http.server.ThreadingHTTPServer(('127.0.0.1',a.port),Handler);print(f'AgentTrace Explorer: http://127.0.0.1:{a.port}',flush=True)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:server.server_close()
if __name__=='__main__':main()
