import requests,pathlib,json,hashlib,concurrent.futures
ROOT=pathlib.Path(__file__).resolve().parents[1]
repo='Exgentic/'+('traces-v2' if '--full' in __import__('sys').argv else 'agent-llm-traces-v2')
full=repo.endswith('/traces-v2')
raw=ROOT/'data'/('raw_full' if full else 'raw');raw.mkdir(exist_ok=True)
a=json.loads((ROOT/('references/traces-v2_api.json' if full else 'references/agent-llm-traces-v2_api.json')).read_text()); rev=a['sha']
def fetch(s):
 name=s['rfilename']; dest=raw/pathlib.Path(name).name
 if not dest.exists():
  r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}',timeout=180);r.raise_for_status();dest.write_bytes(r.content)
 return dict(file=str(dest.relative_to(ROOT)),source=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}',bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
files=[s for s in a['siblings'] if s['rfilename'].endswith('.parquet')]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
 records=list(ex.map(fetch,files))
(ROOT/('data/manifest_full.json' if full else 'data/manifest.json')).write_text(json.dumps(dict(repository=repo,revision=rev,files=records),indent=2)); print(records)
