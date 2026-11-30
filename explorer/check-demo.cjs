const fs = require('fs'), vm = require('vm'), path = require('path'), assert = require('assert/strict');
const base = process.argv[2] || __dirname;
const dist = path.join(base, 'dist');
class Element {
  constructor(tag) { this.tagName=tag; this.children=[]; this.attrs={}; this.style={}; this.className=''; this.classList={toggle(){}}; }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(k,v) { this.attrs[k]=v; }
  addEventListener() {}
  replaceChildren(...nodes) { this.children=nodes; }
}
const text = node => typeof node === 'string' ? node : (node.textContent || '') + (node.children || []).map(text).join('');
const all = (node, pred) => [ ...(pred(node) ? [node] : []), ...(node.children || []).filter(x=>typeof x === 'object').flatMap(x=>all(x,pred)) ];
const context = {Node:Element, URLSearchParams, AbortController, setTimeout, clearTimeout, console, location:{search:''}, document:{createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),createTextNode:t=>{const n=new Element('#text');n.textContent=t;return n;}}};
let requests=[];
context.fetch=async url=>{requests.push(url); const file=path.join(dist,url);return {ok:fs.existsSync(file),status:fs.existsSync(file)?200:404,json:async()=>JSON.parse(fs.readFileSync(file,'utf8'))};};
let source=fs.readFileSync(path.join(dist,'app.js'),'utf8');
assert(source.endsWith('boot();\n})();\n'), 'Preserve existing check-ui hook');
source=source.replace('boot();\n})();','globalThis.test={data,state:s=>{state=s},renderV2Lab,renderTraces,highlightPython,loadEvidence,renderMetadataEvidence,E};\n})();');
vm.runInNewContext(source,context);
const api=context.test;
for(const [key,file] of [['traces','traces'],['v2','v2_demo'],['manifest','evidence_manifest']])api.data[key]=JSON.parse(fs.readFileSync(path.join(dist,`data/${file}.json`),'utf8'));
assert.equal(api.data.traces.length,10038); assert.equal(api.data.v2.stable_rules.length,27);
let renders=0;
for(const rule of api.data.v2.stable_rules) {
  api.state({v2rule:rule.feature}); const root=new Element('main'); api.renderV2Lab(root,api.data.traces);
  assert(text(root).includes(rule.feature)); assert.equal(all(root,n=>n.className==='pattern-card selected').length,1); renders++;
}
for(const sample of api.data.v2.ast_samples) {
  api.state({v2sample:sample.session_id}); const root=new Element('main'); api.renderV2Lab(root,api.data.traces);
  assert(text(root).includes(sample.session_id));
  const codeNodes=all(root,n=>n.className==='code-block python-code');
  assert.equal(codeNodes.length,sample.steps.length);
  sample.steps.forEach((step,i)=>assert.equal(text(codeNodes[i]),step.raw_code||'(empty)', 'Highlighting must preserve exact raw code'));
}
for(const mode of ['all','3of3','fail','succ']) {
  api.state({v2filter:mode}); const root=new Element('main'); api.renderV2Lab(root,api.data.traces);
  const expected=mode==='3of3'?10:mode==='fail'?6:mode==='succ'?21:27;
  assert.equal(all(root,n=>String(n.className).startsWith('pattern-card')).length,expected);
}
api.state({v2q:'no-match-12345'});let root=new Element('main');api.renderV2Lab(root,[]);assert(text(root).includes('没有匹配'));
const seen=new Set();
for(let page=1;page<=402;page++) {
  api.state({tracepage:String(page)});root=new Element('main');api.renderTraces(root,api.data.traces);
  const rows=all(root,n=>n.tagName==='tbody')[0].children;
  assert.equal(rows.length,page===402?13:25);
  for(const row of rows) { const sid=all(row,n=>n.className==='small-mono')[0];seen.add(text(sid)); }
  const next=all(root,n=>n.tagName==='button'&&text(n)==='下一页')[0];
  assert.equal(next.disabled,page===402,'Only last page should disable Next');
}
assert.equal(seen.size,10038,'Pagination must expose every unique trajectory exactly once');
api.state({offline:'1'});root=new Element('main');api.renderTraces(root,api.data.traces);assert(text(root).includes('27 条匹配'));
api.state({traceq:'django-15315'});root=new Element('main');api.renderTraces(root,api.data.traces);assert(text(root).includes('swebench:django__django-15315'));
const hostile='bash("<script>alert(1)</script>") # <img src=x>\n';assert.equal(text(api.highlightPython(hostile,[{func:'bash'}])),hostile);assert.equal(all(api.highlightPython(hostile,[{func:'bash'}]),n=>n.tagName==='script'||n.tagName==='img').length,0);
(async()=>{
  for(const sid of api.data.manifest.snapshot_sessions) {const result=await api.loadEvidence(sid,'4');assert.equal(result.record.mode,'snapshot');assert(result.record.spans.length);}
  const missing=api.data.traces.find(t=>!api.data.manifest.snapshot_sessions.includes(t.session_id));
  const count=requests.length;assert.equal((await api.loadEvidence(missing.session_id)).record,null);assert.equal(requests.length,count,'Unavailable offline logs should not trigger a failing request');
  assert(requests.every(url=>url.startsWith('data/evidence/')),'Offline mode must not call raw APIs');
  for(const [file] of [['poster_fig1_audit_alignment.png'],['poster_fig2_deconfounding_ood.png'],['poster_fig3_ablation_baselines.png'],['poster_fig4_stable_rules.png']])assert(fs.existsSync(path.join(dist,'assets/figures',file)));
  console.log(`PASS: ${renders} rule details; 5 AST samples preserve exact code; filters; 402 pages cover 10,038 unique traces; 27 snapshots; safe highlighting; offline fallback; poster assets.`);
})().catch(e=>{console.error(e);process.exitCode=1;});
