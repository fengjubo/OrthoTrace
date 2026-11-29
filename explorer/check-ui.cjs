const fs=require('fs'),vm=require('vm'),path=require('path');const base=__dirname;
class Element {
 constructor(tag){this.tagName=tag;this.children=[];this.attrs={};this.style={};this.className='';this.classList={toggle(){}};}
 append(...nodes){this.children.push(...nodes);}
 setAttribute(k,v){this.attrs[k]=v;if(k==='class')this.className=v;}
 removeAttribute(k){delete this.attrs[k];}
 addEventListener(){}
 replaceChildren(...nodes){this.children=nodes;}
 querySelector(sel){const walk=n=>{if(sel[0]==='.'&&String(n.className).split(' ').includes(sel.slice(1)))return n;for(const c of n.children||[]){const x=walk(c);if(x)return x;}return null;};return walk(this);}
}
global.Node=Element;global.document={createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),createTextNode:t=>{const e=new Element('#text');e.textContent=t;return e;}};
let source=fs.readFileSync(path.join(base,'dist/app.js'),'utf8');source=source.replace('boot();\n})();','globalThis.check={data,state:v=>{state=v},renderMap,renderPatterns,renderCompare,paintEvidence,patternPositions,pairGroups,loadEvidence};\n})();');vm.runInThisContext(source);
for(const [key,file]of [['overview','overview'],['traces','traces'],['patterns','patterns'],['manifest','evidence_manifest']])check.data[key]=JSON.parse(fs.readFileSync(path.join(base,`dist/data/${file}.json`)));
const ts=check.data.traces;
for(const [name,fn]of [['map',check.renderMap],['patterns',check.renderPatterns],['compare',check.renderCompare]]){check.state({view:name});console.time(name);fn(new Element('main'),ts);console.timeEnd(name);}
check.state({view:'patterns',q:'no-such-action-999'});check.renderPatterns(new Element('main'),ts);
check.state({view:'patterns',rank:'simple'});check.renderPatterns(new Element('main'),ts);
check.state({view:'compare',match:'harness'});check.renderCompare(new Element('main'),ts);
for(const fn of [check.renderMap,check.renderPatterns,check.renderCompare])fn(new Element('main'),[]);
for(const p of check.data.patterns){check.state({view:'patterns',pattern:p.id});check.renderPatterns(new Element('main'),ts);}
const id=check.data.manifest.snapshot_sessions[0];const record=JSON.parse(fs.readFileSync(path.join(base,`dist/data/evidence/${id}.json`)));check.state({view:'evidence',session:id});check.paintEvidence(new Element('main'),id,{record});check.state({view:'evidence',session:id,step:'99999'});check.paintEvidence(new Element('main'),id,{record});
check.state({view:'evidence',session:id,step:'1'});check.paintEvidence(new Element('main'),id,{record:{...record,mode:'local'},exact:{output:'raw span'}});
const p=check.data.patterns.find(x=>x.family==='subsequence');const positions=check.patternPositions({session_id:'unlisted',actions:p.tokens.flatMap(x=>[x,'GAP'])},p);if(positions.size!==p.tokens.length)throw Error('Subsequence highlighting mismatch');
console.log('PASS: every published pattern detail, both comparability modes, empty scopes, snapshot/local evidence, ordered-subsequence matching.');

for(const fixed of ['model','harness'])for(const g of check.pairGroups(ts,fixed)){if(!g.runs.every(t=>t.task_group===g.task&&String(t[fixed])===g.fixed))throw Error('Invalid comparable group');if(!g.runs.some(t=>t.success)||!g.runs.some(t=>!t.success))throw Error('Missing opposite outcome');}
console.log('PASS: exact task plus requested fixed model/harness group invariants.');
