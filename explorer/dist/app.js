/* OrthoTrace Visual Analytics Explorer — zero external dependencies. Research values loaded from data/. */
'use strict';
(() => {
const $ = (s, root=document) => root.querySelector(s);
const E = (tag, attrs={}, ...children) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'value') e.value = v;
    else if (k === 'checked') e.checked = !!v;
    else if (k === 'disabled' || k === 'hidden') e[k] = !!v;
    else e.setAttribute(k, String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === undefined || c === null || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
};
const S = (tag, attrs={}, ...children) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
};
const fmt = n => Number.isFinite(Number(n)) && n !== null && n !== '' ? Number(n).toLocaleString(undefined, { maximumFractionDigits: 2 }) : '—';
const num = n => n !== null && n !== undefined && n !== '' && Number.isFinite(Number(n)) ? Number(n) : null;
const pct = (n, digits=1) => num(n) === null ? '—' : `${(Number(n) * 100).toFixed(digits)}%`;
const effect = n => num(n) === null ? '—' : `${n > 0 ? '+' : ''}${(n * 100).toFixed(1)} pp`;
const str = v => v === null || v === undefined ? 'Not recorded' : typeof v === 'object' ? JSON.stringify(v) : String(v);
const unique = xs => [...new Set(xs.filter(x => x !== undefined && x !== null && x !== ''))].sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));

const BENCH_NAMES = {
  appworld: 'AppWorld',
  browsecompplus: 'BrowseComp+',
  swebench: 'SWE-bench',
  tau2_airline: 'Tau2 Airline',
  tau2_retail: 'Tau2 Retail',
  tau2_telecom: 'Tau2 Telecom',
};
const MODEL_NAMES = {
  'gpt-5.2-2025-12-11': 'GPT-5.2',
  'gemini-3-pro-preview': 'Gemini 3 Pro',
  'claude-opus-4-5': 'Claude Opus 4.5',
  'DeepSeek-V3.2': 'DeepSeek-V3.2',
  'Kimi-K2.5': 'Kimi-K2.5',
};
const prettyBench = b => BENCH_NAMES[b] || str(b);
const prettyModel = m => MODEL_NAMES[m] || str(m);

// Semantic color palette matched to the 8 publication figures
const ACTION_COLORS = {
  retrieve: '#0f766e',
  search: '#0f766e',
  read: '#1f9d8f',
  code: '#3b6e96',
  code_inspect: '#4e79a7',
  code_edit: '#0f766e',
  code_test: '#c98a2c',
  code_diff: '#0f766e',
  code_exec_script: '#2563eb',
  code_other: '#7c6a9a',
  code_text: '#587fa1',
  prim: '#b83a2d',
  modify: '#c98a2c',
  access: '#7c6a9a',
  auth: '#7c6a9a',
  api_error: '#c8553d',
  missing_output: '#b45348',
  finish: '#162b3a',
  text: '#8899a6',
  communicate: '#4c9386',
  plan: '#6b8e23',
  other_tool: '#7f8c9a',
};
const fallbackColors = ['#4b8298', '#4c9f8c', '#b19363', '#7c8fa5', '#9b7d9c', '#6c9aa5', '#b47968'];
function colorFor(action) {
  const k = String(action || '');
  if (ACTION_COLORS[k]) return ACTION_COLORS[k];
  let h = 0;
  for (const c of k) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return fallbackColors[h % fallbackColors.length];
}

const data = { overview: {}, traces: [], patterns: [], manifest: {}, v2: null, errors: [] };
const allowedViews = ['map', 'patterns', 'compare', 'evidence', 'v2', 'traces'];
let state = {}, evidenceRequest = 0;
let playbackTimer = null;
function stopPlayback() {
  if (playbackTimer) {
    clearTimeout(playbackTimer);
    playbackTimer = null;
  }
}

const ACTION_ZH = {
  search: '搜索',
  read: '精读',
  retrieve: '检索',
  modify: '修改状态',
  code: '写代码',
  code_inspect: '读代码',
  code_edit: '改代码',
  code_test: '跑测试',
  code_diff: '查Diff',
  code_exec_script: '跑脚本',
  code_other: '代码操作',
  code_text: '黑盒代码',
  api_error: 'API报错',
  missing_output: '无返回',
  communicate: '沟通确认',
  other_tool: '业务工具',
  text: '文本思考',
  finish: '提交结束',
  plan: '规划',
  auth: '鉴权',
  access: '访问',
  prim: '推进原语',
};
const actionZh = a => ACTION_ZH[String(a || '')] || String(a || '');

const FLIGHT_PRESETS = [
  {
    id: '33b8f9e350cf_71151f69',
    badge: '盲搜翻车',
    tag: 'BrowseComp+ #524 · DeepSeek-V3.2 · 14 步',
    blurb: '连续检索却不精读，风险分一路攀升',
    tone: 'coral',
  },
  {
    id: '8eafd208fd5d_f1f39a4f',
    badge: '同题逆袭',
    tag: 'BrowseComp+ #524 · 同题同模型 · 15 步',
    blurb: '检索后及时精读核验，风险分稳步转绿',
    tone: 'teal',
  },
  {
    id: '33b8f9e350cf_f190ce27',
    badge: '连环报错',
    tag: 'BrowseComp+ #714 · DeepSeek-V3.2 · 11 步',
    blurb: '盲搜叠加连续 3 步 API 报错，高危预警',
    tone: 'coral',
  },
  {
    id: '76ffe9f5cfd9_623a90dc',
    badge: '模范生闭环',
    tag: 'Tau2 Retail · GPT-5.2 · AST 解包 13 步',
    blurb: '检索→精读→沟通→修改完整闭环，满分安全',
    tone: 'teal',
  },
];

function matchRuleOnPrefix(seq, rule) {
  const toks = rule.tokens || [];
  const fam = rule.family;
  if (fam === 'prim' || !toks.length) return false;
  if (fam === 'unigram') return seq.includes(toks[0]);
  if (fam === 'ngram') {
    const k = toks.length;
    for (let i = 0; i <= seq.length - k; i++) {
      let ok = true;
      for (let j = 0; j < k; j++) {
        if (seq[i + j] !== toks[j]) { ok = false; break; }
      }
      if (ok) return true;
    }
    return false;
  }
  if (fam === 'subsequence') {
    let j = 0;
    for (let i = 0; i < seq.length; i++) {
      if (seq[i] === toks[j]) {
        j++;
        if (j === toks.length) return true;
      }
    }
    return false;
  }
  return false;
}

function evaluateTraceTrajectory(seq, rules) {
  const timeline = [];
  const firstHitStep = new Map();
  for (let k = 1; k <= seq.length; k++) {
    const prefix = seq.slice(0, k);
    const hits = [];
    let score = 0;
    for (const r of rules) {
      if (matchRuleOnPrefix(prefix, r)) {
        hits.push(r);
        score += Number(r.mean_weight_selected || 0);
        if (!firstHitStep.has(r.feature)) firstHitStep.set(r.feature, k);
      }
    }
    timeline.push({ step: k, action: seq[k - 1], score, hits });
  }
  return { timeline, firstHitStep };
}

function resolveFlightTrace(sessionId) {
  const astSample = (data.v2?.ast_samples || []).find(s => s.session_id === sessionId);
  const rawTrace = data.traces.find(t => t.session_id === sessionId);
  if (astSample && Array.isArray(astSample.v2_sequence) && astSample.v2_sequence.length) {
    return {
      session_id: astSample.session_id,
      benchmark: astSample.benchmark,
      task_group: astSample.task_group,
      model: astSample.model,
      harness: astSample.harness,
      success: !!astSample.success,
      score: astSample.score,
      actions: astSample.v2_sequence,
      isAstUnpacked: true,
      v1Length: (astSample.v1_sequence || []).length,
    };
  }
  if (rawTrace) {
    return {
      session_id: rawTrace.session_id,
      benchmark: rawTrace.benchmark,
      task_group: rawTrace.task_group,
      model: rawTrace.model,
      harness: rawTrace.harness,
      success: outcome(rawTrace) === 'success',
      score: rawTrace.score,
      actions: Array.isArray(rawTrace.actions) ? rawTrace.actions : [],
      isAstUnpacked: false,
      v1Length: 0,
    };
  }
  return null;
}

function loadInFlightRecorder(sessionId) {
  navigate('v2', { fr: sessionId, jump: 'flight-recorder' });
}

const titles = {
  map: [
    '01 · GLOBAL BEHAVIORAL OVERVIEW',
    'From agent actions\nto observable behavior.',
    'Explore directly-follows coarse action transitions across 10,038 audited trajectories, then click any edge or finding to drill into patterns and raw traces.',
    'Behavior Map',
  ],
  patterns: [
    '02 · CONTEXT-AWARE PATTERN LIBRARY',
    'Patterns gain meaning\ninside their context.',
    'Inspect pooled vs. dual-axis adjusted associations across 303 real patterns, spot Simpson’s Paradox sign reversals, and focus on the 13 internally replicated motifs.',
    'Pattern Library',
  ],
  compare: [
    '03 · COMPARABLE TRAJECTORIES',
    'Same task. Shared context.\nDifferent outcomes.',
    'Compare opposite-outcome runs while holding the original task and one execution axis (model or harness) strictly fixed, with pattern hit highlighting.',
    'Compare Runs',
  ],
  evidence: [
    '04 · VERIFIABLE SOURCE RECORD',
    'Follow every observation\nback to its evidence.',
    'Inspect original OpenTelemetry chat spans, span-ID-linked tool arguments/feedback, and exact Parquet row locators without heuristic guesswork.',
    'Source Evidence',
  ],
  v2: [
    '05 · V2 DECONFOUNDED RULES & AST ALIGNMENT',
    'v2 稳定规则与\nAST 跨框架对照。',
    '浏览 3 个任务隔离种子下零符号冲突的 27 条 Relaxed FE-Sparse (|S|=30) 稳定规则并一键联动原始轨迹 Span，同时左右并排对比 smolagents_code 原始 Python 代码块与 AST 抽取出的标准动作序列。',
    'v2 稳定规则与 AST 对照',
  ],
};

const CURATED_PAIRS = [
  {
    label: 'BrowseComp+: Document grounding vs. snippet-only',
    params: { match: 'harness', task: 'browsecompplus:1020', fixed: 'openai_solo', left: '4fad8197a4ef_4580211e', right: 'f08e7795ae73_8466ec86', pattern: 'e8a559d0f6b3' },
  },
  {
    label: 'SWE-bench: django-15315 (exit-0 semantic boundary)',
    params: { match: 'harness', task: 'swebench:django__django-15315', fixed: 'tool_calling', left: '85f3f982da8d_f29ceb6e', right: 'c0d1d84c7898_76b4d7a8', pattern: 'b19b2a19fc81' },
  },
  {
    label: 'AppWorld: Similar coarse sequence, divergent score',
    params: { match: 'model', task: 'appworld:0de03ea_2', fixed: 'gemini-3-pro-preview', left: '56c19f19c4f2_2d1988ca', right: 'cfc3d70e7f3c_69a30ef9', pattern: '' },
  },
];

const outcome = t => t.success === true || t.success === 1 ? 'success' : t.success === false || t.success === 0 ? 'failure' : 'unknown';
const outcomeLabel = t => ({ success: 'Success', failure: 'Failure', unknown: 'Unknown' })[outcome(t)];
const scoped = () => data.traces.filter(t =>
  (!state.benchmark || String(t.benchmark) === state.benchmark) &&
  (!state.model || String(t.model) === state.model) &&
  (!state.harness || String(t.harness) === state.harness) &&
  (!state.outcome || outcome(t) === state.outcome)
);

function readState() {
  const p = new URLSearchParams(location.hash.replace(/^#/, ''));
  state = Object.fromEntries(p);
  if (!allowedViews.includes(state.view)) state.view = 'v2';
  if (!state.rank) state.rank = 'simple';
}
function update(patch, { replace = false } = {}) {
  for (const [k, v] of Object.entries(patch)) {
    if (v === null || v === undefined || v === '') delete state[k];
    else state[k] = String(v);
  }
  const next = new URLSearchParams(state).toString();
  if (location.hash.slice(1) === next) { render(); return; }
  if (replace) { history.replaceState(null, '', `#${next}`); render(); }
  else location.hash = next;
}
function navigate(view, patch = {}) {
  update({ view, ...patch });
  if (typeof window !== 'undefined' && window.scrollTo) window.scrollTo({ top: 0, behavior: 'instant' });
}

function button(text, fn, kind = 'secondary', extra = {}) {
  return E('button', { class: `button ${kind}`, type: 'button', onclick: fn, ...extra }, text);
}
function badge(text, kind = 'neutral') { return E('span', { class: `badge ${kind}` }, text); }
function statusBadge(t) { return E('span', { class: `outcome ${outcome(t)}` }, outcomeLabel(t)); }
function notice(text, kind = '') { return E('div', { class: `notice ${kind}` }, text); }
function empty(title, description) { return E('div', { class: 'empty' }, E('strong', {}, title), description); }
function panel(title, desc, body, tail) {
  return E('section', { class: 'panel' },
    E('div', { class: 'panel-head' }, E('div', {}, E('h2', {}, title), desc ? E('p', {}, desc) : null), tail),
    body);
}
function makeSelect(options, value, fn, placeholder, ariaLabel) {
  const el = E('select', { onchange: e => fn(e.target.value), ...(ariaLabel ? { 'aria-label': ariaLabel } : {}) });
  if (placeholder !== undefined) el.append(E('option', { value: '' }, placeholder));
  for (const item of options) {
    const v = typeof item === 'object' ? item.value : item;
    el.append(E('option', { value: v }, typeof item === 'object' ? item.label : v));
  }
  el.value = value ?? '';
  return el;
}
function label(text, control) { return E('label', {}, text, control); }
function jsonBlock(obj) { return E('pre', { class: 'code-block' }, JSON.stringify(obj, null, 2) ?? 'No value recorded.'); }
function downloadJSON(obj, name) {
  const u = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }));
  const a = E('a', { href: u, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}
function traceLink(t, text) {
  return E('button', { class: 'table-link', type: 'button', onclick: () => navigate('evidence', { session: t.session_id, step: null }) }, text || t.session_id);
}
function traceTable(traces, limit = 8) {
  if (!traces.length) return empty('No trajectories in this scope', 'Broaden the dataset scope filters to inspect recorded sessions.');
  return E('div', { class: 'table-scroll' },
    E('table', {},
      E('thead', {}, E('tr', {}, ...['Session ID', 'Task group', 'Audited model', 'Harness', 'Outcome', 'Events'].map(x => E('th', { scope: 'col' }, x)))),
      E('tbody', {}, ...traces.slice(0, limit).map(t => E('tr', {},
        E('td', {}, traceLink(t)),
        E('td', {}, str(t.task_group)),
        E('td', {}, prettyModel(t.model)),
        E('td', {}, str(t.harness)),
        E('td', {}, statusBadge(t)),
        E('td', {}, fmt(t.actions?.length ?? t.n_spans))
      )))
    )
  );
}
function metric(title, value, detail, kind = '') {
  return E('div', { class: `metric ${kind}` },
    E('div', { class: 'metric-label' }, title),
    E('div', { class: 'metric-value' }, value),
    E('div', { class: 'metric-detail' }, detail));
}

let lightboxFocus = null;
function openLightbox(fig) {
  lightboxFocus = document.activeElement;
  const lb = $('#lightbox');
  if (!lb) return;
  $('#lightbox-title').textContent = fig.title || 'Research Figure';
  $('#lightbox-caption').textContent = fig.caption || '';
  const img = $('#lightbox-img');
  img.src = fig.path;
  img.alt = fig.title || 'Research Figure';
  lb.hidden = false;
  document.body.style.overflow = 'hidden';
  $('#lightbox-close').focus();
}
function closeLightbox() {
  const lb = $('#lightbox');
  if (lb) lb.hidden = true;
  document.body.style.overflow = '';
  lightboxFocus?.focus();
}

function setupFilters() {
  for (const key of ['benchmark', 'model', 'harness']) {
    const el = $(`#filter-${key}`);
    for (const v of unique(data.traces.map(t => t[key]))) {
      const txt = key === 'benchmark' ? prettyBench(v) : key === 'model' ? prettyModel(v) : v;
      el.append(E('option', { value: v }, txt));
    }
    el.addEventListener('change', e => update({ [key]: e.target.value }));
  }
  $('#filter-outcome').addEventListener('change', e => update({ outcome: e.target.value }));
  $('#reset-filters').addEventListener('click', () => update({ benchmark: null, model: null, harness: null, outcome: null, edge: null }));
  const lbClose = $('#lightbox-close');
  const lb = $('#lightbox');
  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lb) lb.addEventListener('click', e => { if (e.target === lb) closeLightbox(); });
  if (typeof window !== 'undefined') window.addEventListener('keydown', e => { if (e.key === 'Escape') closeLightbox(); if (e.key === 'Tab' && !$('#lightbox').hidden) { e.preventDefault(); $('#lightbox-close').focus(); } });
}

function render() {
  if (!data.traces.length && data.errors.some(x => x.file === 'traces.json')) return;
  stopPlayback();
  const view = state.view || 'v2';
  const [eyebrow, title, description, short] = titles[view];
  $('#page-eyebrow').textContent = eyebrow;
  $('#page-title').replaceChildren(...title.split('\n').flatMap((x, i) => i ? [E('br'), x] : [x]));
  $('#page-description').textContent = description;
  $('#view-breadcrumb').textContent = short;
  document.title = `${short} · OrthoTrace`;
  for (const a of document.querySelectorAll('nav a')) {
    a.classList.toggle('active', a.dataset.view === view);
    if (a.dataset.view === view) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  for (const k of ['benchmark', 'model', 'harness', 'outcome']) $(`#filter-${k}`).value = state[k] || '';
  const ts = scoped();
  $('#scope-count').textContent = `${fmt(ts.length)} / ${fmt(data.traces.length)} 条轨迹`;
  const isHome = view === 'v2';
  const headingEl = $('#page-heading');
  const filterEl = $('#filter-panel');
  const tourEl = $('#demo-tour');
  if (headingEl) headingEl.hidden = isHome;
  if (filterEl) filterEl.hidden = isHome || view === 'evidence';
  if (tourEl) tourEl.hidden = isHome;
  if (!isHome) renderTour();
  const content = $('#view-content');
  content.replaceChildren();
  if (data.errors.length) content.append(notice(data.errors.map(x => `${x.file}: ${x.error}`).join(' · '), 'warning'));
  if (view === 'map') renderMap(content, ts);
  else if (view === 'patterns') renderPatterns(content, ts);
  else if (view === 'compare') renderCompare(content, ts);
  else if (view === 'v2') renderV2Lab(content, ts);
  else if (view === 'traces') renderTraces(content, ts);
  else renderEvidence(content, ts);
  if (state.jump && typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(() => document.getElementById?.(state.jump)?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
  }
}

function transitions(ts) {
  const nodes = new Map(), edges = new Map();
  let total = 0;
  for (const t of ts) {
    const a = Array.isArray(t.coarse) ? t.coarse : [];
    for (const n of a) nodes.set(String(n), (nodes.get(String(n)) || 0) + 1);
    for (let i = 1; i < a.length; i++) {
      const key = JSON.stringify([String(a[i - 1]), String(a[i])]);
      edges.set(key, (edges.get(key) || 0) + 1);
      total++;
    }
  }
  return {
    nodes,
    edges: [...edges].map(([key, count]) => ({ key, from: JSON.parse(key)[0], to: JSON.parse(key)[1], count })).sort((a, b) => b.count - a.count),
    total,
  };
}

function graphLabel(key) {
  const words = String(key).replace(/_/g, ' ').split(' ');
  if (words.length > 1 && key.length > 9) {
    return S('text', { 'text-anchor': 'middle' }, S('tspan', { x: 0, y: -3 }, words[0]), S('tspan', { x: 0, y: 11 }, words.slice(1).join(' ')));
  }
  return S('text', { 'text-anchor': 'middle', y: 4, ...(key.length > 10 ? { style: 'font-size:9.8px' } : {}) }, key);
}

function renderGraph(agg) {
  const wrap = E('div', { class: 'graph-wrap' });
  if (!agg.edges.length) {
    wrap.append(empty('No mapped transitions', 'This scope contains no adjacent coarse action pairs.'));
    return wrap;
  }
  const edges = agg.edges.slice(0, 24);
  const keys = unique(edges.flatMap(e => [e.from, e.to]));
  const w = 780, cx = 390, cy = 235, rx = 250, ry = 152;
  const positions = new Map(keys.map((k, i) => {
    const angle = -Math.PI / 2 + i * 2 * Math.PI / keys.length;
    return [k, { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry }];
  }));
  const svg = S('svg', { viewBox: `0 -36 ${w} 510`, role: 'img', 'aria-label': `Directed graph of top ${edges.length} coarse action transitions` });
  const defs = S('defs');
  defs.append(
    S('marker', { id: 'arrow', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '4.5', markerHeight: '4.5', orient: 'auto-start-reverse' }, S('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#7693a8' })),
    S('marker', { id: 'arrow-active', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '4.8', markerHeight: '4.8', orient: 'auto-start-reverse' }, S('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#0f766e' }))
  );
  svg.append(defs);

  for (const edge of [...edges].reverse()) {
    const a = positions.get(edge.from), b = positions.get(edge.to);
    const isSel = state.edge === edge.key;
    let d;
    if (edge.from === edge.to) {
      d = `M ${a.x - 16} ${a.y - 26} C ${a.x - 56} ${a.y - 88}, ${a.x + 56} ${a.y - 88}, ${a.x + 16} ${a.y - 26}`;
    } else {
      const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy), r = 38;
      const sx = a.x + dx / len * r, sy = a.y + dy / len * r, tx = b.x - dx / len * r, ty = b.y - dy / len * r;
      d = `M ${sx} ${sy} Q ${(a.x + b.x) / 2 - dy * 0.14} ${(a.y + b.y) / 2 + dx * 0.14} ${tx} ${ty}`;
    }
    const path = S('path', {
      d,
      class: `graph-edge${isSel ? ' selected' : ''}`,
      'stroke-width': Math.max(1.2, Math.sqrt(edge.count / edges[0].count) * 7.5),
      opacity: state.edge ? (isSel ? 1 : 0.14) : (0.20 + 0.52 * edge.count / edges[0].count),
      'marker-end': isSel ? 'url(#arrow-active)' : 'url(#arrow)',
      tabindex: '0',
      role: 'button',
      'aria-label': `${edge.from} to ${edge.to}: ${fmt(edge.count)} transitions (${pct(edge.count / agg.total)})`,
    });
    path.append(S('title', {}, `${edge.from} → ${edge.to}\n${fmt(edge.count)} transitions · ${pct(edge.count / agg.total)}`));
    path.addEventListener('click', () => update({ edge: isSel ? null : edge.key }));
    path.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); update({ edge: isSel ? null : edge.key }); } });
    svg.append(path);
  }
  for (const key of keys) {
    const p = positions.get(key), g = S('g', { class: 'graph-node', transform: `translate(${p.x},${p.y})` });
    g.append(
      S('circle', { r: 36, style: `stroke:${colorFor(key)}` }),
      graphLabel(key),
      S('text', { class: 'count-label', 'text-anchor': 'middle', y: 50 }, `${fmt(agg.nodes.get(key))}`),
      S('title', {}, `${key}: ${fmt(agg.nodes.get(key))} events`)
    );
    svg.append(g);
  }
  wrap.append(svg);
  return wrap;
}

function renderMap(root, ts) {
  const known = ts.filter(t => outcome(t) !== 'unknown');
  const success = ts.filter(t => outcome(t) === 'success').length;
  const repCount = data.patterns.filter(p => p.status === 'internally replicated').length;
  root.append(E('section', { class: 'metrics', 'aria-label': 'Current scope statistics' },
    metric('Recorded sessions', fmt(ts.length), `${fmt(unique(ts.map(t => t.task_group)).length)} disjoint tasks in scope`),
    metric('Full-task success rate', known.length ? pct(success / known.length) : '—', 'Audited score == 1 criterion', 'teal'),
    metric('Internally replicated', `${fmt(repCount)} / ${fmt(data.patterns.length)}`, '2 behavioral families (all success-enriched)', 'blue'),
    metric('Metadata corrections', fmt(data.overview.model_corrections), '482 root-model + 622 outcome fixes')));

  const agg = transitions(ts);
  const graph = panel(
    'Coarse behavior transition map',
    'Directly-follows transitions across selected sessions. Click any edge or top transition row to filter supporting trajectories below.',
    renderGraph(agg),
    badge('DIRECTLY-FOLLOWS LOG', 'blue')
  );
  graph.append(E('div', { class: 'graph-caption' },
    E('span', {}, `Top 24 transitions · ${fmt(agg.total)} adjacent pairs · edge width scales with frequency`),
    state.edge ? button('Clear selected edge', () => update({ edge: null }), 'secondary small') : E('span', {}, 'Click any arrow to inspect matching runs')
  ));

  const transitionItems = agg.edges.slice(0, 6).map(e => {
    const isSel = state.edge === e.key;
    return E('button', {
      type: 'button',
      class: `transition-btn${isSel ? ' selected' : ''}`,
      onclick: () => update({ edge: isSel ? null : e.key }),
    },
      E('span', { class: 'transition-name' }, `${e.from} → ${e.to}`),
      E('span', { class: 'transition-value' }, `${pct(e.count / agg.total)} (${fmt(e.count)})`),
      E('div', { class: 'bar-track' }, E('div', { class: 'bar-fill', style: `width:${e.count / (agg.edges[0]?.count || 1) * 100}%` }))
    );
  });

  const findings = [
    {
      tag: 'FINDING 01 · SIMPSON’S REVERSAL',
      text: '57.1% of candidate patterns (173/303) weaken >50% or flip sign under Task + Model control. 8 of 11 replicated retrieval motifs look like failure cues globally (OR 1.20–1.89) yet strongly track success within comparable tasks.',
      cta: 'Inspect 13 replicated patterns →',
      fn: () => navigate('patterns', { status: 'replicated' }),
    },
    {
      tag: 'FINDING 02 · DUAL-AXIS CONTEXT CONTROL',
      text: 'Full CAB achieves 100% Top-10 held-out direction replication and 0.550 / 0.583 pair concordance vs. 6.7% and 0.509 / 0.490 for Global OR. Refitted unordered action counts remain a competitive baseline.',
      cta: 'Compare opposite-outcome runs →',
      fn: () => navigate('compare', CURATED_PAIRS[0].params),
    },
    {
      tag: 'FINDING 03 · SEMANTIC & CONFOUNDING BOUNDARY',
      text: 'Strong joint confounding can produce 100% held-out replication on 97.5% spurious cues, and SWE-bench exit code 0 can indicate bug reproduction rather than resolution.',
      cta: 'Open django-15315 raw spans →',
      fn: () => navigate('evidence', { session: '85f3f982da8d_f29ceb6e', step: '4' }),
    },
  ];
  const insightItems = findings.map(f => E('div', { class: 'insight' },
    E('div', { class: 'insight-head' },
      E('span', { class: 'insight-number' }, f.tag),
      E('button', { type: 'button', class: 'inline-link', onclick: f.fn }, f.cta)
    ),
    E('p', {}, f.text)
  ));

  const right = E('div', {},
    panel('Most frequent transitions', 'Click a transition bar to filter supporting trajectories.', E('div', { class: 'panel-body transition-list' }, ...transitionItems)),
    E('div', { class: 'section-gap' }, panel('Key empirical takeaways', 'Jump directly from high-level findings to underlying evidence.', E('div', { class: 'panel-body' }, ...insightItems)))
  );
  root.append(E('div', { class: 'grid-main' }, graph, right));

  let matching = ts, subtitle = 'Real sessions in the current scope. Click any Session ID to open raw OpenTelemetry spans.';
  if (state.edge) {
    try {
      const [a, b] = JSON.parse(state.edge);
      matching = ts.filter(t => t.coarse?.some((v, i) => i > 0 && String(t.coarse[i - 1]) === a && String(v) === b));
      subtitle = `Filtered by transition ${a} → ${b}: ${fmt(matching.length)} matching real sessions.`;
    } catch { state.edge = ''; }
  }
  const showAll = state.limit === '25';
  const actions = E('div', { class: 'actions-row' },
    matching.length > 8 ? button(showAll ? 'Show 8 rows' : 'Show 25 rows', () => update({ limit: showAll ? null : '25' }, { replace: true }), 'secondary small') : null,
    state.edge ? button('Clear transition', () => update({ edge: null }), 'secondary small') : button('Compare outcomes', () => navigate('compare'), 'secondary small')
  );
  root.append(E('section', { class: 'section-gap' },
    E('div', { class: 'section-intro' }, E('div', {}, E('h2', {}, state.edge ? 'Supporting trajectories' : 'Explore recorded trajectories'), E('p', {}, subtitle)), actions),
    E('div', { class: 'panel' }, traceTable(matching, showAll ? 25 : 8))));

  const methods = (data.overview.method_summary || []).filter(x => typeof x === 'object');
  if (methods.length) {
    const names = { cab: 'Full CAB', cab_lite: 'CAB Lite', dual_adjusted: 'Simple Dual Adjusted', global_or: 'Global Odds Ratio', no_consistency: 'CAB w/o Consistency', support: 'Support Ranking', task_only: 'Task-Only Stratified' };
    root.append(E('section', { class: 'panel section-gap' },
      E('div', { class: 'panel-head' },
        E('div', {},
          E('h2', {}, 'Published benchmark: fair common-direction ranking (Top-10)'),
          E('p', {}, '9,369 trajectories (≥3 calls), 3 task-disjoint splits, finish excluded, shared Task+Model direction calibration. Scope filters do not refit this table.')
        ),
        badge('3-SPLIT MEAN', 'teal')
      ),
      E('div', { class: 'table-scroll' }, E('table', {},
        E('thead', {}, E('tr', {}, ...['Method', 'Task + Model Concordance', 'Task + Harness Concordance', 'Direction Replication', 'Strong Replication'].map(x => E('th', { scope: 'col' }, x)))),
        E('tbody', {}, ...methods.map(m => E('tr', { class: m.method === 'cab' || m.method === 'dual_adjusted' ? 'row-highlight' : '' },
          E('td', {}, names[m.method] || m.method),
          E('td', {}, num(m.task_model) === null ? '—' : Number(m.task_model).toFixed(3)),
          E('td', {}, num(m.task_harness) === null ? '—' : Number(m.task_harness).toFixed(3)),
          E('td', {}, pct(m.replication)),
          E('td', {}, pct(m.strong_replication))
        )))
      ))
    ));
  }

  if (data.overview.figures?.length) {
    const figures = data.overview.figures.filter(f => f.path && !String(f.path).includes('..') && !/^(https?:|javascript:)/i.test(f.path));
    root.append(
      E('section', { class: 'section-gap' },
        E('div', { class: 'section-intro' },
          E('div', {}, E('h2', {}, 'Publication figure gallery'), E('p', {}, 'Click any figure to inspect in full resolution. Semi-synthetic boundary validation (Fig. 6) is strictly isolated from real exploration views.')),
          badge('8 FIGURES · CLICK TO ZOOM', 'blue')
        ),
        E('div', { class: 'figure-grid' }, ...figures.map(f => {
          const figEl = E('figure', { tabindex: '0', role: 'button', onclick: () => openLightbox(f) },
            E('img', { src: f.path, alt: f.title || 'Research figure', loading: 'lazy' }),
            E('figcaption', {}, E('strong', {}, f.title || 'Research figure'), f.caption ? E('span', {}, f.caption) : null)
          );
          figEl.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openLightbox(f); } });
          return figEl;
        }))
      )
    );
  }
}

function isSignReversed(p) {
  return num(p.global_delta) !== null && num(p.tm_delta) !== null && (p.global_delta * p.tm_delta < 0);
}

function divBar(deltaVal, maxAbs = 0.35) {
  const n = num(deltaVal);
  if (n === null) return E('span', {}, '—');
  const mag = Math.min(1, Math.abs(n) / maxAbs) * 50;
  const fillStyle = n < 0 ? `left:${(50 - mag).toFixed(1)}%;width:${mag.toFixed(1)}%` : `left:50%;width:${mag.toFixed(1)}%`;
  return E('div', { class: 'divbar-wrap' },
    E('div', { class: 'divbar-track', 'aria-hidden': 'true' },
      E('div', { class: 'divbar-zero' }),
      E('div', { class: `divbar-fill ${n < 0 ? 'neg' : 'pos'}`, style: fillStyle })
    ),
    E('span', { style: `font-weight:650;color:${n < 0 ? 'var(--teal)' : n > 0 ? 'var(--coral)' : 'var(--muted)'}` }, effect(n))
  );
}

function renderPatterns(root, ts) {
  root.append(notice('Published full-cohort estimates are fixed audit statistics over the 10,038-trace corpus. Negative delta (−pp) = more prevalent in successful runs; positive delta (+pp) = more prevalent in failed runs. Scope filters restrict the observed examples below without refitting estimates.'));
  if (!data.patterns.length) { root.append(empty('No pattern data available', 'The pattern export is missing or empty.')); return; }

  const nRep = data.patterns.filter(p => p.status === 'internally replicated').length;
  const nCtx = data.patterns.filter(p => p.status === 'context-sensitive').length;
  const nExp = data.patterns.filter(p => p.status === 'exploratory').length;
  const nRev = data.patterns.filter(isSignReversed).length;
  const curStatus = state.status || 'all';

  root.append(E('div', { class: 'pill-bar', role: 'group', 'aria-label': 'Filter by audit status' },
    ...[
      { id: 'all', label: `All patterns (${data.patterns.length})`, cls: '' },
      { id: 'replicated', label: `★ Internally replicated (${nRep})`, cls: 'teal' },
      { id: 'reversed', label: `⇄ Sign-reversed / Simpson’s (${nRev})`, cls: '' },
      { id: 'context', label: `Context-sensitive (${nCtx})`, cls: '' },
      { id: 'exploratory', label: `Exploratory (${nExp})`, cls: '' },
    ].map(item => E('button', {
      type: 'button',
      class: `pill ${item.cls}${curStatus === item.id ? ' active' : ''}`,
      'aria-pressed': curStatus === item.id,
      onclick: () => update({ status: item.id === 'all' ? null : item.id }),
    }, item.label))
  ));

  const search = E('input', { type: 'search', placeholder: 'Search patterns, actions (e.g. search, code_edit), or hypotheses…', value: state.q || '', 'aria-label': 'Search pattern library' });
  search.addEventListener('input', e => {
    const start = e.target.selectionStart;
    update({ q: e.target.value }, { replace: true });
    const next = $('#pattern-search');
    if (next) { next.focus(); next.setSelectionRange(start, start); }
  });
  search.id = 'pattern-search';

  const families = unique(data.patterns.map(p => p.family));
  const query = (state.q || '').toLowerCase();
  const ps = data.patterns.filter(p => {
    if (curStatus === 'replicated' && p.status !== 'internally replicated') return false;
    if (curStatus === 'reversed' && !isSignReversed(p)) return false;
    if (curStatus === 'context' && p.status !== 'context-sensitive') return false;
    if (curStatus === 'exploratory' && p.status !== 'exploratory') return false;
    if (state.family && p.family !== state.family) return false;
    if (query && ![p.pattern, p.definition, p.interpretation, p.family, ...(p.tokens || [])].join(' ').toLowerCase().includes(query)) return false;
    return true;
  });

  const rankKey = (state.rank || 'simple') === 'simple' ? 'simple_score' : 'cab_score';
  ps.sort((a, b) => (num(b[rankKey]) ?? -Infinity) - (num(a[rankKey]) ?? -Infinity));

  root.append(E('div', { class: 'toolbar' },
    search,
    makeSelect(families, state.family, v => update({ family: v }), 'All families (N-gram + Subseq)', 'Pattern family'),
    makeSelect([{ value: 'simple', label: 'Rank: Simple Dual Adjusted' }, { value: 'cab', label: 'Rank: Full CAB' }], state.rank || 'simple', v => update({ rank: v }), undefined, 'Pattern ranking'),
    E('span', { class: 'meta' }, `${fmt(ps.length)} shown`)
  ));

  if (!ps.length) { root.append(empty('No matching patterns', 'Try clearing the search query or switching status filter pills.')); return; }

  let p = ps.find(x => String(x.id) === state.pattern) || ps[0];
  const list = E('div', { class: 'pattern-list', 'aria-label': 'Pattern results' }, ...ps.map(item => {
    const rev = isSignReversed(item);
    const tm = num(item.tm_delta);
    return E('button', {
      type: 'button',
      class: `pattern-card${item === p ? ' selected' : ''}`,
      'aria-pressed': item === p,
      onclick: () => update({ pattern: item.id }),
    },
      E('div', { class: 'pattern-topline' },
        E('span', { class: 'pattern-family' }, item.family || 'pattern'),
        E('div', { class: 'pattern-badges' },
          rev ? badge('SIGN FLIP', 'coral') : null,
          badge(item.status || 'association', String(item.status).includes('replicat') ? 'teal' : 'neutral')
        )
      ),
      E('div', { class: 'pattern-title' }, item.pattern || item.tokens?.join(' → ') || item.id),
      E('p', {}, item.definition || 'No definition recorded.'),
      E('div', { class: 'pattern-meta' },
        E('span', {}, 'TM ', E('b', { class: tm < 0 ? 'good' : tm > 0 ? 'bad' : '' }, effect(item.tm_delta))),
        E('span', {}, 'TH ', E('b', { class: num(item.th_delta) < 0 ? 'good' : num(item.th_delta) > 0 ? 'bad' : '' }, effect(item.th_delta))),
        E('span', {}, 'Tasks ', E('b', {}, fmt(item.effective_tasks)))
      )
    );
  }));

  root.append(E('p', { class: 'caption ranking-caption' },
    `Ordered by ${(state.rank || 'simple') === 'simple' ? 'Simple Dual Adjusted score (min |Δ_TM|, |Δ_TH| when sign-aligned)' : 'Full CAB score (uncertainty lower bound × cross-context consistency × log support)'}.`
  ));
  root.append(E('div', { class: 'library-layout' }, list, patternDetail(p, ts)));
}

// Fixed color semantics: negative delta = success-enriched (teal); positive delta = failure-enriched (coral)
function effectCard(title, value, se, description) {
  const n = num(value);
  const cls = n === null ? '' : n < 0 ? 'success-enriched' : n > 0 ? 'failure-enriched' : '';
  const dirLabel = n === null ? '' : n < 0 ? 'Success-enriched' : n > 0 ? 'Failure-enriched' : 'Neutral';
  const sub = num(se) !== null ? `${dirLabel} · SE ${(se * 100).toFixed(1)} pp` : `${dirLabel}${description ? ' · ' + description : ''}`;
  return E('div', { class: `effect ${cls}` },
    E('span', {}, title),
    E('strong', {}, effect(value)),
    E('small', {}, sub)
  );
}

function patternDetail(p, ts) {
  const examples = (p.examples || []).filter(ex => ts.some(t => String(t.session_id) === String(ex.session_id)));
  const rev = isSignReversed(p);
  const detail = E('section', { class: 'panel' },
    E('div', { class: 'detail-heading' },
      E('div', { class: 'pattern-topline' },
        E('span', { class: 'pattern-family' }, `${p.family || 'pattern'} · ID ${p.id}`),
        E('div', { class: 'pattern-badges' },
          rev ? badge('SIMPSON’S SIGN REVERSAL', 'coral') : null,
          badge(p.status || 'observed association', String(p.status).includes('replicat') ? 'teal' : 'blue')
        )
      ),
      E('h2', {}, p.pattern || p.id),
      E('p', {}, p.definition || 'No definition recorded.'),
      E('div', { class: 'token-chain' }, ...(p.tokens || []).flatMap((t, i) => [
        i ? E('span', { class: 'chain-arrow', 'aria-hidden': 'true' }, p.family === 'subsequence' ? '⋯→' : '→') : null,
        E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(t)}` }, t)
      ]))
    ),
    E('div', { class: 'detail-section' },
      E('h3', {}, 'Pooled vs. dual-axis context-adjusted associations'),
      p.interpretation ? E('p', { class: 'caption', style: 'margin-top:0;margin-bottom:12px' }, `Interpretive hypothesis: ${p.interpretation}`) : null,
      E('div', { class: 'effect-grid' },
        effectCard('Global pooled (unadjusted)', p.global_delta, null, num(p.global_or) !== null ? `OR ${Number(p.global_or).toFixed(2)}` : ''),
        effectCard('Adjusted: Task + Model', p.tm_delta, p.tm_se),
        effectCard('Adjusted: Task + Harness', p.th_delta, p.th_se)
      ),
      rev ? E('div', { class: 'reversal-banner' },
        E('strong', {}, 'Confounding alert (Simpson’s Paradox): '),
        `Global pooled prevalence (${effect(p.global_delta)}, OR ${Number(p.global_or).toFixed(2)}) points in the opposite direction of within-context estimates (TM ${effect(p.tm_delta)}, TH ${effect(p.th_delta)}). Cross-benchmark difficulty skew distorts the unadjusted odds ratio.`
      ) : null,
      E('p', { class: 'caption' }, 'Delta = P(pattern | failure) − P(pattern | success) in percentage points (pp). Equal original-task weighting; standard errors clustered by original task.')
    ),
    E('div', { class: 'detail-section' },
      E('h3', {}, 'Stability, coverage & applicability scope'),
      E('div', { class: 'stat-pairs' },
        E('div', {}, E('span', {}, 'Min informative tasks'), E('strong', {}, fmt(p.effective_tasks))),
        E('div', {}, E('span', {}, 'Cross-context consistency'), E('strong', {}, num(p.context_consistency) === null ? str(p.context_consistency) : pct(p.context_consistency))),
        E('div', {}, E('span', {}, 'Replicated / eligible splits'), E('strong', {}, `${fmt(p.replicated_splits)} / ${fmt(p.eligible_splits)}`)),
        E('div', {}, E('span', {}, 'Selected in CAB Top-10 splits'), E('strong', {}, `${fmt(p.selected_splits)} / 3`))
      ),
      E('div', { class: 'domain-tags' }, ...(p.domains || []).map(x => badge(prettyBench(x), 'blue'))),
      E('p', { class: 'caption' }, p.caveat || 'Observational association within eligible contexts; internal replication does not establish causal attribution.')
    )
  );

  if (p.contexts?.length) {
    detail.append(E('div', { class: 'detail-section' },
      E('h3', {}, 'Subgroup task-adjusted associations'),
      E('p', { class: 'caption', style: 'margin-top:0;margin-bottom:10px' }, 'Task-matched failure-minus-success prevalence within each estimable benchmark, model, or harness subgroup (≥5 informative tasks).'),
      E('div', { class: 'table-scroll' }, E('table', {},
        E('thead', {}, E('tr', {}, ...['Axis', 'Subgroup', 'Task-adjusted Δ', 'SE', 'Tasks'].map(x => E('th', { scope: 'col' }, x)))),
        E('tbody', {}, ...p.contexts.map(c => E('tr', {},
          E('td', {}, badge(c.axis, c.axis === 'benchmark' ? 'blue' : 'neutral')),
          E('td', {}, c.axis === 'benchmark' ? prettyBench(c.group) : c.axis === 'model' ? prettyModel(c.group) : c.group),
          E('td', {}, divBar(c.delta)),
          E('td', {}, num(c.se) === null ? '—' : `${(c.se * 100).toFixed(1)} pp`),
          E('td', {}, fmt(c.tasks))
        )))
      ))
    ));
  }

  detail.append(E('div', { class: 'detail-section' },
    E('h3', {}, 'Observed real examples in current scope'),
    examples.length ? E('div', {}, ...examples.slice(0, 8).map(ex => {
      const t = ts.find(x => String(x.session_id) === String(ex.session_id));
      return E('div', { class: 'example-row' },
        E('div', { class: 'example-info' },
          traceLink(t),
          E('span', {}, `${prettyBench(t.benchmark)} · ${prettyModel(t.model)} · ${t.harness} · ${ex.match === false ? 'Pattern absent (contrast run)' : `${ex.positions?.length || 0} hit positions`}`)
        ),
        E('div', { class: 'actions-row' },
          statusBadge(t),
          button('Source', () => navigate('evidence', { session: ex.session_id, step: ex.positions?.length ? t.steps?.[ex.positions[0]] : null, pattern: p.id }), 'secondary small')
        )
      );
    })) : E('p', { class: 'caption' }, 'No published examples match the selected dataset scope filters.'),
    E('div', { class: 'actions-row spaced' }, button('Compare runs with this pattern →', () => comparePattern(p, ts), 'small'))
  ));
  return detail;
}

function pairGroups(ts, fixed) {
  const groups = new Map();
  for (const t of ts) {
    if (outcome(t) === 'unknown' || t.task_group === undefined || t[fixed] === undefined) continue;
    const key = JSON.stringify([String(t.task_group), String(t[fixed])]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(t);
  }
  return [...groups]
    .filter(([, runs]) => runs.some(t => outcome(t) === 'success') && runs.some(t => outcome(t) === 'failure'))
    .map(([key, runs]) => ({ key, task: JSON.parse(key)[0], fixed: JSON.parse(key)[1], runs }));
}

function comparePattern(p, ts) {
  const examples = (p.examples || []).map(ex => ts.find(t => t.session_id === ex.session_id)).filter(Boolean);
  for (const fixed of ['model', 'harness']) {
    for (const left of examples.filter(t => outcome(t) === 'success')) {
      const right = examples.find(t => outcome(t) === 'failure' && t.task_group === left.task_group && t[fixed] === left[fixed]);
      if (right) {
        navigate('compare', { pattern: p.id, match: fixed, task: left.task_group, fixed: left[fixed], left: left.session_id, right: right.session_id });
        return;
      }
    }
  }
  navigate('compare', { pattern: p.id });
}

function patternPositions(t, p) {
  if (!p) return new Set();
  const ex = p.examples?.find(e => String(e.session_id) === String(t.session_id));
  if (ex?.positions) return new Set(ex.positions.map(Number));
  const a = t.actions || [], tokens = p.tokens || [], set = new Set();
  if (!tokens.length) return set;
  if (p.family === 'subsequence') {
    for (let start = 0; start < a.length; start++) {
      if (String(a[start]) !== String(tokens[0])) continue;
      const found = [start]; let j = 1;
      for (let k = start + 1; k < a.length && j < tokens.length; k++) {
        if (String(a[k]) === String(tokens[j])) { found.push(k); j++; }
      }
      if (j === tokens.length) found.forEach(i => set.add(i));
    }
  } else {
    for (let i = 0; i <= a.length - tokens.length; i++) {
      if (tokens.every((x, j) => String(a[i + j]) === String(x))) {
        for (let j = 0; j < tokens.length; j++) set.add(i + j);
      }
    }
  }
  return set;
}

function renderCompare(root, ts) {
  const mode = state.match === 'harness' ? 'harness' : 'model';
  const vary = mode === 'model' ? 'harness' : 'model';

  // Flagship curated case study presets
  root.append(E('div', { class: 'preset-strip' },
    E('span', { class: 'tiny-label' }, 'CURATED CASE STUDIES'),
    ...CURATED_PAIRS.map(pr => button(pr.label, () => update({ benchmark: null, model: null, harness: null, outcome: null, ...pr.params }), 'preset-btn'))
  ));

  const groups = pairGroups(ts, mode);
  const controls = E('section', { class: 'panel' },
    E('div', { class: 'compare-controls' },
      E('div', { class: 'segmented', 'aria-label': 'Comparison constraint' }, ...['model', 'harness'].map(k =>
        E('button', {
          type: 'button',
          class: mode === k ? 'active' : '',
          'aria-pressed': mode === k,
          onclick: () => update({ match: k, task: null, fixed: null, left: null, right: null }),
        }, `Hold Task + ${k.charAt(0).toUpperCase() + k.slice(1)} fixed · vary ${k === 'model' ? 'Harness' : 'Model'}`)
      ))
    )
  );
  root.append(controls);

  if (!groups.length) {
    controls.append(empty('No opposite-outcome pairs in this scope', 'Comparisons require the same task and shared model (or harness) with both a successful and failed run. Reset scope filters or switch axis.'));
    return;
  }

  const tasks = unique(groups.map(g => g.task));
  const task = tasks.includes(state.task) ? state.task : tasks[0];
  const taskGroups = groups.filter(g => g.task === task);
  const fixed = taskGroups.some(g => g.fixed === state.fixed) ? state.fixed : taskGroups[0].fixed;
  const group = taskGroups.find(g => g.fixed === fixed);
  const successes = group.runs.filter(t => outcome(t) === 'success');
  const failures = group.runs.filter(t => outcome(t) === 'failure');
  let left = successes.find(t => t.session_id === state.left) || successes[0];
  let right = failures.find(t => t.session_id === state.right) || failures.find(t => t[vary] !== left[vary]) || failures[0];
  const p = data.patterns.find(x => String(x.id) === state.pattern);

  const controlBody = $('.compare-controls', controls);
  controlBody.append(
    E('div', { class: 'control-row' },
      label(`Shared original task (${fmt(tasks.length)} tasks)`, makeSelect(tasks, task, v => update({ task: v, fixed: null, left: null, right: null }))),
      label(`Shared ${mode}`, makeSelect(taskGroups.map(g => ({ value: g.fixed, label: mode === 'model' ? prettyModel(g.fixed) : g.fixed })), fixed, v => update({ fixed: v, left: null, right: null }))),
      label('Highlight pattern hits', makeSelect(data.patterns.map(x => ({ value: x.id, label: `${x.status === 'internally replicated' ? '★ ' : ''}${x.family.slice(0, 3)}: ${x.pattern}` })), state.pattern || '', v => update({ pattern: v }), 'No pattern highlight'))
    ),
    E('div', { class: 'compare-picks' },
      E('div', {},
        E('div', { class: 'pick-label' }, E('h3', {}, 'SUCCESSFUL RUN (SCORE = 1)'), badge(`${successes.length} available`, 'teal')),
        makeSelect(successes.map(t => ({ value: t.session_id, label: `${vary === 'model' ? prettyModel(t[vary]) : str(t[vary])} · ${t.session_id}` })), left.session_id, v => update({ left: v }))
      ),
      E('div', {},
        E('div', { class: 'pick-label' }, E('h3', {}, 'FAILED RUN (SCORE < 1)'), badge(`${failures.length} available`, 'coral')),
        makeSelect(failures.map(t => ({ value: t.session_id, label: `${vary === 'model' ? prettyModel(t[vary]) : str(t[vary])} · ${t.session_id}` })), right.session_id, v => update({ right: v }))
      )
    )
  );

  const posL = patternPositions(left, p);
  const posR = patternPositions(right, p);
  const lenL = left.actions?.length || 0, lenR = right.actions?.length || 0;
  root.append(
    E('div', { class: 'diff-strip section-gap' },
      E('div', {}, E('span', {}, 'Fixed Constraint'), E('strong', {}, `${task} · ${mode === 'model' ? prettyModel(fixed) : fixed}`)),
      E('div', {}, E('span', {}, `Varying ${vary}`), E('strong', {}, `${vary === 'model' ? prettyModel(left[vary]) : str(left[vary])} vs. ${vary === 'model' ? prettyModel(right[vary]) : str(right[vary])}`)),
      E('div', {}, E('span', {}, 'Action Length (Succ vs Fail)'), E('strong', {}, `${fmt(lenL)} vs. ${fmt(lenR)} events`)),
      E('div', {}, E('span', {}, p ? `Pattern Hits (${p.pattern})` : 'Highlighted Pattern'), E('strong', {}, p ? `Succ: ${posL.size > 0 ? 'Present (' + posL.size + ' pos)' : 'Absent'} · Fail: ${posR.size > 0 ? 'Present (' + posR.size + ' pos)' : 'Absent'}` : 'None selected'))
    )
  );

  root.append(E('div', { class: 'comparison-grid' }, traceCard(left, p, posL), traceCard(right, p, posR)));
}

function traceCard(t, p, prePos) {
  const acts = Array.isArray(t.actions) ? t.actions : [];
  const positions = prePos || patternPositions(t, p);
  const body = E('div', { class: 'timeline' });
  if (!acts.length) {
    body.append(empty('No action sequence recorded', 'Open the source record to inspect raw OpenTelemetry spans.'));
  } else {
    body.append(
      E('div', { class: 'timeline-strip', 'aria-label': 'Action timeline' }, ...acts.map((a, i) =>
        E('button', {
          type: 'button',
          class: positions.has(i) ? 'highlight' : '',
          style: `background:${colorFor(t.coarse?.[i] || a)}`,
          title: `Event ${i}: ${a} (${t.coarse?.[i] || ''}) · LLM step ${t.steps?.[i] ?? '?'}`,
          'aria-label': `Inspect event ${i}: ${a}`,
          onclick: () => navigate('evidence', { session: t.session_id, step: t.steps?.[i], pattern: p?.id }),
        })
      )),
      E('div', { class: 'timeline-axis' }, E('span', {}, 'Event 0'), E('span', {}, `${acts.length} mapped actions`), E('span', {}, `Event ${acts.length - 1}`)),
      E('div', { class: 'legend timeline-legend' }, ...unique(t.coarse || []).map(c => E('span', {}, E('i', { style: `background:${colorFor(c)}` }), c))),
      E('div', { class: 'event-list' }, ...acts.map((a, i) =>
        E('div', { class: `event${positions.has(i) ? ' highlight' : ''}`, id: `event-${String(t.session_id).replace(/[^a-z0-9]/gi, '')}-${i}` },
          E('span', { class: 'event-index' }, String(i).padStart(3, '0')),
          E('div', {},
            E('div', { class: 'event-name' }, a),
            E('div', { class: 'event-step' }, `${t.coarse?.[i] || 'unmapped'} · LLM step ${t.steps?.[i] ?? 'n/a'}`)
          ),
          E('button', { type: 'button', onclick: () => navigate('evidence', { session: t.session_id, step: t.steps?.[i], pattern: p?.id }) }, 'Span →')
        )
      ))
    );
  }
  return E('section', { class: 'panel trace-card' },
    E('div', { class: 'panel-head' },
      E('div', {}, E('div', { class: 'trace-title' }, E('code', {}, t.session_id)), E('p', {}, `${fmt(t.n_spans)} source spans · score = ${t.score ?? '—'}`)),
      statusBadge(t)
    ),
    E('div', { class: 'trace-metadata' },
      E('div', {}, E('span', {}, 'TASK GROUP'), E('strong', {}, str(t.task_group))),
      E('div', {}, E('span', {}, 'BENCHMARK'), E('strong', {}, prettyBench(t.benchmark))),
      E('div', {}, E('span', {}, 'AUDITED MODEL'), E('strong', {}, prettyModel(t.model))),
      E('div', {}, E('span', {}, 'HARNESS'), E('strong', {}, str(t.harness)))
    ),
    body,
    E('div', { class: 'panel-body' }, button('Open full source evidence →', () => navigate('evidence', { session: t.session_id, step: null, pattern: p?.id }), 'secondary small'))
  );
}

async function fetchJSON(path, { timeout = 9000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const r = await fetch(path, { signal: controller.signal, headers: { Accept: 'application/json' } });
    if (!r.ok) throw Error(`HTTP ${r.status}`);
    return await r.json();
  } finally { clearTimeout(timer); }
}

function renderEvidence(root, ts) {
  const snapshots = new Set(data.manifest.snapshot_sessions || []);
  const defaultTrace = ts.find(t => t.session_id === '85f3f982da8d_f29ceb6e')
    || ts.find(t => snapshots.has(t.session_id) && t.benchmark === 'swebench')
    || ts.find(t => snapshots.has(t.session_id))
    || data.traces.find(t => t.session_id === '85f3f982da8d_f29ceb6e')
    || data.traces.find(t => snapshots.has(t.session_id));
  const initial = state.session || defaultTrace?.session_id || ts[0]?.session_id || '';

  // Flagship evidence shortcuts
  root.append(E('div', { class: 'preset-strip' },
    E('span', { class: 'tiny-label' }, 'FLAGSHIP EVIDENCE LOGS'),
    button('django-15315 · Tool #2 (exit 1 setup error)', () => update({ session: '85f3f982da8d_f29ceb6e', step: '3' }), 'preset-btn'),
    button('django-15315 · Tool #3 (exit 0 Assertion failed)', () => update({ session: '85f3f982da8d_f29ceb6e', step: '4' }), 'preset-btn'),
    button('django-15315 · Unresolved Kimi-K2.5 contrast', () => update({ session: 'c0d1d84c7898_76b4d7a8', step: '7' }), 'preset-btn')
  ));

  const session = E('input', { value: initial, placeholder: 'Recorded session ID', 'aria-label': 'Session ID', list: 'session-options' });
  const step = E('input', { type: 'number', min: '0', step: '1', value: state.step ?? '', placeholder: 'All', 'aria-label': 'LLM span step' });
  const options = E('datalist', { id: 'session-options' }, ...unique([...snapshots, ...ts.slice(0, 250).map(t => t.session_id)]).map(id => data.traces.find(t => t.session_id === id)).filter(Boolean).map(t => E('option', { value: t.session_id }, `${t.task_group} · ${prettyModel(t.model)}`)));
  const submit = () => { const id = session.value.trim(); if (id) update({ session: id, step: step.value }); };
  const form = E('form', { class: 'panel', onsubmit: e => { e.preventDefault(); submit(); } },
    E('div', { class: 'evidence-controls' }, label('Session ID', session), label('LLM Step', step), E('button', { class: 'button', type: 'submit' }, 'Inspect evidence')),
    options
  );

  if (snapshots.size) {
    const snapshotOptions = [...snapshots].map(id => {
      const t = data.traces.find(x => x.session_id === id);
      return { value: id, label: `${prettyBench(t?.benchmark)} · ${t?.task_group || id} (${id.slice(0, 12)})` };
    });
    form.append(E('div', { class: 'panel-body' },
      label(`离线原始日志（${snapshots.size} 份快照；全量日志需原始数据与本地 API）`,
        makeSelect(snapshotOptions, snapshots.has(initial) ? initial : '', v => update({ session: v, step: null }), 'Select a curated snapshot session'))
    ));
  }
  root.append(form);

  if (!initial) { root.append(empty('Select a session to inspect', 'Pick a trajectory from any view or enter a session ID above.')); return; }

  const host = E('div', { class: 'section-gap' }, E('div', { class: 'loading-state', role: 'status' }, E('span', { class: 'spinner' }), 'Retrieving source evidence…'));
  root.append(host);
  const request = ++evidenceRequest;
  loadEvidence(initial, state.step).then(result => {
    if (request !== evidenceRequest || state.view !== 'evidence') return;
    const pill = $('#api-status-pill');
    if (pill) pill.textContent = result.record?.mode === 'local' ? 'LOCAL PARQUET API' : '离线演示 · 27 份快照';
    if (!result.record) { renderMetadataEvidence(host, initial); return; }
    paintEvidence(host, initial, result);
  }).catch(err => {
    if (request !== evidenceRequest || state.view !== 'evidence') return;
    host.replaceChildren(notice(`Source evidence could not be loaded: ${err.message}`, 'warning'));
    const t = data.traces.find(x => String(x.session_id) === String(initial));
    if (t) host.append(sourcePanel(t, null));
    host.append(empty('No raw evidence available in static mode', 'Run ./scripts/run_explorer.sh locally to inspect raw Parquet spans for all 10,038 sessions.'));
  });
}

async function loadEvidence(id, step) {
  let record, localError;
  const fullAPI = new URLSearchParams(location.search).get('mode') === 'local';
  if (!fullAPI) {
    if ((data.manifest.snapshot_sessions || []).includes(id)) {
      record = await fetchJSON(`data/evidence/${encodeURIComponent(id)}.json`);
      return {record: {...record, mode: 'snapshot'}, exact: null, spanError: null};
    }
    return {record: null, exact: null, spanError: null};
  }
  try {
    record = await fetchJSON(`api/trace?session=${encodeURIComponent(id)}`, { timeout: 8000 });
    if (!record || !Array.isArray(record.spans)) throw Error('Unexpected evidence response');
    record = { ...record, mode: 'local' };
  } catch (e) {
    localError = e.message;
    try {
      record = await fetchJSON(`data/evidence/${encodeURIComponent(id)}.json`, { timeout: 8000 });
      if (!record || !Array.isArray(record.spans)) throw Error('Unexpected snapshot response');
      record = { ...record, mode: 'snapshot' };
    } catch (snapshotError) {
      throw Error(`Local API unavailable (${localError}); no static snapshot for this session (${snapshotError.message}).`);
    }
  }
  let exact = null, spanError = null;
  if (record.mode === 'local' && step !== undefined && step !== null && step !== '') {
    try { exact = await fetchJSON(`api/span?session=${encodeURIComponent(id)}&step=${encodeURIComponent(step)}`); }
    catch (e) { spanError = `Exact raw span endpoint did not return step ${step}: ${e.message}`; }
  }
  return { record, exact, spanError, localError };
}

function sourcePanel(t, record) {
  const source = t?.source || record?.metadata?.source || record?.source;
  const legacyDiff = t?.legacy_model && t?.model && t.legacy_model !== t.model;
  const list = E('dl', { class: 'source-list' }, ...Object.entries({
    Session: t?.session_id || record?.metadata?.session_id || state.session,
    'Task group': t?.task_group || record?.metadata?.task_group,
    'Outcome (score == 1)': t ? `${outcomeLabel(t)} (score=${t.score})` : 'Not recorded',
    'Evidence scope': record?.mode === 'local' ? 'Local original Parquet dataset' : record ? 'Bounded exported snapshot' : 'Metadata only',
    'Source dataset': source?.dataset || 'Exgentic/agent-llm-traces-v2',
    'Source revision': source?.revision,
    'Source file': source?.file,
    'Row group / row': source?.row_group !== undefined ? `rg=${source.row_group} · row=${source.row_in_group}` : 'Not recorded',
    'Audited root model': prettyModel(t?.model || record?.metadata?.model),
    'Legacy chat model': legacyDiff ? `${prettyModel(t.legacy_model)} (corrected)` : prettyModel(t?.legacy_model || record?.metadata?.legacy_model),
  }).map(([k, v]) => E('div', {}, E('dt', {}, k), E('dd', {}, v === undefined || v === null ? 'Not recorded' : str(v)))));
  return E('section', { class: 'panel source-panel' },
    E('div', { class: 'panel-head' },
      E('div', {}, E('h2', {}, 'Source & provenance'), E('p', {}, 'Immutable Parquet row locator.')),
      badge(record?.mode === 'local' ? 'LOCAL API' : record ? 'SNAPSHOT' : 'METADATA', record?.mode === 'local' ? 'teal' : 'blue')
    ),
    E('div', { class: 'panel-body' },
      list,
      E('p', { class: 'caption' }, 'Tool-to-step alignment uses exact OpenTelemetry span IDs rather than timestamp heuristics.')
    )
  );
}

function renderSpanSummary(s) {
  const msgs = Array.isArray(s.output) ? s.output : [];
  const items = [];
  for (const m of msgs) {
    for (const part of (m.parts || [])) {
      if (part.type === 'tool_call') {
        const argStr = typeof part.arguments === 'object' ? JSON.stringify(part.arguments) : String(part.arguments || '');
        items.push(E('div', { class: 'span-preview-item' }, `TOOL CALL · ${part.name}(${argStr.slice(0, 260)}${argStr.length > 260 ? '…' : ''})`));
      } else if (part.type === 'text' && part.content) {
        const txt = String(part.content);
        items.push(E('div', { class: 'span-preview-item' }, `TEXT · ${txt.slice(0, 260)}${txt.length > 260 ? '…' : ''}`));
      }
    }
  }
  return E('div', { class: 'span-preview' },
    E('div', { class: 'span-preview-head' },
      E('strong', {}, `LLM Step ${s.step ?? '?'}`),
      badge(`span ${s.span_id || 'n/a'}`, 'blue')
    ),
    items.length ? items : E('p', { class: 'caption', style: 'margin:0' }, 'No parsed tool calls or text parts in this span (check raw JSON below).')
  );
}

function paintEvidence(host, id, { record, exact, spanError }) {
  host.replaceChildren();
  const t = data.traces.find(x => String(x.session_id) === String(id));
  const local = record.mode === 'local';
  host.append(notice(
    local
      ? 'Local evidence server connected: reading original Parquet spans and full-corpus tool records on demand via exact span-ID links.'
      : 'Static snapshot mode: showing bounded, redacted snapshot evidence. Launch ./scripts/run_explorer.sh locally for complete raw spans across all 10,038 trajectories.',
    local ? '' : 'warning'
  ));
  if (spanError) host.append(notice(spanError, 'warning'));

  const spans = Array.isArray(record.spans) ? record.spans : [];
  const tools = Array.isArray(record.tools) ? record.tools : [];
  const selected = state.step !== undefined && state.step !== '' ? spans.filter(s => String(s.step) === String(state.step)) : spans;
  const filteredTools = state.step !== undefined && state.step !== '' ? tools.filter(s => String(s.chat_step) === String(state.step) || selected.some(sp => sp.span_id && sp.span_id === s.span_id)) : tools;

  const evidence = E('div', {},
    panel('Recorded LLM spans', `${fmt(spans.length)} ${local ? 'recorded' : 'exported'} spans · ${fmt(tools.length)} ${local ? 'mapped' : 'exported'} tool calls`,
      E('div', { class: 'evidence-span-nav' },
        button('All steps', () => update({ step: null }), 'secondary small'),
        ...spans.map(s => E('button', { type: 'button', class: String(s.step) === String(state.step) ? 'active' : '', onclick: () => update({ step: s.step }) }, `Step ${s.step}`))
      ),
      badge(local ? 'ORIGINAL RECORD' : 'BOUNDED SNAPSHOT', local ? 'teal' : 'blue')
    )
  );

  // Put mapped tool evidence right up front when a step is selected so reviewers immediately see arguments & output!
  if (filteredTools.length) {
    evidence.append(E('section', { class: 'panel section-gap' },
      E('div', { class: 'panel-head' },
        E('div', {}, E('h2', {}, 'Span-linked tool arguments & execution feedback'), E('p', {}, 'Matched via exact OpenTelemetry span IDs from Exgentic full-v2.')),
        badge(`${fmt(filteredTools.length)} tool call${filteredTools.length === 1 ? '' : 's'}`, 'teal')
      ),
      E('div', { class: 'panel-body' }, ...filteredTools.slice(0, 50).map(tool => toolCard(tool, local, id)))
    ));
  } else {
    evidence.append(E('div', { class: 'section-gap' }, notice('No linked tool call recorded for this specific step.')));
  }

  const rawPanels = E('section', { class: 'panel section-gap' });
  if (exact) {
    rawPanels.append(
      E('div', { class: 'panel-head' },
        E('div', {}, E('h2', {}, `Exact raw OpenTelemetry span · Step ${state.step}`), E('p', {}, 'Returned directly from local Parquet archive.')),
        button('Download JSON', () => downloadJSON(exact, `agenttrace-${id}-step-${state.step}.json`), 'secondary small')
      ),
      E('div', { class: 'panel-body' }, jsonBlock(exact))
    );
  } else if (selected.length) {
    rawPanels.append(E('div', { class: 'panel-head' }, E('div', {}, E('h2', {}, 'Parsed span outputs & raw JSON'), E('p', {}, `Showing ${Math.min(25, selected.length)} of ${selected.length} included spans.`))));
    const summaryWrap = E('div', { class: 'panel-body' });
    selected.slice(0, 6).forEach(s => summaryWrap.append(renderSpanSummary(s)));
    rawPanels.append(summaryWrap);
    selected.slice(0, 25).forEach((s, i) => {
      rawPanels.append(E('details', { class: 'raw-section', ...(i === 0 && selected.length === 1 ? { open: '' } : {}) },
        E('summary', {}, `Raw JSON · Step ${s.step ?? '?'} · ${s.span_id || 'no span ID'}`),
        jsonBlock(s)
      ));
    });
  } else {
    rawPanels.append(empty('Step not included', 'Select one of the recorded step buttons above.'));
  }

  rawPanels.append(E('div', { class: 'raw-section' },
    E('div', { class: 'actions-row' }, button(`Download ${local ? 'recorded' : 'snapshot'} evidence JSON`, () => downloadJSON(record, `agenttrace-${id}-${record.mode}.json`), 'secondary small'))
  ));
  evidence.append(rawPanels);

  host.append(E('div', { class: 'evidence-layout' }, evidence, sourcePanel(t, record)));
}

function toolCard(tool, local, id) {
  const fb = tool.feedback;
  const fbCls = fb === 'error' ? 'tool-err' : fb === 'ok' ? 'tool-ok' : '';
  const fbBadgeKind = fb === 'error' ? 'coral' : fb === 'ok' ? 'teal' : 'neutral';
  const fbLabel = { ok: 'exit 0 (process ran)', error: 'explicit error / nonzero exit', observed: 'observed feedback', missing: 'missing result' }[fb] || str(fb);

  const card = E('div', { class: `tool-card ${fbCls}` },
    E('div', { class: 'tool-card-header' },
      E('h3', {}, `${tool.name || 'tool'} · Tool #${tool.tool_index ?? '?'} (LLM Step ${tool.chat_step ?? '—'})`),
      E('div', { class: 'pattern-badges' }, badge(tool.action || 'unmapped', 'blue'), badge(fbLabel, fbBadgeKind))
    )
  );
  for (const [key, title] of [
    ['arguments', 'Arguments / Command'],
    ['result_excerpt', 'Execution Output Excerpt'],
    ['error_evidence', 'Structured Error Evidence'],
    ['span_id', 'Tool Span ID'],
    ['link', 'Provenance Link Method'],
  ]) {
    if (tool[key] !== undefined && tool[key] !== null && tool[key] !== '' && !(Array.isArray(tool[key]) && !tool[key].length)) {
      card.append(E('div', { class: 'tool-field' },
        E('strong', {}, title),
        typeof tool[key] === 'object' ? E('pre', {}, JSON.stringify(tool[key], null, 2)) : E('pre', {}, str(tool[key]))
      ));
    }
  }
  if (local && tool.span_id) {
    const full = E('div');
    card.append(full, button('Inspect exact full-corpus tool span', async () => {
      full.replaceChildren(E('p', { class: 'caption' }, 'Loading exact original tool span…'));
      try {
        const result = await fetchJSON(`api/tool?session=${encodeURIComponent(id)}&span=${encodeURIComponent(tool.span_id)}`);
        full.replaceChildren(E('details', { class: 'spaced', open: '' }, E('summary', {}, 'Exact full-corpus tool span JSON'), jsonBlock(result)));
      } catch (err) {
        full.replaceChildren(notice(`Exact tool span unavailable: ${err.message}`, 'warning'));
      }
    }, 'secondary small spaced'));
  }
  return card;
}

function renderRiskChart(timeline, currentStep, onSelectStep) {
  const n = timeline.length;
  const w = 520, h = 168, padL = 42, padR = 16, padT = 18, padB = 26;
  const peak = Math.max(1.05, ...timeline.map(p => Math.abs(p.score) * 1.15));
  const xFor = i => n <= 1 ? (padL + w - padR) / 2 : padL + (i / (n - 1)) * (w - padL - padR);
  const yFor = s => {
    const clamped = Math.max(-peak, Math.min(peak, s));
    return padT + ((peak - clamped) / (2 * peak)) * (h - padT - padB);
  };
  const yZero = yFor(0);

  const svg = S('svg', { viewBox: `0 0 ${w} ${h}`, class: 'fr-svg', role: 'img', 'aria-label': '风险分演变折线图' });
  // Soft tinted risk (top) and safe (bottom) zones
  svg.append(
    S('rect', { x: padL, y: padT, width: w - padL - padR, height: Math.max(0, yZero - padT), fill: 'rgba(184, 58, 45, 0.055)', rx: 4 }),
    S('rect', { x: padL, y: yZero, width: w - padL - padR, height: Math.max(0, h - padB - yZero), fill: 'rgba(15, 118, 110, 0.055)', rx: 4 }),
    S('line', { x1: padL, y1: yZero, x2: w - padR, y2: yZero, stroke: '#9db1bf', 'stroke-width': '1', 'stroke-dasharray': '4 4' }),
    S('text', { x: padL - 7, y: padT + 9, 'text-anchor': 'end', class: 'fr-axis-label risk' }, `+${peak.toFixed(1)}`),
    S('text', { x: padL - 7, y: yZero + 3, 'text-anchor': 'end', class: 'fr-axis-label' }, '0.0'),
    S('text', { x: padL - 7, y: h - padB, 'text-anchor': 'end', class: 'fr-axis-label safe' }, `-${peak.toFixed(1)}`),
    S('text', { x: w - padR - 4, y: padT + 12, 'text-anchor': 'end', class: 'fr-zone-label risk' }, '翻车风险区'),
    S('text', { x: w - padR - 4, y: h - padB - 6, 'text-anchor': 'end', class: 'fr-zone-label safe' }, '健康推进区')
  );

  // Full ghost curve for scale reference (very faint)
  if (n > 1) {
    const ghostPts = timeline.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.score).toFixed(1)}`).join(' ');
    svg.append(S('polyline', { points: ghostPts, fill: 'none', stroke: '#d8e3eb', 'stroke-width': '1.5', 'stroke-dasharray': '2 3' }));
  }

  // Active prefix curve 1..currentStep
  const activeSlice = timeline.slice(0, currentStep);
  const curScore = activeSlice[activeSlice.length - 1]?.score || 0;
  const strokeColor = curScore > 0.12 ? '#b83a2d' : curScore < -0.12 ? '#0f766e' : '#1d5b8c';
  if (activeSlice.length > 1) {
    const pts = activeSlice.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.score).toFixed(1)}`).join(' ');
    svg.append(S('polyline', { points: pts, fill: 'none', stroke: strokeColor, 'stroke-width': '2.6', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  }

  // Clickable step dots
  timeline.forEach((p, i) => {
    const cx = xFor(i), cy = yFor(p.score);
    const isCurrent = p.step === currentStep;
    const isPast = p.step <= currentStep;
    const dotColor = p.score > 0.12 ? '#b83a2d' : p.score < -0.12 ? '#0f766e' : '#1d5b8c';
    if (isCurrent) {
      svg.append(S('circle', { cx, cy, r: 9, fill: strokeColor, opacity: '0.16' }));
    }
    const dot = S('circle', {
      cx, cy,
      r: isCurrent ? 4.8 : isPast ? 3 : 2.5,
      fill: isPast ? dotColor : '#c7d5df',
      class: 'fr-dot',
      tabindex: '0',
      role: 'button',
      'aria-label': `Step ${p.step}: ${actionZh(p.action)}, 风险分 ${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`,
    });
    dot.append(S('title', {}, `Step ${p.step} · ${actionZh(p.action)} (${p.action})\n风险分：${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`));
    dot.addEventListener('click', () => onSelectStep(p.step));
    dot.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelectStep(p.step); } });
    svg.append(dot);
  });

  // X-axis step labels
  const labelSteps = n <= 6 ? timeline.map((_, i) => i) : [0, Math.floor((n - 1) / 2), n - 1];
  for (const idx of [...new Set(labelSteps)]) {
    svg.append(S('text', { x: xFor(idx), y: h - 6, 'text-anchor': 'middle', class: 'fr-axis-label' }, `Step ${idx + 1}`));
  }
  return svg;
}

function renderFlightRecorder(rules) {
  const defaultId = FLIGHT_PRESETS[0].id;
  const activeId = state.fr || defaultId;
  const trace = resolveFlightTrace(activeId) || resolveFlightTrace(defaultId);
  const section = E('section', { class: 'fr-section', id: 'flight-recorder' },
    E('div', { class: 'act-header' },
      E('div', {},
        E('div', { class: 'act-kicker' }, 'ACT 01 · LIVE FLIGHT RECORDER'),
        E('h2', {}, 'Agent 实时体检仪'),
        E('p', {}, '按时间步回放真实 Agent 轨迹，基于 27 条去混杂规律实时计算前缀风险分。先看行为曲线，再揭晓真实结局。')
      ),
      E('span', { class: 'soft-pill teal' }, '实时前缀诊断 · 真实轨迹')
    )
  );

  if (!trace || !trace.actions.length) {
    section.append(empty('暂无可回放轨迹', '请确认 traces.json 已正确加载。'));
    return section;
  }

  const isPreset = FLIGHT_PRESETS.some(p => p.id === trace.session_id);
  const presetStrip = E('div', { class: 'fr-presets', role: 'group', 'aria-label': '精选诊断案例' },
    ...FLIGHT_PRESETS.map(p => E('button', {
      type: 'button',
      class: `fr-preset ${p.tone}${trace.session_id === p.id ? ' active' : ''}`,
      'aria-pressed': trace.session_id === p.id,
      onclick: () => update({ fr: p.id, jump: null }),
    },
      E('div', { class: 'fr-preset-top' },
        E('span', { class: `status-indicator ${p.tone}` }),
        E('strong', {}, p.badge)
      ),
      E('span', { class: 'fr-preset-meta' }, p.tag),
      E('small', {}, p.blurb)
    ))
  );
  section.append(presetStrip);

  if (!isPreset) {
    section.append(E('div', { class: 'fr-custom-bar' },
      E('span', {}, `当前已载入自定义轨迹：${prettyBench(trace.benchmark)} · ${trace.task_group} · ${prettyModel(trace.model)}（${trace.actions.length} 步）`),
      button('返回精选案例', () => update({ fr: defaultId, jump: null }), 'secondary small')
    ));
  }

  const { timeline, firstHitStep } = evaluateTraceTrajectory(trace.actions, rules);
  const totalSteps = timeline.length;
  let currentStep = totalSteps;
  let revealed = false;
  let playing = false;

  const stage = E('div', { class: 'fr-stage' });
  const metaBar = E('div', { class: 'fr-meta-bar' },
    E('div', { class: 'fr-meta-left' },
      E('strong', {}, `${prettyBench(trace.benchmark)} · ${trace.task_group}`),
      E('span', {}, `${prettyModel(trace.model)} · ${trace.harness} · 共 ${totalSteps} 步`),
      trace.isAstUnpacked ? E('span', { class: 'soft-pill teal' }, `AST 已解包（旧版仅见 ${trace.v1Length} 个黑盒）`) : null
    ),
    E('div', { class: 'fr-meta-right' },
      button('原始日志证据 →', () => navigate('evidence', { session: trace.session_id, step: null, jump: null }), 'text-link-btn')
    )
  );

  const playBtn = E('button', { type: 'button', class: 'button fr-play-btn' }, '▶ 自动回放');
  const resetBtn = E('button', { type: 'button', class: 'button secondary small' }, '从第 1 步开始');
  const slider = E('input', { type: 'range', min: '1', max: String(totalSteps), value: String(currentStep), class: 'fr-slider', 'aria-label': '当前回放步数' });
  const stepReadout = E('span', { class: 'fr-step-readout' }, `Step ${currentStep} / ${totalSteps}`);
  const guessSlot = E('div', { class: 'fr-guess-slot' });

  const controls = E('div', { class: 'fr-controls' },
    E('div', { class: 'fr-controls-left' }, playBtn, resetBtn),
    E('div', { class: 'fr-slider-wrap' }, slider, stepReadout),
    guessSlot
  );

  const dashGrid = E('div', { class: 'fr-dash-grid' });
  const leftPane = E('div', { class: 'fr-pane' });
  const rightPane = E('div', { class: 'fr-pane' });
  dashGrid.append(leftPane, rightPane);
  const timelineWrap = E('div', { class: 'fr-timeline-wrap' });

  function paintFrame() {
    const snap = timeline[currentStep - 1] || timeline[0];
    const score = snap.score;
    const isRisk = score > 0.12;
    const isSafe = score < -0.12;
    const verdictCls = isRisk ? 'risk' : isSafe ? 'safe' : 'neutral';
    const verdictTitle = isRisk ? '翻车高危 · 风险信号占优' : isSafe ? '健康推进 · 好习惯信号占优' : '信号观察中 · 尚无明显偏向';

    playBtn.textContent = playing ? '⏸ 暂停回放' : currentStep >= totalSteps ? '▶ 重新回放' : '▶ 继续回放';
    slider.value = String(currentStep);
    stepReadout.textContent = `Step ${currentStep} / ${totalSteps}`;

    // Blind guess slot
    if (!revealed) {
      guessSlot.replaceChildren(
        E('span', { class: 'fr-mystery-hint' }, '真实结局已隐藏 · 猜猜它最后成功了吗？'),
        E('button', {
          type: 'button',
          class: 'button fr-reveal-btn',
          onclick: () => { revealed = true; paintFrame(); },
        }, '揭晓真实结局')
      );
    } else {
      const finalScore = timeline[totalSteps - 1].score;
      const predictedFail = finalScore > 0;
      const agreed = (predictedFail && !trace.success) || (!predictedFail && trace.success);
      guessSlot.replaceChildren(
        E('span', { class: `fr-verdict-pill ${trace.success ? 'safe' : 'risk'}` },
          `真实结局：${trace.success ? 'Success（成功）' : 'Failure（失败）'}`
        ),
        E('span', { class: 'fr-agree-note' }, agreed ? '与体检仪判断一致' : '边界样本（可查看原始日志）'),
        E('button', {
          type: 'button',
          class: 'text-link-btn',
          onclick: () => { revealed = false; paintFrame(); },
        }, '重新隐藏')
      );
    }

    // Left pane: Risk gauge + SVG line chart
    const gaugeMax = 1.2;
    const magPct = Math.min(50, (Math.abs(score) / gaugeMax) * 50);
    const fillStyle = score >= 0
      ? `left:50%;width:${magPct.toFixed(1)}%`
      : `left:${(50 - magPct).toFixed(1)}%;width:${magPct.toFixed(1)}%`;
    const needlePct = Math.max(2, Math.min(98, 50 + (score / gaugeMax) * 50));

    leftPane.replaceChildren(
      E('div', { class: `fr-score-hero ${verdictCls}` },
        E('div', {},
          E('span', { class: 'fr-small-label' }, `前 ${currentStep} 步累计去混杂风险分`),
          E('div', { class: 'fr-verdict-text' }, verdictTitle)
        ),
        E('div', { class: 'fr-score-number' }, `${score >= 0 ? '+' : ''}${score.toFixed(2)}`)
      ),
      E('div', { class: 'fr-gauge' },
        E('div', { class: 'fr-gauge-labels' },
          E('span', { class: 'safe' }, '−1.2 强成功信号'),
          E('span', {}, '0.0 中性'),
          E('span', { class: 'risk' }, '+1.2 高危翻车')
        ),
        E('div', { class: 'fr-gauge-track' },
          E('div', { class: 'fr-gauge-zero' }),
          E('div', { class: `fr-gauge-fill ${score > 0 ? 'risk' : 'safe'}`, style: fillStyle }),
          E('div', { class: `fr-gauge-needle ${verdictCls}`, style: `left:${needlePct.toFixed(1)}%` })
        )
      ),
      E('div', { class: 'fr-chart-box' },
        E('div', { class: 'fr-chart-head' },
          E('span', { class: 'fr-small-label' }, '风险分随步数演变（点击任意节点跳转）'),
          E('span', { class: 'fr-chart-cur' }, `当前动作：${actionZh(snap.action)} (${snap.action})`)
        ),
        renderRiskChart(timeline, currentStep, s => {
          stopPlayback();
          playing = false;
          currentStep = s;
          paintFrame();
        })
      )
    );

    // Right pane: Real-time triggered rules
    const riskHits = snap.hits.filter(r => r.sign > 0).sort((a, b) => b.mean_weight_selected - a.mean_weight_selected);
    const safeHits = snap.hits.filter(r => r.sign < 0).sort((a, b) => a.mean_weight_selected - b.mean_weight_selected);

    const makeHitCard = r => {
      const isNew = firstHitStep.get(r.feature) === currentStep;
      const isRiskRule = r.sign > 0;
      const wStr = `${r.mean_weight_selected > 0 ? '+' : ''}${Number(r.mean_weight_selected).toFixed(2)}`;
      return E('button', {
        type: 'button',
        class: `fr-hit-card ${isRiskRule ? 'risk' : 'safe'}${isNew ? ' is-new' : ''}`,
        onclick: () => update({ v2filter: null, v2q: null, v2rule: r.feature, jump: 'stable-rules' }),
      },
        E('div', { class: 'fr-hit-main' },
          E('div', { class: 'fr-hit-title' }, r.gloss || r.pattern),
          E('div', { class: 'fr-hit-sub' },
            E('code', {}, r.pattern),
            isNew ? E('span', { class: 'fr-new-tag' }, `Step ${currentStep} 新触发`) : E('span', {}, `Step ${firstHitStep.get(r.feature)} 起触发`)
          )
        ),
        E('span', { class: `fr-hit-weight ${isRiskRule ? 'risk' : 'safe'}` }, wStr)
      );
    };

    const hitsBody = E('div', { class: 'fr-hits-list' });
    if (!riskHits.length && !safeHits.length) {
      hitsBody.append(E('div', { class: 'fr-hits-empty' }, '前几步尚在积累行为模式，点击「▶ 自动回放」或向后拖动滑块观察实时触发信号。'));
    } else {
      if (riskHits.length) {
        hitsBody.append(
          E('div', { class: 'fr-hit-group-label risk' }, `翻车预警信号（${riskHits.length} 条）`),
          ...riskHits.map(makeHitCard)
        );
      }
      if (safeHits.length) {
        hitsBody.append(
          E('div', { class: 'fr-hit-group-label safe' }, `好习惯保护信号（${safeHits.length} 条）`),
          ...safeHits.map(makeHitCard)
        );
      }
    }

    rightPane.replaceChildren(
      E('div', { class: 'fr-pane-head' },
        E('span', { class: 'fr-small-label' }, `当前前缀已触发规律（${snap.hits.length} / 27）`),
        E('span', { class: 'fr-pane-tip' }, '点击卡片查看规则详情')
      ),
      hitsBody
    );

    // Bottom interactive action timeline
    timelineWrap.replaceChildren(
      E('div', { class: 'fr-timeline-head' },
        E('span', { class: 'fr-small-label' }, '动作序列时间轴（点击任意步骤跳转诊断）'),
        E('span', { class: 'fr-pane-tip' }, `已回放 ${currentStep} / ${totalSteps} 步`)
      ),
      E('div', { class: 'fr-step-chips' }, ...timeline.map(p => {
        const cls = p.step === currentStep ? 'current' : p.step < currentStep ? 'past' : 'future';
        return E('button', {
          type: 'button',
          class: `fr-step-chip ${cls}`,
          style: `--chip-accent:${colorFor(p.action)}`,
          onclick: () => {
            stopPlayback();
            playing = false;
            currentStep = p.step;
            paintFrame();
          },
        },
          E('span', { class: 'fr-chip-idx' }, String(p.step).padStart(2, '0')),
          E('strong', {}, actionZh(p.action)),
          E('small', {}, p.action)
        );
      }))
    );
  }

  function scheduleNext() {
    if (!playing) return;
    playbackTimer = setTimeout(() => {
      playbackTimer = null;
      if (!playing) return;
      if (currentStep < totalSteps) {
        currentStep += 1;
        paintFrame();
        if (currentStep < totalSteps) scheduleNext();
        else { playing = false; paintFrame(); }
      } else {
        playing = false;
        paintFrame();
      }
    }, 620);
  }

  playBtn.addEventListener('click', () => {
    if (playing) {
      stopPlayback();
      playing = false;
      paintFrame();
      return;
    }
    if (currentStep >= totalSteps) currentStep = 1;
    playing = true;
    paintFrame();
    scheduleNext();
  });

  resetBtn.addEventListener('click', () => {
    stopPlayback();
    playing = false;
    currentStep = 1;
    revealed = false;
    paintFrame();
  });

  slider.addEventListener('input', e => {
    stopPlayback();
    playing = false;
    currentStep = Math.max(1, Math.min(totalSteps, parseInt(e.target.value, 10) || 1));
    paintFrame();
  });

  paintFrame();
  stage.append(metaBar, controls, dashGrid, timelineWrap);
  section.append(stage);
  return section;
}

function renderV2Lab(root, ts) {
  const v2 = data.v2;
  if (!v2 || !Array.isArray(v2.stable_rules)) {
    root.append(empty('v2 演示数据未加载', '请确认 explorer/dist/data/v2_demo.json 存在并通过 HTTP 服务访问。'));
    return;
  }

  const rules = v2.stable_rules;

  // Compact Hero with Precision@4 Stress Test Visual
  root.append(renderResearchHero());

  // ---------- Act 1: Live Flight Recorder ----------
  root.append(renderFlightRecorder(rules));

  // ---------- Act 2: AST X-Ray Alignment ----------
  const samples = v2.ast_samples || [];
  if (samples.length) {
    const selSample = samples.find(s => s.session_id === state.v2sample) || samples[0];
    const xrayOn = state.xray !== '0';

    const astSection = E('section', { class: 'act-section', id: 'ast-alignment' },
      E('div', { class: 'act-header' },
        E('div', {},
          E('div', { class: 'act-kicker' }, 'ACT 02 · CROSS-HARNESS AST X-RAY'),
          E('h2', {}, 'AST 代码透视机'),
          E('p', {}, '代码型框架（smolagents_code）把所有工具调用藏在 Python 代码块里。切换下方透视开关，直观对比旧方法黑盒视角与 OrthoTrace AST 透视效果。')
        ),
        E('span', { class: 'soft-pill blue' }, '工具恢复率 0% → 95.9%')
      )
    );

    const astStage = E('div', { class: `ast-stage${xrayOn ? ' xray-on' : ' xray-off'}` });

    // Top bar: X-Ray Toggle Switch + Sample selector
    const topControls = E('div', { class: 'ast-top-controls' },
      E('div', { class: 'xray-switch', role: 'group', 'aria-label': '透视视角切换' },
        E('button', {
          type: 'button',
          class: `xray-btn${!xrayOn ? ' active blind' : ''}`,
          'aria-pressed': !xrayOn,
          onclick: () => update({ xray: '0', jump: null }, { replace: true }),
        }, '旧方法黑盒视角 · 0%'),
        E('button', {
          type: 'button',
          class: `xray-btn${xrayOn ? ' active revealed' : ''}`,
          'aria-pressed': xrayOn,
          onclick: () => update({ xray: null, jump: null }, { replace: true }),
        }, 'OrthoTrace AST 透视 · 95.9%')
      ),
      E('div', { class: 'ast-sample-pills' }, ...samples.map(s => E('button', {
        type: 'button',
        class: `soft-tab${s === selSample ? ' active' : ''}`,
        'aria-pressed': s === selSample,
        onclick: () => update({ v2sample: s.session_id, jump: null }),
      }, `${prettyBench(s.benchmark)} · ${prettyModel(s.model)}`)))
    );

    const sampleBar = E('div', { class: 'ast-sample-bar' },
      E('div', {},
        E('strong', {}, `${prettyBench(selSample.benchmark)} · ${selSample.task_group}`),
        E('span', { class: 'ast-sample-meta' }, `Session ${selSample.session_id} · ${prettyModel(selSample.model)} · ${selSample.n_spans} spans · ${selSample.success ? 'Success' : 'Failure'}`)
      ),
      E('div', { class: 'actions-row' },
        button('▶ 放入体检仪', () => loadInFlightRecorder(selSample.session_id), 'small'),
        button('原始日志证据 →', () => navigate('evidence', { session: selSample.session_id, step: selSample.steps?.[0]?.step || 1, jump: null }), 'text-link-btn')
      )
    );

    const seqCompare = E('div', { class: 'v2-seq-compare' },
      E('div', { class: `v2-seq-box v1-blind${!xrayOn ? ' emphasis' : ''}` },
        E('div', { class: 'v2-seq-title' }, E('strong', {}, '旧版黑盒序列（全部折叠为 code_text）'), E('span', { class: 'soft-pill coral' }, `恢复工具: ${selSample.v1_tool_count}`)),
        E('div', { class: 'token-chain' }, ...(selSample.v1_sequence || []).slice(0, 14).map(a =>
          E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(a)}` }, a)
        ))
      ),
      E('div', { class: `v2-seq-box v2-unpacked${xrayOn ? ' emphasis' : ' muted-box'}` },
        E('div', { class: 'v2-seq-title' }, E('strong', {}, 'OrthoTrace AST 解包动作序列'), E('span', { class: 'soft-pill teal' }, `恢复标准工具: ${selSample.v2_tool_count}`)),
        E('div', { class: 'token-chain' }, ...(selSample.v2_sequence || []).slice(0, 16).map(a =>
          E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(a)}` }, `${actionZh(a)} · ${a}`)
        ))
      )
    );

    const stepsList = E('div', { class: 'v2-steps-list' }, ...(selSample.steps || []).map(st =>
      E('div', { class: 'v2-ast-step' },
        E('div', { class: 'v2-ast-step-head' },
          E('div', { class: 'actions-row' },
            E('strong', {}, `LLM Step ${st.step}`),
            E('span', { class: 'soft-pill coral' }, `旧版视角: ${st.v1_action}`),
            E('span', { class: 'soft-pill blue' }, `解析器: ${st.parse_mode}`)
          ),
          button(`Step ${st.step} 原始证据 →`, () => navigate('evidence', { session: selSample.session_id, step: st.step, jump: null }), 'text-link-btn')
        ),
        E('div', { class: 'v2-ast-grid' },
          E('div', { class: 'v2-code-pane' },
            E('div', { class: 'v2-pane-label' }, xrayOn ? '原始 Python 代码（工具调用已透视高亮）' : '原始 Python 代码（旧方法黑盒视角：未解析）'),
            highlightPython(st.raw_code || '(empty)', st.v2_calls)
          ),
          E('div', { class: 'v2-ast-pane' },
            E('div', { class: 'v2-pane-label' }, `AST 透视结果 → 标准动作（${st.v2_calls.length} 次调用）`),
            !xrayOn ? E('div', { class: 'xray-blind-banner' }, '黑盒模式已开启：旧版流水线看不到下方工具调用，点击上方「OrthoTrace AST 透视」一键解包。') : null,
            E('div', { class: `v2-call-list${!xrayOn ? ' is-blind' : ''}` }, ...st.v2_calls.map((c, idx) =>
              E('div', { class: 'v2-call-row', tabindex: '0', 'data-func': c.func,
                onmouseenter: e => markCall(e.currentTarget, c.func, true), onmouseleave: e => markCall(e.currentTarget, c.func, false),
                onfocus: e => markCall(e.currentTarget, c.func, true), onblur: e => markCall(e.currentTarget, c.func, false) },
                E('span', { class: 'event-index' }, String(idx + 1).padStart(2, '0')),
                E('div', { class: 'v2-call-main' },
                  E('code', {}, `${c.func}(${c.args_preview || ''})`),
                  E('span', { class: 'v2-arrow' }, '→'),
                  E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(c.action)}` }, `${actionZh(c.action)} (${c.action})`),
                  c.is_finish ? E('span', { class: 'soft-pill neutral' }, '终止排除') : null
                )
              )
            ))
          )
        )
      )
    ));

    astStage.append(topControls, sampleBar, seqCompare, stepsList);
    astSection.append(astStage);
    root.append(astSection);
  }

  // ---------- Act 3: Behavioral Red/Black List (27 Stable Rules) ----------
  const fMode = state.v2filter || 'all';
  const q = (state.v2q || '').toLowerCase();
  const filteredRules = rules.filter(r => {
    if (fMode === '3of3' && r.n_seeds !== 3) return false;
    if (fMode === 'fail' && r.sign <= 0) return false;
    if (fMode === 'succ' && r.sign >= 0) return false;
    if (q && ![r.feature, r.gloss, r.family, r.pattern].join(' ').toLowerCase().includes(q)) return false;
    return true;
  });

  const nFail = rules.filter(r => r.sign > 0).length;
  const nSucc = rules.filter(r => r.sign < 0).length;
  const n3 = rules.filter(r => r.n_seeds === 3).length;

  const topGood = rules.filter(r => r.sign < 0).sort((a, b) => a.mean_weight_selected - b.mean_weight_selected).slice(0, 3);
  const topBad = rules.filter(r => r.sign > 0).sort((a, b) => b.mean_weight_selected - a.mean_weight_selected).slice(0, 3);

  const makeSpotlightItem = (r, idx, tone) => E('button', {
    type: 'button',
    class: `spotlight-item ${tone}`,
    onclick: () => update({ v2filter: null, v2q: null, v2rule: r.feature, jump: 'v2-rule-detail' }),
  },
    E('span', { class: 'spotlight-rank' }, `0${idx + 1}`),
    E('div', { class: 'spotlight-copy' },
      E('strong', {}, r.gloss || r.pattern),
      E('code', {}, r.pattern)
    ),
    E('span', { class: `spotlight-weight ${tone}` }, `${r.mean_weight_selected > 0 ? '+' : ''}${Number(r.mean_weight_selected).toFixed(3)}`)
  );

  const spotlight = E('div', { class: 'spotlight-grid' },
    E('div', { class: 'spotlight-col safe' },
      E('div', { class: 'spotlight-head' },
        E('span', { class: 'status-indicator teal' }),
        E('h3', {}, 'Top 3 黄金好习惯 · 强烈关联成功')
      ),
      E('div', { class: 'spotlight-list' }, ...topGood.map((r, i) => makeSpotlightItem(r, i, 'safe')))
    ),
    E('div', { class: 'spotlight-col risk' },
      E('div', { class: 'spotlight-head' },
        E('span', { class: 'status-indicator coral' }),
        E('h3', {}, 'Top 3 致命翻车信号 · 强烈关联失败')
      ),
      E('div', { class: 'spotlight-list' }, ...topBad.map((r, i) => makeSpotlightItem(r, i, 'risk')))
    )
  );

  const ruleSection = E('section', { class: 'act-section', id: 'stable-rules' },
    E('div', { class: 'act-header' },
      E('div', {},
        E('div', { class: 'act-kicker' }, 'ACT 03 · DECONFOUNDED BEHAVIORAL RULES'),
        E('h2', {}, 'Agent 行为红黑榜（27 条稳定规律）'),
        E('p', {}, '在 3 个任务隔离种子下剔除任务难度与模型混杂后，零符号冲突的 27 条核心行为规律。点击任意规律查看 3 种子权重，或一键载入真实案例到体检仪回放。')
      ),
      E('span', { class: 'soft-pill teal' }, '0 符号冲突 · 3-Seed 验证')
    ),
    spotlight,
    E('div', { class: 'pill-bar', role: 'group', 'aria-label': '筛选稳定规则' },
      ...[
        { id: 'all', label: `全部规律 (${rules.length})`, cls: '' },
        { id: '3of3', label: `3/3 全种子一致 (${n3})`, cls: 'teal' },
        { id: 'fail', label: `翻车风险 + (${nFail})`, cls: '' },
        { id: 'succ', label: `成功好习惯 − (${nSucc})`, cls: '' },
      ].map(item => E('button', {
        type: 'button',
        class: `pill ${item.cls}${fMode === item.id ? ' active' : ''}`,
        'aria-pressed': fMode === item.id,
        onclick: () => update({ v2filter: item.id === 'all' ? null : item.id, v2rule: null, jump: null }),
      }, item.label))
    )
  );

  const search = E('input', { id: 'v2-rule-search', type: 'search', placeholder: '搜索行为规律（如 搜索、测试、diff、报错、停滞）…', value: state.v2q || '', 'aria-label': '搜索稳定规则' });
  search.addEventListener('input', e => {
    const pos = e.target.selectionStart;
    update({ v2q: e.target.value, jump: null }, { replace: true });
    const next = $('#v2-rule-search');
    if (next) { next.focus(); next.setSelectionRange(pos, pos); }
  });
  ruleSection.append(E('div', { class: 'toolbar' }, search, E('span', { class: 'meta' }, `显示 ${fmt(filteredRules.length)} / ${fmt(rules.length)} 条`)));

  if (!filteredRules.length) {
    ruleSection.append(empty('没有匹配的稳定规则', '请清空搜索关键词或切换筛选标签。'));
  } else {
    const selRule = filteredRules.find(r => r.feature === state.v2rule) || filteredRules[0];
    const listEl = E('div', { class: 'pattern-list v2-rule-list', 'aria-label': 'v2 稳定规则列表' }, ...filteredRules.map(r => {
      const isFail = r.sign > 0;
      const wStr = `${r.mean_weight_selected > 0 ? '+' : ''}${Number(r.mean_weight_selected).toFixed(4)}`;
      const techLabel = r.family === 'prim' ? r.pattern : r.pattern.replace(/ > /g, r.family === 'subsequence' ? ' ⋯ ' : ' → ');
      return E('button', {
        type: 'button',
        class: `pattern-card${r === selRule ? ' selected' : ''}`,
        'aria-pressed': r === selRule,
        onclick: () => update({ v2rule: r.feature, jump: null }),
      },
        E('div', { class: 'pattern-topline' },
          E('span', { class: 'pattern-family' }, `#${r.rank} · ${r.n_seeds}/3 种子`),
          E('span', { class: `rule-weight-tag ${isFail ? 'risk' : 'safe'}` }, wStr)
        ),
        E('div', { class: 'pattern-title' }, r.gloss || techLabel),
        E('div', { class: 'rule-tech-sub' }, techLabel),
        weightBar(r, rules)
      );
    }));

    // Rule Detail Panel
    const isFail = selRule.sign > 0;
    const wMean = `${selRule.mean_weight_selected > 0 ? '+' : ''}${Number(selRule.mean_weight_selected).toFixed(4)}`;
    const scopeIds = new Set(ts.map(x => String(x.session_id)));
    const allExamples = selRule.examples || [];
    const scopedExamples = allExamples.filter(ex => scopeIds.has(String(ex.session_id)));
    const shownExamples = scopedExamples.length ? scopedExamples : allExamples;

    const detailEl = E('section', { class: 'panel v2-detail-panel', id: 'v2-rule-detail' },
      E('div', { class: 'detail-heading' },
        E('div', { class: 'pattern-topline' },
          E('span', { class: 'pattern-family' }, `RULE #${selRule.rank} · ${selRule.family.toUpperCase()} · ${selRule.n_seeds}/3 种子一致`),
          E('span', { class: `soft-pill ${isFail ? 'coral' : 'teal'}` }, isFail ? '翻车风险信号 (+)' : '成功好习惯 (−)')
        ),
        E('h2', {}, selRule.gloss || selRule.feature),
        E('p', { class: 'rule-feature-code' }, selRule.feature),
        selRule.tokens?.length
          ? E('div', { class: 'token-chain' }, ...selRule.tokens.flatMap((tok, i) => [
              i ? E('span', { class: 'chain-arrow', 'aria-hidden': 'true' }, selRule.family === 'subsequence' ? '⋯→' : '→') : null,
              E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(tok)}` }, `${actionZh(tok)} · ${tok}`),
            ]))
          : E('div', { class: 'token-chain' }, E('span', { class: 'token', style: `border-left: 3px solid ${colorFor('prim')}` }, `推进原语 · ${selRule.pattern}`))
      ),
      E('div', { class: 'detail-section' },
        E('h3', {}, '3 个任务隔离种子的去偏权重（4101 / 4102 / 4103）'),
        E('div', { class: 'v2-seed-grid' },
          E('div', { class: `effect ${isFail ? 'failure-enriched' : 'success-enriched'}` },
            E('span', {}, '入选种子均值'),
            E('strong', {}, wMean),
            E('small', {}, `${selRule.n_seeds}/3 种子方向一致`)
          ),
          ...['4101', '4102', '4103'].map(s => {
            const wv = selRule.weights_by_seed?.[s];
            const active = wv !== null && wv !== undefined;
            return E('div', { class: `effect ${active ? (isFail ? 'failure-enriched' : 'success-enriched') : ''}` },
              E('span', {}, `Seed ${s}`),
              E('strong', {}, active ? `${wv > 0 ? '+' : ''}${Number(wv).toFixed(4)}` : '未入选'),
              E('small', {}, active ? '重拟合权重' : '稀疏置零')
            );
          })
        )
      ),
      E('div', { class: 'detail-section' },
        E('h3', {}, '真实命中轨迹案例'),
        shownExamples.length
          ? E('div', {}, ...shownExamples.map(ex => {
              const firstStep = ex.hit_steps?.length ? ex.hit_steps[0] : null;
              const hitInfo = ex.prim_value !== null && ex.prim_value !== undefined
                ? `停滞率 = ${Number(ex.prim_value).toFixed(3)}`
                : `命中步：${ex.hit_steps?.slice(0, 5).join(', ') || '—'}`;
              return E('div', { class: 'example-row' },
                E('div', { class: 'example-info' },
                  E('div', { class: 'actions-row' },
                    E('button', { class: 'table-link', type: 'button', onclick: () => navigate('evidence', { session: ex.session_id, step: firstStep, jump: null }) }, ex.session_id),
                    ex.has_snapshot ? E('span', { class: 'soft-pill teal' }, '含离线日志') : null
                  ),
                  E('span', {}, `${prettyBench(ex.benchmark)} · ${prettyModel(ex.model)} · ${ex.task_group} · ${hitInfo}`)
                ),
                E('div', { class: 'actions-row' },
                  E('span', { class: `outcome ${ex.success ? 'success' : 'failure'}` }, ex.success ? 'Success' : 'Failure'),
                  button('▶ 放入体检仪', () => loadInFlightRecorder(ex.session_id), 'secondary small'),
                  button(ex.has_snapshot ? '原始日志' : '轨迹证据', () => navigate('evidence', { session: ex.session_id, step: firstStep, jump: null }), 'small')
                )
              );
            }))
          : E('p', { class: 'caption' }, '暂无关联案例。')
      )
    );

    ruleSection.append(E('div', { class: 'library-layout' }, listEl, detailEl));
  }
  root.append(ruleSection);

  // ---------- Collapsible Poster Gallery ----------
  root.append(renderPosterGallery());
}


Object.assign(titles, {
  v2: ['ORTHOTRACE · LIVE STUDIO', '为什么有些 AI Agent 总能成功，\n有些却频繁翻车？', '基于 10,038 条真实轨迹的 Agent 行为诊断交互体验馆。', '互动体验馆'],
  traces: ['TRACE EXPLORER · AUDITED CORPUS', '每一条轨迹，\n都能找到来路。', '搜索全部 10,038 条真实轨迹，按基准、模型、框架和结果筛选；查看完整动作摘要与精确来源。离线日志快照单独标记。', '全量轨迹库'],
  map: ['BEHAVIOR MAP · GLOBAL TRANSITIONS', '从单步动作，\n看见行为路径。', '探索审计后轨迹的动作转移图。点击边或发现，继续查看上下文模式与轨迹证据。', '行为转移图谱'],
  patterns: ['CONTEXT PATTERNS · LEGACY V1', '相同行为，\n在不同上下文中意义不同。', '历史 v1 模式库：比较 303 条模式的总体关联与双轴调整估计。最终 v2 的 27 条稳定规则见互动体验馆。', '历史模式 v1'],
  compare: ['COMPARE RUNS · MATCHED CONTEXT', '同一个任务，\n为什么结局不同？', '固定原始任务及模型或执行框架，对照真实成功与失败轨迹，追踪行为差异。', '同题成败对照'],
  evidence: ['SOURCE EVIDENCE · VERIFIABLE RECORDS', '从研究结论，\n回到原始证据。', '查看 OpenTelemetry Span、工具参数与反馈，以及精确的 Parquet 来源定位。离线提供 27 份经过脱敏和截断的日志快照。', '原始日志溯源'],
});

function cleanScope() { return {benchmark: null, model: null, harness: null, outcome: null, jump: null}; }
function scrollToSection(id) {
  if (typeof document !== 'undefined') {
    document.getElementById?.(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}
function tourStep(which) {
  const reset = {...cleanScope(), v2q: null, v2filter: null};
  if (which === 'ast') navigate('v2', {...reset, v2sample: data.v2?.ast_samples.find(s => s.benchmark === 'swebench')?.session_id, jump: 'ast-alignment'});
  if (which === 'rules') navigate('v2', {...reset, v2rule: 'subsequence:code_test > code_test > code_diff', jump: 'stable-rules'});
  if (which === 'compare') navigate('compare', {...reset, ...CURATED_PAIRS[1].params});
  if (which === 'evidence') navigate('evidence', {...reset, session: '85f3f982da8d_f29ceb6e', step: '4'});
}
function renderTour() {
  const host = $('#demo-tour');
  if (!host) return;
  host.replaceChildren(E('span', {class: 'tour-label'}, E('b', {}, '快速跳转'), E('small', {}, 'GUIDED DEMO')),
    ...[['ast','AST 透视对照'],['rules','27 条稳定规律'],['compare','同题成败对照'],['evidence','原始日志溯源']].map(([id,text],i) =>
      button(text, () => tourStep(id), 'tour-button', {'aria-label': `演示步骤 ${i+1}：${text}`})));
}
function renderResearchHero() {
  const stressBars = [
    { name: 'LogReg', sub: '常规逻辑回归', score: '0.000', width: 2, cls: 'fail' },
    { name: 'XGBoost', sub: '直接树模型', score: '0.000', width: 2, cls: 'fail' },
    { name: 'OrthoTrace', sub: '去混杂 FE-Ridge / FE-XGB', score: '1.000', width: 100, cls: 'win' },
  ];
  return E('section', {class: 'research-hero'},
    E('div', {class: 'hero-copy'},
      E('div', {class: 'tiny-label'}, 'ORTHOTRACE · AGENT 行为诊断交互体验馆'),
      E('h2', {}, '为什么有些 AI Agent 总能成功，', E('br'), '有些却频繁翻车？'),
      E('p', {}, '10,038 条真实审计轨迹 · 95.9% AST 黑盒解包 · 27 条跨种子零冲突规律'),
      E('div', {class: 'actions-row hero-anchors'},
        button('01 实时体检仪', () => scrollToSection('flight-recorder'), 'hero-primary'),
        button('02 AST 透视机', () => scrollToSection('ast-alignment'), 'hero-secondary'),
        button('03 行为红黑榜', () => scrollToSection('stable-rules'), 'hero-secondary')
      )
    ),
    E('div', {class: 'hero-stress-card', 'aria-label': '抗混杂压力测试 Precision@4 对比'},
      E('div', {class: 'stress-head'},
        E('span', {class: 'stress-kicker'}, '抗混杂压力测试 · PRECISION@4'),
        E('span', {class: 'stress-note'}, '强联合混杂下真信号识别率')
      ),
      E('div', {class: 'stress-bars'}, ...stressBars.map(b =>
        E('div', {class: `stress-row ${b.cls}`},
          E('div', {class: 'stress-label'}, E('strong', {}, b.name), E('span', {}, b.sub)),
          E('div', {class: 'stress-track'}, E('div', {class: 'stress-fill', style: `width:${b.width}%`})),
          E('span', {class: 'stress-val'}, b.score)
        )
      )),
      E('div', {class: 'stress-foot'},
        E('span', {}, 'LOHO 跨框架 TH 0.594'),
        E('span', {}, '3 种子零符号冲突'),
        E('span', {}, '100% 真实轨迹')
      )
    )
  );
}
const POSTERS = [
  ['poster_fig1_audit_alignment.png','审计与跨框架对齐','SWE-bench 标签审计、AST 工具恢复与代码语义拆分'],
  ['poster_fig2_deconfounding_ood.png','去混杂与冷迁移','强联合混杂压力测试与 LOHO 跨框架迁移'],
  ['poster_fig3_ablation_baselines.png','主实验与消融','3 个任务隔离种子的主表与阶梯消融'],
  ['poster_fig4_stable_rules.png','稳定行为规则','失败风险与成功关联规则的权重对照'],
];
function renderPosterGallery() {
  const details = E('details', {class: 'poster-gallery section-gap'},
    E('summary', {}, E('span', {}, '研究结果图集'), E('small', {}, '4 张高清 Poster · 展开查看 · 点击放大')),
    E('div', {class: 'poster-grid'}, ...POSTERS.map(([file,title,caption]) => E('button', {type: 'button', class: 'poster-card', onclick: () => openLightbox({path: `assets/figures/${file}`, title, caption})},
      E('img', {src: `assets/figures/${file}`, alt: title, loading: 'lazy'}), E('strong', {}, title), E('span', {}, caption)))));
  return details;
}
function weightBar(rule, rules) {
  const max = Math.max(...rules.map(r => Math.abs(r.mean_weight_selected)), .001);
  const width = Math.abs(rule.mean_weight_selected)/max*50;
  return E('div', {class: 'rule-weight', 'aria-label': `去偏权重 ${rule.mean_weight_selected}`},
    E('span', {class: `weight-fill ${rule.sign > 0 ? 'risk' : 'protect'}`, style: `width:${width}%;${rule.sign > 0 ? 'left:50%' : 'right:50%'}`}),
    E('i', {class: 'weight-zero', 'aria-hidden': 'true'}));
}
function highlightPython(code, calls) {
  const functions = new Set(calls.map(c => c.func));
  const pre = E('pre', {class: 'code-block python-code', tabindex: '0', 'aria-label': '原始 Python 代码，工具函数高亮'});
  const re = /#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b[A-Za-z_]\w*\b|\b\d+(?:\.\d+)?\b/g;
  let last = 0;
  for (const m of code.matchAll(re)) {
    pre.append(code.slice(last,m.index));
    const word = m[0];
    const fn = functions.has(word);
    const cls = word.startsWith('#') ? 'syntax-comment' : /^["']/.test(word) ? 'syntax-string' : fn ? 'syntax-function' : /^(import|from|as|def|return|if|else|elif|for|in|while|try|except|with|True|False|None|print|class|raise|and|or|not|pass)$/.test(word) ? 'syntax-keyword' : /^\d/.test(word) ? 'syntax-number' : '';
    pre.append(cls ? E('span', {class: cls, ...(fn ? {'data-func': word} : {})},word) : word);
    last = m.index + word.length;
  }
  pre.append(code.slice(last));
  return pre;
}
function markCall(row, func, active) {
  const parent = row.closest('.v2-ast-grid');
  if (!parent) return;
  for (const el of parent.querySelectorAll('[data-func]')) if (el.dataset.func === func) el.classList.toggle('call-highlight', active);
}
function renderMetadataEvidence(host, id) {
  host.replaceChildren();
  const t = data.traces.find(x => x.session_id === id);
  if (!t) { host.append(empty('未找到该轨迹', '请从全量轨迹浏览器选择有效的 Session ID。')); return; }
  host.append(notice('此轨迹可查看动作摘要与精确来源，尚未打包完整离线日志。完整 Span 需原始 Parquet 数据与本地 API（?mode=local）。'), sourcePanel(t, null));
  const sample = data.v2?.ast_samples.find(s => s.session_id === id);
  if (sample) host.append(panel('已收录 AST 代码证据', '可直接查看打包的真实 Python 代码与标准动作映射。', E('div', {class:'panel-body'}, button('查看 AST 对照', () => navigate('v2', {v2sample:id, jump:'ast-alignment'})))));
  host.append(panel('轨迹动作摘要', '来自 traces.json；不是完整原始日志。', E('div', {class: 'panel-body token-chain'}, ...(t.actions || []).map(a => E('span', {class: 'token', style:`border-left:3px solid ${colorFor(a)}`}, a)))));
}
function renderTraces(root, ts) {
  const snapshotIds = new Set(data.manifest.snapshot_sessions || []);
  const q = (state.traceq || '').trim().toLowerCase();
  const matches = ts.filter(t => (!state.offline || snapshotIds.has(t.session_id)) && (!q || [t.session_id,t.task_group,t.benchmark,t.model,t.harness,...(t.actions||[])].join(' ').toLowerCase().includes(q)));
  const size = 25, pages = Math.max(1,Math.ceil(matches.length/size));
  const page = Math.min(pages,Math.max(1,parseInt(state.tracepage,10)||1));
  const search = E('input', {id:'trace-search',type:'search',value:state.traceq||'',placeholder:'搜索任务、Session、模型或动作…','aria-label':'搜索全量轨迹'});
  search.addEventListener('input', e => { const pos=e.target.selectionStart; update({traceq:e.target.value,tracepage:null},{replace:true}); const next=$('#trace-search'); next?.focus(); next?.setSelectionRange(pos,pos); });
  root.append(E('section', {class:'panel corpus-panel'}, E('div',{class:'panel-head'},E('div',{},E('h2',{},'全量审计轨迹'),E('p',{},`${fmt(matches.length)} 条匹配 · 每页 ${size} 条 · 27 份离线日志快照`)),badge('REAL DATA ONLY','teal')),
    E('div',{class:'panel-body corpus-toolbar'},search,button(state.offline ? '显示全部轨迹' : '只看离线日志',()=>update({offline:state.offline?null:'1',tracepage:null}),'secondary small',{'aria-pressed':!!state.offline})),
    matches.length ? E('div',{class:'table-scroll'},E('table',{},E('thead',{},E('tr',{},...['任务 / Session','模型 / 框架','结果','动作数','可用证据'].map(x=>E('th',{scope:'col'},x)))),
      E('tbody',{},...matches.slice((page-1)*size,page*size).map(t=>E('tr',{},
        E('td',{},E('button',{type:'button',class:'table-link',onclick:()=>update({trace:t.session_id})},t.task_group),E('div',{class:'small-mono'},t.session_id)),
        E('td',{},prettyModel(t.model),E('div',{class:'meta'},t.harness)),E('td',{},statusBadge(t)),E('td',{},fmt(t.actions?.length)),
        E('td',{},E('div',{class:'actions-row'},button('▶ 体检仪',()=>loadInFlightRecorder(t.session_id),'secondary small'),button(snapshotIds.has(t.session_id)?'原始日志快照':'动作摘要',()=>navigate('evidence',{session:t.session_id,step:null,jump:null}),'secondary small')))))))) : empty('没有匹配的轨迹','清空搜索或放宽顶部筛选范围。'),
    E('div',{class:'pagination'},button('上一页',()=>update({tracepage:page-1}),'secondary small',{disabled:page===1}),E('span',{'aria-live':'polite'},`${page} / ${pages}`),button('下一页',()=>update({tracepage:page+1}),'secondary small',{disabled:page===pages}))));
  const selected = matches.find(t=>t.session_id===state.trace);
  if (selected) root.append(panel(selected.task_group,`${selected.session_id} · ${prettyModel(selected.model)} · ${selected.harness}`,E('div',{class:'panel-body'},
    E('div',{class:'actions-row'},statusBadge(selected),button('▶ 放入体检仪',()=>loadInFlightRecorder(selected.session_id),'small'),button('查看证据',()=>navigate('evidence',{session:selected.session_id,step:null,jump:null}),'secondary small'),button('导出轨迹摘要',()=>downloadJSON(selected,`orthotrace-${selected.session_id}.json`),'secondary small')),
    E('div',{class:'token-chain spaced'},...(selected.actions||[]).map((a,i)=>E('span',{class:'token',title:`动作 ${i+1}`,style:`border-left:3px solid ${colorFor(a)}`},a))))));
}

async function boot() {
  readState();
  window.addEventListener('hashchange', () => { readState(); render(); });
  const files = ['overview.json', 'traces.json', 'patterns.json', 'evidence_manifest.json', 'v2_demo.json'];
  const results = await Promise.allSettled(files.map(file => fetchJSON(`data/${file}`)));
  results.forEach((r, i) => {
    const file = files[i];
    if (r.status === 'fulfilled') {
      if (i === 0) data.overview = r.value || {};
      if (i === 1) data.traces = Array.isArray(r.value) ? r.value : [];
      if (i === 2) data.patterns = Array.isArray(r.value) ? r.value : [];
      if (i === 3) data.manifest = r.value || {};
      if (i === 4) data.v2 = r.value || null;
    } else {
      data.errors.push({ file, error: r.reason.message });
    }
  });
  if (data.errors.some(e => e.file === 'traces.json')) {
    $('#load-status').replaceChildren(E('div', { class: 'view-error' },
      E('h2', {}, 'Research data could not be loaded'),
      E('p', {}, 'Serve explorer/dist over HTTP and ensure data/traces.json is present.'),
      E('p', { class: 'caption' }, data.errors.map(e => `${e.file}: ${e.error}`).join(' · ')),
      button('Retry loading', () => location.reload())
    ));
    return;
  }
  $('#revision').textContent = data.overview.dataset_revision ? `COMMIT / ${String(data.overview.dataset_revision).slice(0, 12)}` : 'DATASET / pinned local';
  setupFilters();
  $('#load-status').hidden = true;
  $('#load-status').style.display = 'none';
  $('#app-content').hidden = false;
  render();
}
boot();
})();
