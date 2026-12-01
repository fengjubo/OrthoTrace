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

// Warm editorial action palette aligned with Claude-style paper theme
const ACTION_COLORS = {
  retrieve: '#2E6F52',
  search: '#2E6F52',
  read: '#3D8263',
  code: '#5C6F7E',
  code_inspect: '#6E7D8B',
  code_edit: '#2E6F52',
  code_test: '#A8732E',
  code_diff: '#2E6F52',
  code_exec_script: '#546E85',
  code_other: '#7E6D86',
  code_text: '#8C7A6B',
  prim: '#B83B2E',
  modify: '#A8732E',
  access: '#7E6D86',
  auth: '#7E6D86',
  api_error: '#B83B2E',
  missing_output: '#B83B2E',
  finish: '#1F1E1C',
  text: '#8C877E',
  communicate: '#4A7F68',
  plan: '#6C7D47',
  other_tool: '#7E786E',
};
const fallbackColors = ['#5C6F7E', '#3D8263', '#A8732E', '#7E6D86', '#8C7A6B', '#C96442', '#6E6A63'];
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

const isEn = () => state.lang === 'en';
const T = (zh, en) => (isEn() ? en : zh);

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
  prim: '推进指标',
};
const ACTION_EN = {
  search: 'Search',
  read: 'Read',
  retrieve: 'Retrieve',
  modify: 'Modify',
  code: 'Code',
  code_inspect: 'Inspect Code',
  code_edit: 'Edit Code',
  code_test: 'Run Tests',
  code_diff: 'Check Diff',
  code_exec_script: 'Run Script',
  code_other: 'Code Op',
  code_text: 'Code Block',
  api_error: 'API Error',
  missing_output: 'Missing Output',
  communicate: 'Communicate',
  other_tool: 'Domain Tool',
  text: 'Reasoning',
  finish: 'Finish',
  plan: 'Plan',
  auth: 'Auth',
  access: 'Access',
  prim: 'Progression Metric',
};
const actionLabel = a => (isEn() ? ACTION_EN : ACTION_ZH)[String(a || '')] || String(a || '');
const actionZh = a => actionLabel(a);
const cleanRuleGloss = text => String(text || '').replace(/\s*[（(]\s*v2[^）)]*[）)]\s*/gi, '').trim();

const RULE_GLOSS_EN = {
  'ngram:search > search > read': 'Read source documents right after consecutive searches (avoid staying at snippet level)',
  'subsequence:code_test > code_test > code_diff': 'Audit changes with git diff/status after multi-round testing',
  'subsequence:read > other_tool > other_tool': 'Read context first before running consecutive domain tools',
  'subsequence:read > search > read': 'Read → follow-up search → read again to verify',
  'unigram:read': 'Actively read full documents/details instead of guessing',
  'ngram:communicate > other_tool': 'Clarify with the user before invoking domain tools',
  'subsequence:search > read > read': 'Read multiple documents deeply after searching',
  'subsequence:search > communicate > modify': 'Search → confirm with user → apply targeted modification',
  'ngram:search > read > read': 'Follow a search immediately with consecutive document reads',
  'ngram:search > read': 'Read document/details immediately after searching',
  'subsequence:search > search > search': 'Repeated searching without reading or making progress (search stagnation)',
  'subsequence:search > modify': 'Locate target via search before modifying state',
  'subsequence:search > search': 'Repeated search loop signal',
  'prim:repeat_stagnation_rate': 'Fraction of steps repeating the same (tool, normalized args) call',
  'ngram:api_error > api_error > api_error': '3 consecutive API errors (infrastructure or rate-limit failure)',
  'ngram:communicate > text': 'Summarize clearly after communicating with the user',
  'subsequence:other_tool > modify': 'Modify directly after domain tools without reading to verify',
  'ngram:text > modify': 'Modify directly after plain-text reasoning without verification',
  'subsequence:text > other_tool > text': 'Structured cadence of planning → tool execution → summary',
  'subsequence:code_edit > code_diff > code_diff': 'Repeatedly inspect git diff after editing code',
  'ngram:code_test > code_test > code_test': 'Iteratively run tests to verify patch behavior',
  'ngram:other_tool > communicate > communicate': 'Follow tool actions with multi-turn user confirmation',
  'subsequence:read > read': 'Cross-check information across multiple reads',
  'ngram:code_exec_script > code_test': 'Run a custom repro script before the test suite',
  'subsequence:search > read > modify': 'Full loop of search → read verification → state modification',
  'subsequence:code_test > code_diff': 'Follow test execution immediately with diff audit',
  'subsequence:communicate > communicate > other_tool': 'Clarify across multiple turns before calling tools',
};
const ruleTitle = r => (isEn() ? (RULE_GLOSS_EN[r.feature] || r.pattern || r.feature) : (cleanRuleGloss(r.gloss) || r.pattern || r.feature));

function countDistinctStepActions(steps) {
  const seen = new Set();
  for (const st of steps || []) {
    const acts = (st.v2_calls || []).map(c => c.action).filter(Boolean);
    const key = acts[0] || '';
    if (key) seen.add(key);
  }
  return seen.size;
}

function partitionAstSteps(steps, maxFeatured = 3) {
  const list = Array.isArray(steps) ? steps : [];
  const featured = [];
  const rest = [];
  const seenActions = new Set();
  for (const st of list) {
    const primary = (st.v2_calls || []).map(c => c.action).filter(Boolean)[0] || '';
    if (featured.length < maxFeatured && (!primary || !seenActions.has(primary))) {
      featured.push(st);
      if (primary) seenActions.add(primary);
    } else {
      rest.push(st);
    }
  }
  return { featured, rest };
}

const FLIGHT_PRESETS = [
  {
    id: '33b8f9e350cf_71151f69',
    badge: '同题失败：只搜不读',
    badgeEn: 'Same-Task Fail: Search Only',
    tag: 'BrowseComp+ #524 · DeepSeek-V3.2 · 14 步',
    tagEn: 'BrowseComp+ #524 · DeepSeek-V3.2 · 14 steps',
    blurb: '连续检索却未读取原文，风险分逐步升高',
    blurbEn: 'Repeated searches without reading source docs push risk upward',
    tone: 'coral',
  },
  {
    id: '8eafd208fd5d_f1f39a4f',
    badge: '同题成功：搜完精读',
    badgeEn: 'Same-Task Pass: Search & Read',
    tag: 'BrowseComp+ #524 · DeepSeek-V3.2 · 15 步',
    tagEn: 'BrowseComp+ #524 · DeepSeek-V3.2 · 15 steps',
    blurb: '检索后及时读取查证，风险分稳步下降',
    blurbEn: 'Reading documents right after searching steadily lowers risk',
    tone: 'teal',
  },
  {
    id: '33b8f9e350cf_f190ce27',
    badge: '环境故障：API 连续报错',
    badgeEn: 'Env Fault: Repeated API Errors',
    tag: 'BrowseComp+ #714 · DeepSeek-V3.2 · 11 步',
    tagEn: 'BrowseComp+ #714 · DeepSeek-V3.2 · 11 steps',
    blurb: '重复检索叠加连续 3 步 API 报错',
    blurbEn: 'Repeated search loops compounded by 3 consecutive API errors',
    tone: 'coral',
  },
  {
    id: '76ffe9f5cfd9_623a90dc',
    badge: '代码型任务：完整闭环',
    badgeEn: 'Code Harness: Full Loop',
    tag: 'Tau2 Retail · GPT-5.2 · AST 拆解 13 步',
    tagEn: 'Tau2 Retail · GPT-5.2 · AST 13 steps',
    blurb: '检索、读取、沟通与修改形成完整闭环',
    blurbEn: 'Search, read, user confirmation, and state edit form a clean loop',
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
  if (state.lang !== 'en' && state.lang !== 'zh') {
    try {
      const saved = typeof localStorage !== 'undefined' ? localStorage.getItem('orthotrace_lang') : null;
      if (saved === 'en') state.lang = 'en';
      else delete state.lang;
    } catch {}
  } else if (state.lang === 'zh') {
    delete state.lang;
  }
}

function setLang(lang) {
  const next = lang === 'en' ? 'en' : null;
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem('orthotrace_lang', next || 'zh');
  } catch {}
  update({ lang: next }, { replace: true });
}

function applyChromeLocale() {
  const en = isEn();
  if (document.documentElement?.setAttribute) {
    document.documentElement.setAttribute('lang', en ? 'en' : 'zh-CN');
  }
  const navLabels = {
    'flight-recorder': en ? 'Playback' : '轨迹回放',
    'ast-alignment': en ? 'AST Parsing' : 'AST 拆解',
    'stable-rules': en ? 'Stable Rules' : '行为规律',
    traces: en ? 'All Traces' : '全部轨迹',
  };
  for (const a of document.querySelectorAll('#navigation a[data-nav]')) {
    const lbl = navLabels[a.dataset.nav];
    if (lbl) a.textContent = lbl;
  }
  for (const btn of document.querySelectorAll('#lang-switch button[data-lang]')) {
    const active = (btn.dataset.lang === 'en') === en;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  const skip = $('#skip-link');
  if (skip) skip.textContent = en ? 'Skip to content' : '跳至主内容';
  const fh = $('#filter-heading-label');
  if (fh) fh.textContent = en ? 'Dataset Scope' : '数据筛选';
  const lb = $('#label-benchmark');
  if (lb) lb.textContent = en ? 'Benchmark' : '基准 Benchmark';
  const lm = $('#label-model');
  if (lm) lm.textContent = en ? 'Model' : '模型 Model';
  const lh = $('#label-harness');
  if (lh) lh.textContent = en ? 'Harness' : '执行框架 Harness';
  const lo = $('#label-outcome');
  if (lo) lo.textContent = en ? 'Outcome' : '结果 Outcome';
  const rf = $('#reset-filters');
  if (rf) rf.textContent = en ? 'Reset' : '重置筛选';
  const fb0 = $('#filter-benchmark option[value=""]');
  if (fb0) fb0.textContent = en ? 'All Benchmarks (6)' : '全部基准 (6)';
  const fm0 = $('#filter-model option[value=""]');
  if (fm0) fm0.textContent = en ? 'All Models (5)' : '全部模型 (5)';
  const fh0 = $('#filter-harness option[value=""]');
  if (fh0) fh0.textContent = en ? 'All Harnesses (5)' : '全部框架 (5)';
  const fo0 = $('#filter-outcome option[value=""]');
  if (fo0) fo0.textContent = en ? 'All Outcomes' : '全部结果';
  const fo1 = $('#filter-outcome option[value="success"]');
  if (fo1) fo1.textContent = en ? 'Success (score = 1)' : '成功 (score = 1)';
  const fo2 = $('#filter-outcome option[value="failure"]');
  if (fo2) fo2.textContent = en ? 'Failure (score < 1)' : '失败 (score < 1)';
  const fl = $('#footer-left');
  if (fl) fl.textContent = 'OrthoTrace · SJTU AI3602';
  const fr = $('#footer-right');
  if (fr) fr.textContent = en ? '10,038 Real Trajectories · Auditable Raw Logs' : '基于 10,038 条真实轨迹 · 支持原始日志溯源';
  const lbc = $('#lightbox-close');
  if (lbc) lbc.textContent = en ? 'Close' : '关闭';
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

function setActiveNav(navId) {
  for (const a of document.querySelectorAll('#navigation a')) {
    const active = a.dataset.nav === navId;
    a.classList.toggle('active', active);
    if (active) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}

function setupScrollSpy() {
  if (typeof window === 'undefined' || !window.addEventListener) return;
  let ticking = false;
  window.addEventListener('scroll', () => {
    if (ticking || (state.view || 'v2') !== 'v2') return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const ids = ['flight-recorder', 'ast-alignment', 'stable-rules'];
      let current = ids[0];
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top <= 140) current = id;
      }
      setActiveNav(current);
    });
  }, { passive: true });
}

function setupFilters() {
  for (const key of ['benchmark', 'model', 'harness']) {
    const el = $(`#filter-${key}`);
    if (!el) continue;
    for (const v of unique(data.traces.map(t => t[key]))) {
      const txt = key === 'benchmark' ? prettyBench(v) : key === 'model' ? prettyModel(v) : v;
      el.append(E('option', { value: v }, txt));
    }
    el.addEventListener('change', e => update({ [key]: e.target.value }));
  }
  const outcomeEl = $('#filter-outcome');
  if (outcomeEl) outcomeEl.addEventListener('change', e => update({ outcome: e.target.value }));
  const resetEl = $('#reset-filters');
  if (resetEl) resetEl.addEventListener('click', () => update({ benchmark: null, model: null, harness: null, outcome: null, edge: null }));

  const brandLink = $('.brand');
  if (brandLink) {
    brandLink.addEventListener('click', e => {
      e.preventDefault();
      if ((state.view || 'v2') === 'v2') {
        setActiveNav('flight-recorder');
        if (typeof window !== 'undefined' && window.scrollTo) window.scrollTo({ top: 0, behavior: 'smooth' });
      } else {
        navigate('v2', { jump: null });
      }
    });
  }

  for (const a of document.querySelectorAll('#navigation a[data-nav]')) {
    a.addEventListener('click', e => {
      e.preventDefault();
      const target = a.dataset.nav;
      if (target === 'traces') {
        navigate('traces', { jump: null });
      } else if ((state.view || 'v2') === 'v2') {
        setActiveNav(target);
        scrollToSection(target);
      } else {
        navigate('v2', { jump: target });
      }
    });
  }

  for (const btn of document.querySelectorAll('#lang-switch button[data-lang]')) {
    btn.addEventListener('click', () => setLang(btn.dataset.lang));
  }
  setupScrollSpy();

  const lbClose = $('#lightbox-close');
  const lb = $('#lightbox');
  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lb) lb.addEventListener('click', e => { if (e.target === lb) closeLightbox(); });
  if (typeof window !== 'undefined') window.addEventListener('keydown', e => { if (e.key === 'Escape') closeLightbox(); if (e.key === 'Tab' && lb && !lb.hidden) { e.preventDefault(); lbClose?.focus(); } });
}

function render() {
  if (!data.traces.length && data.errors.some(x => x.file === 'traces.json')) return;
  stopPlayback();
  applyChromeLocale();
  const view = state.view || 'v2';
  const tMap = isEn() ? titlesEn : titles;
  const [eyebrow, title, description, short] = tMap[view] || tMap.v2;
  const eyebrowEl = $('#page-eyebrow');
  const titleEl = $('#page-title');
  const descEl = $('#page-description');
  const bcEl = $('#view-breadcrumb');
  if (eyebrowEl) eyebrowEl.textContent = eyebrow;
  if (titleEl) titleEl.replaceChildren(...title.split('\n').flatMap((x, i) => i ? [E('br'), x] : [x]));
  if (descEl) descEl.textContent = description;
  if (bcEl) bcEl.textContent = short;
  document.title = view === 'v2'
    ? T('OrthoTrace：面向 LLM Agent 轨迹的跨框架对齐与固定效应模式挖掘', 'OrthoTrace: Cross-Framework Alignment and Fixed-Effect Pattern Mining for LLM Agent Trajectories')
    : `${short} · OrthoTrace`;

  if (view === 'traces') setActiveNav('traces');
  else if (view === 'v2') setActiveNav(['flight-recorder', 'ast-alignment', 'stable-rules'].includes(state.jump) ? state.jump : 'flight-recorder');
  else setActiveNav('');

  for (const k of ['benchmark', 'model', 'harness', 'outcome']) {
    const fEl = $(`#filter-${k}`);
    if (fEl) fEl.value = state[k] || '';
  }
  const ts = scoped();
  const scopeCountEl = $('#scope-count');
  if (scopeCountEl) scopeCountEl.textContent = T(`${fmt(ts.length)} / ${fmt(data.traces.length)} 条轨迹`, `${fmt(ts.length)} / ${fmt(data.traces.length)} traces`);
  const isHome = view === 'v2';
  const headingEl = $('#page-heading');
  const filterEl = $('#filter-panel');
  const tourEl = $('#demo-tour');
  if (headingEl) headingEl.hidden = isHome;
  if (filterEl) filterEl.hidden = isHome || view === 'evidence';
  if (tourEl) tourEl.hidden = true;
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
    S('marker', { id: 'arrow', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '4.5', markerHeight: '4.5', orient: 'auto-start-reverse' }, S('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#8C877E' })),
    S('marker', { id: 'arrow-active', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '4.8', markerHeight: '4.8', orient: 'auto-start-reverse' }, S('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#C96442' }))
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

  const svg = S('svg', { viewBox: `0 0 ${w} ${h}`, class: 'fr-svg', role: 'img', 'aria-label': T('风险分演变折线图', 'Cumulative risk score evolution chart') });
  svg.append(
    S('rect', { x: padL, y: padT, width: w - padL - padR, height: Math.max(0, yZero - padT), fill: 'rgba(184, 59, 46, 0.06)', rx: 4 }),
    S('rect', { x: padL, y: yZero, width: w - padL - padR, height: Math.max(0, h - padB - yZero), fill: 'rgba(46, 111, 82, 0.06)', rx: 4 }),
    S('line', { x1: padL, y1: yZero, x2: w - padR, y2: yZero, stroke: '#CFC9BC', 'stroke-width': '1', 'stroke-dasharray': '4 4' }),
    S('text', { x: padL - 7, y: padT + 9, 'text-anchor': 'end', class: 'fr-axis-label risk' }, `+${peak.toFixed(1)}`),
    S('text', { x: padL - 7, y: yZero + 3, 'text-anchor': 'end', class: 'fr-axis-label' }, '0.0'),
    S('text', { x: padL - 7, y: h - padB, 'text-anchor': 'end', class: 'fr-axis-label safe' }, `-${peak.toFixed(1)}`),
    S('text', { x: w - padR - 4, y: padT + 12, 'text-anchor': 'end', class: 'fr-zone-label risk' }, T('偏向失败 (> 0)', 'Failure-leaning (> 0)')),
    S('text', { x: w - padR - 4, y: h - padB - 6, 'text-anchor': 'end', class: 'fr-zone-label safe' }, T('偏向成功 (< 0)', 'Success-leaning (< 0)'))
  );

  if (n > 1) {
    const ghostPts = timeline.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.score).toFixed(1)}`).join(' ');
    svg.append(S('polyline', { points: ghostPts, fill: 'none', stroke: '#DDD8CD', 'stroke-width': '1.5', 'stroke-dasharray': '2 3' }));
  }

  const activeSlice = timeline.slice(0, currentStep);
  const curScore = activeSlice[activeSlice.length - 1]?.score || 0;
  const strokeColor = curScore > 0.12 ? '#B83B2E' : curScore < -0.12 ? '#2E6F52' : '#6E6A63';
  if (activeSlice.length > 1) {
    const pts = activeSlice.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.score).toFixed(1)}`).join(' ');
    svg.append(S('polyline', { points: pts, fill: 'none', stroke: strokeColor, 'stroke-width': '2.4', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  }

  timeline.forEach((p, i) => {
    const cx = xFor(i), cy = yFor(p.score);
    const isCurrent = p.step === currentStep;
    const isPast = p.step <= currentStep;
    const dotColor = p.score > 0.12 ? '#B83B2E' : p.score < -0.12 ? '#2E6F52' : '#6E6A63';
    if (isCurrent) {
      svg.append(S('circle', { cx, cy, r: 8.5, fill: strokeColor, opacity: '0.16' }));
    }
    const dot = S('circle', {
      cx, cy,
      r: isCurrent ? 4.6 : isPast ? 3 : 2.5,
      fill: isPast ? dotColor : '#CFC9BC',
      class: 'fr-dot',
      tabindex: '0',
      role: 'button',
      'aria-label': T(`Step ${p.step}: ${actionLabel(p.action)}, 风险分 ${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`, `Step ${p.step}: ${actionLabel(p.action)}, risk score ${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`),
    });
    dot.append(S('title', {}, T(`Step ${p.step} · ${actionLabel(p.action)} (${p.action})\n风险分：${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`, `Step ${p.step} · ${actionLabel(p.action)} (${p.action})\nRisk score: ${p.score >= 0 ? '+' : ''}${p.score.toFixed(2)}`)));
    dot.addEventListener('click', () => onSelectStep(p.step));
    dot.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelectStep(p.step); } });
    svg.append(dot);
  });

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
        E('h2', {}, T('01 轨迹回放：看行为如何一步步推高失败风险', '01 Trajectory Playback: How Actions Drive Failure Risk Step by Step')),
        E('p', {}, T('按时间步回放真实轨迹，基于 27 条跨模型稳定规律实时累计风险分，观察每一步操作如何推动结果偏向成功或失败。', 'Replay real trajectories step by step and accumulate risk scores from the 27 cross-model stable rules to see how each action shifts the outcome.'))
      )
    )
  );

  if (!trace || !trace.actions.length) {
    section.append(empty(T('暂无可回放轨迹', 'No playable trajectory available'), T('请确认 traces.json 已正确加载。', 'Please verify that traces.json is loaded properly.')));
    return section;
  }

  const isPreset = FLIGHT_PRESETS.some(p => p.id === trace.session_id);
  const presetStrip = E('div', { class: 'fr-presets', role: 'group', 'aria-label': T('典型轨迹案例', 'Curated trajectory cases') },
    ...FLIGHT_PRESETS.map(p => E('button', {
      type: 'button',
      class: `fr-preset ${p.tone}${trace.session_id === p.id ? ' active' : ''}`,
      'aria-pressed': trace.session_id === p.id,
      onclick: () => update({ fr: p.id, jump: null }),
    },
      E('div', { class: 'fr-preset-top' },
        E('span', { class: `status-indicator ${p.tone}` }),
        E('strong', {}, isEn() ? p.badgeEn : p.badge)
      ),
      E('span', { class: 'fr-preset-meta' }, isEn() ? p.tagEn : p.tag),
      E('small', {}, isEn() ? p.blurbEn : p.blurb)
    ))
  );
  section.append(presetStrip);

  if (!isPreset) {
    section.append(E('div', { class: 'fr-custom-bar' },
      E('span', {}, T(`当前载入轨迹：${prettyBench(trace.benchmark)} · ${trace.task_group} · ${prettyModel(trace.model)}（${trace.actions.length} 步）`, `Loaded trajectory: ${prettyBench(trace.benchmark)} · ${trace.task_group} · ${prettyModel(trace.model)} (${trace.actions.length} steps)`)),
      button(T('返回默认案例', 'Back to default case'), () => update({ fr: defaultId, jump: null }), 'secondary small whitespace-nowrap shrink-0')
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
      E('span', {}, T(`${prettyModel(trace.model)} · ${trace.harness} · 共 ${totalSteps} 步`, `${prettyModel(trace.model)} · ${trace.harness} · ${totalSteps} steps`)),
      trace.isAstUnpacked ? E('span', { class: 'soft-pill teal' }, T(`已由 AST 拆解（原始日志折叠为 ${trace.v1Length} 段代码）`, `AST-unpacked (originally ${trace.v1Length} opaque code blocks)`)) : null
    ),
    E('div', { class: 'fr-meta-right' },
      button(T('查看原始日志 →', 'Raw Logs →'), () => navigate('evidence', { session: trace.session_id, step: null, jump: null }), 'text-link-btn whitespace-nowrap shrink-0')
    )
  );

  const playBtn = E('button', { type: 'button', class: 'button fr-play-btn whitespace-nowrap shrink-0' }, T('▶ 自动回放', '▶ Auto Play'));
  const resetBtn = E('button', { type: 'button', class: 'button secondary small whitespace-nowrap shrink-0' }, T('从第 1 步开始', 'Reset to Step 1'));
  const slider = E('input', { type: 'range', min: '1', max: String(totalSteps), value: String(currentStep), class: 'fr-slider', 'aria-label': T('当前回放步数', 'Current playback step') });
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
    const verdictTitle = isRisk
      ? T('偏向失败 · 风险行为占优', 'Failure-leaning · Risk cues dominate')
      : isSafe
        ? T('偏向成功 · 正向行为占优', 'Success-leaning · Positive habits dominate')
        : T('信号中性 · 尚无明显偏向', 'Neutral · No strong lean yet');

    playBtn.textContent = playing
      ? T('⏸ 暂停回放', '⏸ Pause')
      : currentStep >= totalSteps
        ? T('▶ 重新回放', '▶ Replay')
        : T('▶ 继续回放', '▶ Resume');
    slider.value = String(currentStep);
    stepReadout.textContent = `Step ${currentStep} / ${totalSteps}`;

    if (!revealed) {
      guessSlot.replaceChildren(
        E('button', {
          type: 'button',
          class: 'button fr-reveal-btn whitespace-nowrap shrink-0',
          onclick: () => { revealed = true; paintFrame(); },
        }, T('查看真实结果', 'Show Ground Truth'))
      );
    } else {
      const finalScore = timeline[totalSteps - 1].score;
      const predictedFail = finalScore > 0;
      const agreed = (predictedFail && !trace.success) || (!predictedFail && trace.success);
      guessSlot.replaceChildren(
        E('span', { class: `fr-verdict-pill ${trace.success ? 'safe' : 'risk'}` },
          trace.success ? T('真实结果：成功 (Success)', 'Outcome: Success') : T('真实结果：失败 (Failure)', 'Outcome: Failure')
        ),
        E('span', { class: 'fr-agree-note' }, agreed ? T('与累计分方向一致', 'Matches cumulative score') : T('边界案例，可查看原始日志', 'Edge case — inspect raw logs')),
        E('button', {
          type: 'button',
          class: 'text-link-btn whitespace-nowrap shrink-0',
          onclick: () => { revealed = false; paintFrame(); },
        }, T('隐藏结果', 'Hide'))
      );
    }

    const gaugeMax = 1.2;
    const magPct = Math.min(50, (Math.abs(score) / gaugeMax) * 50);
    const fillStyle = score >= 0
      ? `left:50%;width:${magPct.toFixed(1)}%`
      : `left:${(50 - magPct).toFixed(1)}%;width:${magPct.toFixed(1)}%`;
    const needlePct = Math.max(2, Math.min(98, 50 + (score / gaugeMax) * 50));

    leftPane.replaceChildren(
      E('div', { class: `fr-score-hero ${verdictCls}` },
        E('div', {},
          E('span', { class: 'fr-small-label' }, T(`前 ${currentStep} 步累计风险分`, `Cumulative risk score (first ${currentStep} steps)`)),
          E('div', { class: 'fr-verdict-text' }, verdictTitle),
          E('div', { class: 'fr-score-scale-note' }, T('分数 > 0 偏向失败，< 0 偏向成功', 'Score > 0 leans toward failure; < 0 leans toward success'))
        ),
        E('div', { class: 'fr-score-number' }, `${score >= 0 ? '+' : ''}${score.toFixed(2)}`)
      ),
      E('div', { class: 'fr-gauge' },
        E('div', { class: 'fr-gauge-labels' },
          E('span', { class: 'safe' }, T('−1.2 偏向成功', '−1.2 Success')),
          E('span', {}, T('0.0 中性', '0.0 Neutral')),
          E('span', { class: 'risk' }, T('+1.2 偏向失败', '+1.2 Failure'))
        ),
        E('div', { class: 'fr-gauge-track' },
          E('div', { class: 'fr-gauge-zero' }),
          E('div', { class: `fr-gauge-fill ${score > 0 ? 'risk' : 'safe'}`, style: fillStyle }),
          E('div', { class: `fr-gauge-needle ${verdictCls}`, style: `left:${needlePct.toFixed(1)}%` })
        )
      ),
      E('div', { class: 'fr-chart-box' },
        E('div', { class: 'fr-chart-head' },
          E('span', { class: 'fr-small-label' }, T('风险分随步数演变（点击节点跳转）', 'Risk trajectory across steps (click any point)')),
          E('span', { class: 'fr-chart-cur' }, T(`当前动作：${actionLabel(snap.action)} (${snap.action})`, `Action: ${actionLabel(snap.action)} (${snap.action})`))
        ),
        renderRiskChart(timeline, currentStep, s => {
          stopPlayback();
          playing = false;
          currentStep = s;
          paintFrame();
        })
      )
    );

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
          E('div', { class: 'fr-hit-title' }, ruleTitle(r)),
          E('div', { class: 'fr-hit-sub' },
            E('code', {}, r.pattern),
            isNew
              ? E('span', { class: 'fr-new-tag' }, T(`Step ${currentStep} 新触发`, `New at Step ${currentStep}`))
              : E('span', {}, T(`Step ${firstHitStep.get(r.feature)} 起触发`, `Active since Step ${firstHitStep.get(r.feature)}`))
          )
        ),
        E('span', { class: `fr-hit-weight ${isRiskRule ? 'risk' : 'safe'}` }, wStr)
      );
    };

    const hitsBody = E('div', { class: 'fr-hits-list' });
    if (!riskHits.length && !safeHits.length) {
      hitsBody.append(E('div', { class: 'fr-hits-empty' }, T('前几步尚在积累行为序列，点击「▶ 自动回放」或拖动滑块查看触发规律。', 'Early steps are still accumulating actions. Click Auto Play or drag the slider to inspect triggered rules.')));
    } else {
      if (riskHits.length) {
        hitsBody.append(
          E('div', { class: 'fr-hit-group-label risk' }, T(`容易失败的行为（${riskHits.length} 条）`, `Failure-Associated Rules (${riskHits.length})`)),
          ...riskHits.map(makeHitCard)
        );
      }
      if (safeHits.length) {
        hitsBody.append(
          E('div', { class: 'fr-hit-group-label safe' }, T(`有助成功的行为（${safeHits.length} 条）`, `Success-Associated Rules (${safeHits.length})`)),
          ...safeHits.map(makeHitCard)
        );
      }
    }

    rightPane.replaceChildren(
      E('div', { class: 'fr-pane-head' },
        E('span', { class: 'fr-small-label' }, T(`当前已触发规律（${snap.hits.length} / 27）`, `Triggered Rules (${snap.hits.length} / 27)`)),
        E('span', { class: 'fr-pane-tip' }, T('点击卡片查看规律详情', 'Click a card to inspect rule'))
      ),
      hitsBody
    );

    timelineWrap.replaceChildren(
      E('div', { class: 'fr-timeline-head' },
        E('span', { class: 'fr-small-label' }, T('动作序列时间轴（点击任意步骤跳转）', 'Action Timeline (click any step)')),
        E('span', { class: 'fr-pane-tip' }, T(`已回放 ${currentStep} / ${totalSteps} 步`, `Replayed ${currentStep} / ${totalSteps} steps`))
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
          E('strong', {}, actionLabel(p.action)),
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

function renderAstStepCard(selSample, st) {
  return E('div', { class: 'v2-ast-step' },
    E('div', { class: 'v2-ast-step-head' },
      E('div', { class: 'actions-row' },
        E('strong', {}, `LLM Step ${st.step}`),
        E('span', { class: 'soft-pill coral' }, T(`未拆解时：${st.v1_action}`, `Before AST: ${st.v1_action}`)),
        E('span', { class: 'soft-pill neutral' }, T(`解析方式：${st.parse_mode}`, `Parser: ${st.parse_mode}`))
      ),
      button(T(`Step ${st.step} 原始日志 →`, `Step ${st.step} Raw Log →`), () => navigate('evidence', { session: selSample.session_id, step: st.step, jump: null }), 'text-link-btn whitespace-nowrap shrink-0')
    ),
    E('div', { class: 'v2-ast-grid' },
      E('div', { class: 'v2-code-pane' },
        E('div', { class: 'v2-pane-label' }, T('原始 Python 代码（悬停右侧动作可联动高亮函数）', 'Raw Python Code (hover calls on the right to highlight)')),
        highlightPython(st.raw_code || '(empty)', st.v2_calls)
      ),
      E('div', { class: 'v2-ast-pane' },
        E('div', { class: 'v2-pane-label' }, T(`AST 拆解结果 → 标准动作（${st.v2_calls.length} 次调用）`, `AST-Unpacked Standard Actions (${st.v2_calls.length} call${st.v2_calls.length === 1 ? '' : 's'})`)),
        E('div', { class: 'v2-call-list' }, ...st.v2_calls.map((c, idx) =>
          E('div', { class: 'v2-call-row', tabindex: '0', 'data-func': c.func,
            onmouseenter: e => markCall(e.currentTarget, c.func, true), onmouseleave: e => markCall(e.currentTarget, c.func, false),
            onfocus: e => markCall(e.currentTarget, c.func, true), onblur: e => markCall(e.currentTarget, c.func, false) },
            E('span', { class: 'event-index' }, String(idx + 1).padStart(2, '0')),
            E('div', { class: 'v2-call-main' },
              E('code', {}, `${c.func}(${c.args_preview || ''})`),
              E('span', { class: 'v2-arrow' }, '→'),
              E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(c.action)}` }, `${actionLabel(c.action)} (${c.action})`),
              c.is_finish ? E('span', { class: 'soft-pill neutral' }, T('终止排除', 'Terminal excluded')) : null
            )
          )
        ))
      )
    )
  );
}

function renderV2Lab(root, ts) {
  const v2 = data.v2;
  if (!v2 || !Array.isArray(v2.stable_rules)) {
    root.append(empty(T('演示数据未加载', 'Demo data not loaded'), T('请确认 explorer/dist/data/v2_demo.json 存在并通过 HTTP 服务访问。', 'Ensure explorer/dist/data/v2_demo.json exists and is served over HTTP.')));
    return;
  }

  const rules = v2.stable_rules;

  // Clean poster-title header only
  root.append(renderHomeHeader());

  // ---------- Module 01: Trajectory Playback ----------
  root.append(renderFlightRecorder(rules));

  // ---------- Module 02: AST Code Decomposition ----------
  const samples = v2.ast_samples || [];
  if (samples.length) {
    const defaultSample = samples.find(s => countDistinctStepActions(s.steps) >= 3) || samples[0];
    const selSample = samples.find(s => s.session_id === state.v2sample) || defaultSample;

    const astSection = E('section', { class: 'act-section', id: 'ast-alignment' },
      E('div', { class: 'act-header' },
        E('div', {},
          E('h2', {}, T('02 拆解黑盒代码：还原隐藏在 Python 里的真实动作', '02 Unpacking Black-Box Code: Recovering Hidden Actions from Python')),
          E('p', {}, T('代码型框架（smolagents_code）将工具调用封装在 Python 代码块中。下方左右对照展示了未拆解前的黑盒记录与 AST 拆解出的标准动作。', 'Code-centric harnesses (smolagents_code) embed tool calls inside Python blocks. Below compares raw opaque records against AST-recovered standard actions side by side.'))
        )
      )
    );

    const astStage = E('div', { class: 'ast-stage' });

    const topControls = E('div', { class: 'ast-top-controls' },
      E('div', { class: 'ast-sample-pills', role: 'group', 'aria-label': T('选择真实代码样本', 'Select real code sample') }, ...samples.map(s => E('button', {
        type: 'button',
        class: `soft-tab whitespace-nowrap shrink-0${s === selSample ? ' active' : ''}`,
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
        button(T('载入轨迹回放', 'Load in Playback'), () => loadInFlightRecorder(selSample.session_id), 'small whitespace-nowrap shrink-0'),
        button(T('查看原始日志 →', 'Raw Logs →'), () => navigate('evidence', { session: selSample.session_id, step: selSample.steps?.[0]?.step || 1, jump: null }), 'text-link-btn whitespace-nowrap shrink-0')
      )
    );

    const seqCompare = E('div', { class: 'v2-seq-compare' },
      E('div', { class: 'v2-seq-box v1-blind' },
        E('div', { class: 'v2-seq-title' }, E('strong', {}, T('未拆解前（全部折叠为 code_text）', 'Before Unpacking (Collapsed as code_text)')), E('span', { class: 'soft-pill coral' }, T(`恢复工具：${selSample.v1_tool_count}`, `Recovered tools: ${selSample.v1_tool_count}`))),
        E('div', { class: 'token-chain' }, ...(selSample.v1_sequence || []).slice(0, 14).map(a =>
          E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(a)}` }, a)
        ))
      ),
      E('div', { class: 'v2-seq-box v2-unpacked' },
        E('div', { class: 'v2-seq-title' }, E('strong', {}, T('AST 拆解后的标准动作序列', 'AST-Unpacked Standard Action Sequence')), E('span', { class: 'soft-pill teal' }, T(`恢复工具：${selSample.v2_tool_count}`, `Recovered tools: ${selSample.v2_tool_count}`))),
        E('div', { class: 'token-chain' }, ...(selSample.v2_sequence || []).slice(0, 16).map(a =>
          E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(a)}` }, `${actionLabel(a)} · ${a}`)
        ))
      )
    );

    const { featured, rest } = partitionAstSteps(selSample.steps || [], 3);
    const stepsList = E('div', { class: 'v2-steps-list' }, ...featured.map(st => renderAstStepCard(selSample, st)));
    if (rest.length) {
      stepsList.append(
        E('details', { class: 'ast-more-steps' },
          E('summary', {},
            E('span', {}, T(`展开其余步骤（共 ${rest.length} 步）`, `Show remaining steps (${rest.length} more)`), E('small', {}, T('查看同样本后续步骤明细', 'Inspect additional steps from this trace')))
          ),
          E('div', { class: 'ast-more-steps-body' }, ...rest.map(st => renderAstStepCard(selSample, st)))
        )
      );
    }

    astStage.append(topControls, sampleBar, seqCompare, stepsList);
    astSection.append(astStage);
    root.append(astSection);
  }

  // ---------- Module 03: 27 Cross-Model Stable Behavioral Rules ----------
  const fMode = state.v2filter || 'all';
  const q = (state.v2q || '').toLowerCase();
  const filteredRules = rules.filter(r => {
    if (fMode === '3of3' && r.n_seeds !== 3) return false;
    if (fMode === 'fail' && r.sign <= 0) return false;
    if (fMode === 'succ' && r.sign >= 0) return false;
    if (q && ![r.feature, cleanRuleGloss(r.gloss), RULE_GLOSS_EN[r.feature] || '', r.gloss, r.family, r.pattern].join(' ').toLowerCase().includes(q)) return false;
    return true;
  });

  const n3 = rules.filter(r => r.n_seeds === 3).length;

  const ruleSection = E('section', { class: 'act-section', id: 'stable-rules' },
    E('div', { class: 'act-header' },
      E('div', {},
        E('h2', {}, T('03 27 条跨模型稳定的行为规律', '03 27 Cross-Model Stable Behavioral Rules')),
        E('p', {}, T('在 3 组任务隔离实验中剔除题目难度与模型强弱干扰后，方向完全一致的 27 条规律。点击任意一条查看各组权重与真实命中轨迹。', '27 behavioral rules with zero sign conflicts across 3 task-disjoint splits after controlling for task difficulty and model strength. Click any rule to inspect per-split weights and matched traces.'))
      )
    ),
    E('div', { class: 'pill-bar', role: 'group', 'aria-label': T('筛选稳定规律', 'Filter stable rules') },
      ...[
        { id: 'all', label: T(`全部 (${rules.length})`, `All (${rules.length})`) },
        { id: '3of3', label: T(`3 组实验全一致 (${n3})`, `All 3 Splits (${n3})`) },
        { id: 'fail', label: T('容易失败 (+)', 'Failure Risk (+)') },
        { id: 'succ', label: T('有助成功 (-)', 'Aids Success (-)') },
      ].map(item => E('button', {
        type: 'button',
        class: `pill whitespace-nowrap shrink-0${fMode === item.id ? ' active' : ''}`,
        'aria-pressed': fMode === item.id,
        onclick: () => update({ v2filter: item.id === 'all' ? null : item.id, v2rule: null, jump: null }),
      }, item.label))
    )
  );

  const search = E('input', { id: 'v2-rule-search', type: 'search', placeholder: T('搜索行为规律（如 搜索、测试、diff、报错、停滞）…', 'Search rules (e.g., search, test, diff, error, stagnation)…'), value: state.v2q || '', 'aria-label': T('搜索稳定规律', 'Search stable rules') });
  search.addEventListener('input', e => {
    const pos = e.target.selectionStart;
    update({ v2q: e.target.value, jump: null }, { replace: true });
    const next = $('#v2-rule-search');
    if (next) { next.focus(); next.setSelectionRange(pos, pos); }
  });
  ruleSection.append(E('div', { class: 'toolbar' }, search, E('span', { class: 'meta' }, T(`显示 ${fmt(filteredRules.length)} / ${fmt(rules.length)} 条`, `Showing ${fmt(filteredRules.length)} / ${fmt(rules.length)}`))));

  if (!filteredRules.length) {
    ruleSection.append(empty(T('没有匹配的稳定规则', 'No matching rules'), T('请清空搜索关键词或切换筛选标签。', 'Clear your search query or switch filter pills.')));
  } else {
    const selRule = filteredRules.find(r => r.feature === state.v2rule) || filteredRules[0];
    const listEl = E('div', { class: 'pattern-list v2-rule-list', 'aria-label': T('稳定行为规律列表', 'Stable behavioral rules list') }, ...filteredRules.map(r => {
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
          E('span', { class: 'pattern-family' }, T(`#${r.rank} · ${r.n_seeds}/3 组一致`, `#${r.rank} · ${r.n_seeds}/3 splits`)),
          E('span', { class: `rule-weight-tag ${isFail ? 'risk' : 'safe'}` }, wStr)
        ),
        E('div', { class: 'pattern-title' }, ruleTitle(r)),
        E('div', { class: 'rule-tech-sub' }, techLabel),
        weightBar(r, rules)
      );
    }));

    const isFail = selRule.sign > 0;
    const wMean = `${selRule.mean_weight_selected > 0 ? '+' : ''}${Number(selRule.mean_weight_selected).toFixed(4)}`;
    const scopeIds = new Set(ts.map(x => String(x.session_id)));
    const allExamples = selRule.examples || [];
    const scopedExamples = allExamples.filter(ex => scopeIds.has(String(ex.session_id)));
    const shownExamples = scopedExamples.length ? scopedExamples : allExamples;

    const makeExampleRow = ex => {
      const firstStep = ex.hit_steps?.length ? ex.hit_steps[0] : null;
      const hitInfo = ex.prim_value !== null && ex.prim_value !== undefined
        ? T(`停滞率 = ${Number(ex.prim_value).toFixed(3)}`, `Stagnation = ${Number(ex.prim_value).toFixed(3)}`)
        : T(`命中步：${ex.hit_steps?.slice(0, 5).join(', ') || '—'}`, `Hit steps: ${ex.hit_steps?.slice(0, 5).join(', ') || '—'}`);
      return E('div', { class: 'example-row' },
        E('div', { class: 'example-info' },
          E('div', { class: 'example-id-row' },
            E('button', { class: 'table-link', type: 'button', onclick: () => navigate('evidence', { session: ex.session_id, step: firstStep, jump: null }) }, ex.session_id),
            ex.has_snapshot ? E('span', { class: 'soft-pill teal' }, T('含离线日志', 'Offline Log')) : null
          ),
          E('span', {}, `${prettyBench(ex.benchmark)} · ${prettyModel(ex.model)} · ${ex.task_group} · ${hitInfo}`)
        ),
        E('div', { class: 'example-actions' },
          E('span', { class: `outcome whitespace-nowrap shrink-0 ${ex.success ? 'success' : 'failure'}` }, ex.success ? T('成功', 'Success') : T('失败', 'Failure')),
          button(T('轨迹回放', 'Playback'), () => loadInFlightRecorder(ex.session_id), 'secondary small whitespace-nowrap shrink-0'),
          button(ex.has_snapshot ? T('原始日志', 'Raw Logs') : T('查看证据', 'Evidence'), () => navigate('evidence', { session: ex.session_id, step: firstStep, jump: null }), 'small whitespace-nowrap shrink-0')
        )
      );
    };

    const examplesContainer = E('div', {});
    if (shownExamples.length) {
      const initialExamples = shownExamples.slice(0, 3);
      const extraExamples = shownExamples.slice(3);
      examplesContainer.append(...initialExamples.map(makeExampleRow));
      if (extraExamples.length) {
        const extraBox = E('div', { hidden: true }, ...extraExamples.map(makeExampleRow));
        let expanded = false;
        const moreLabel = T(`展开其余 ${extraExamples.length} 条命中轨迹`, `Show ${extraExamples.length} more trajectories`);
        const lessLabel = T('收起其余轨迹', 'Show fewer trajectories');
        const toggleBtn = button(moreLabel, () => {
          expanded = !expanded;
          extraBox.hidden = !expanded;
          toggleBtn.textContent = expanded ? lessLabel : moreLabel;
        }, 'secondary small examples-more-toggle whitespace-nowrap shrink-0');
        examplesContainer.append(extraBox, toggleBtn);
      }
    } else {
      examplesContainer.append(E('p', { class: 'caption' }, T('暂无关联轨迹。', 'No linked trajectories found.')));
    }

    const detailEl = E('section', { class: 'panel v2-detail-panel', id: 'v2-rule-detail' },
      E('div', { class: 'detail-heading' },
        E('div', { class: 'pattern-topline' },
          E('span', { class: 'pattern-family' }, T(`规律 #${selRule.rank} · ${selRule.family.toUpperCase()} · ${selRule.n_seeds}/3 组一致`, `RULE #${selRule.rank} · ${selRule.family.toUpperCase()} · ${selRule.n_seeds}/3 SPLITS`)),
          E('span', { class: `soft-pill ${isFail ? 'coral' : 'teal'}` }, isFail ? T('容易失败 (+)', 'Failure Risk (+)') : T('有助成功 (-)', 'Aids Success (-)'))
        ),
        E('h2', {}, ruleTitle(selRule)),
        E('p', { class: 'rule-feature-code' }, selRule.feature),
        selRule.tokens?.length
          ? E('div', { class: 'token-chain' }, ...selRule.tokens.flatMap((tok, i) => [
              i ? E('span', { class: 'chain-arrow', 'aria-hidden': 'true' }, selRule.family === 'subsequence' ? '⋯→' : '→') : null,
              E('span', { class: 'token', style: `border-left: 3px solid ${colorFor(tok)}` }, `${actionLabel(tok)} · ${tok}`),
            ]))
          : E('div', { class: 'token-chain' }, E('span', { class: 'token', style: `border-left: 3px solid ${colorFor('prim')}` }, T(`推进指标 · ${selRule.pattern}`, `Progression metric · ${selRule.pattern}`)))
      ),
      E('div', { class: 'detail-section' },
        E('h3', {}, T('3 组任务隔离实验的去偏权重（Seed 4101 / 4102 / 4103）', 'Deconfounded Weights Across 3 Task-Disjoint Splits (Seeds 4101 / 4102 / 4103)')),
        E('div', { class: 'v2-seed-grid' },
          E('div', { class: `effect ${isFail ? 'failure-enriched' : 'success-enriched'}` },
            E('span', {}, T('入选均值', 'Selected Mean')),
            E('strong', {}, wMean),
            E('small', {}, T(`${selRule.n_seeds}/3 组方向一致`, `Consistent in ${selRule.n_seeds}/3 splits`))
          ),
          ...['4101', '4102', '4103'].map(s => {
            const wv = selRule.weights_by_seed?.[s];
            const active = wv !== null && wv !== undefined;
            return E('div', { class: `effect ${active ? (isFail ? 'failure-enriched' : 'success-enriched') : ''}` },
              E('span', {}, `Seed ${s}`),
              E('strong', {}, active ? `${wv > 0 ? '+' : ''}${Number(wv).toFixed(4)}` : T('未入选', 'Not selected')),
              E('small', {}, active ? T('重拟合权重', 'Refitted weight') : T('稀疏置零', 'Zeroed out'))
            );
          })
        )
      ),
      E('div', { class: 'detail-section' },
        E('h3', {}, T(`真实命中轨迹（共 ${shownExamples.length} 条）`, `Matched Real Trajectories (${shownExamples.length})`)),
        examplesContainer
      )
    );

    ruleSection.append(E('div', { class: 'library-layout' }, listEl, detailEl));
  }
  root.append(ruleSection);

  // ---------- Collapsible Research Figures ----------
  root.append(renderPosterGallery());

  // ---------- Bottom Collapsible Synthetic Stress Test Verification ----------
  root.append(renderStressTestAppendix());
}


Object.assign(titles, {
  v2: ['ORTHOTRACE', 'OrthoTrace：面向 LLM Agent 轨迹的跨框架对齐与固定效应模式挖掘', '', '轨迹诊断'],
  traces: ['全部轨迹', '浏览 10,038 条真实轨迹', '按基准、模型、框架和结果筛选全部轨迹，查看完整动作序列、载入轨迹回放或查阅离线原始日志快照。', '全部轨迹'],
  map: ['行为转移', '动作转移总览', '查看审计后轨迹的粗粒度动作转移分布，点击转移路径筛选对应真实轨迹。', '行为转移'],
  patterns: ['历史对照', '上下文行为模式参考', '按任务与模型上下文对照查看历史模式关联。', '历史对照'],
  compare: ['同题对照', '同题成败轨迹对照', '固定原始任务以及模型或框架，直接对照成功与失败轨迹的行为差异。', '同题对照'],
  evidence: ['原始日志溯源', '查阅轨迹对应的原始日志', '查看 OpenTelemetry Span、工具参数与执行反馈，以及原始 Parquet 定位信息。离线模式提供 27 份脱敏快照。', '原始日志'],
});

const titlesEn = {
  v2: ['ORTHOTRACE', 'OrthoTrace: Cross-Framework Alignment and Fixed-Effect Pattern Mining for LLM Agent Trajectories', '', 'Overview'],
  traces: ['ALL TRACES', 'Explore 10,038 Real Trajectories', 'Filter trajectories by benchmark, model, harness, and outcome. Inspect action sequences, launch playback, or open offline raw log snapshots.', 'All Traces'],
  map: ['TRANSITION MAP', 'Behavior Transition Overview', 'Inspect coarse action transitions across audited trajectories and filter supporting sessions.', 'Transitions'],
  patterns: ['CONTEXT PATTERNS', 'Context-Adjusted Pattern Reference', 'Compare pooled and context-adjusted pattern associations.', 'Patterns'],
  compare: ['MATCHED RUNS', 'Same-Task Outcome Comparison', 'Hold the task and model or harness fixed to compare successful vs. failed runs.', 'Compare'],
  evidence: ['SOURCE EVIDENCE', 'Inspect Raw OpenTelemetry Logs', 'Verify OpenTelemetry spans, tool arguments, execution outputs, and Parquet row locators. 27 redacted offline snapshots are bundled.', 'Raw Logs'],
};

function cleanScope() { return {benchmark: null, model: null, harness: null, outcome: null, jump: null}; }
function scrollToSection(id) {
  if (typeof document !== 'undefined') {
    document.getElementById?.(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function renderHomeHeader() {
  return E('header', { class: 'home-header' },
    E('h1', {}, T(
      'OrthoTrace：面向 LLM Agent 轨迹的跨框架对齐与固定效应模式挖掘',
      'OrthoTrace: Cross-Framework Alignment and Fixed-Effect Pattern Mining for LLM Agent Trajectories'
    ))
  );
}

function renderStressTestAppendix() {
  const stressBars = [
    { name: 'LogReg', sub: T('常规逻辑回归', 'Standard Logistic Regression'), score: '0.000', width: 2, cls: 'fail' },
    { name: 'XGBoost', sub: T('直接树模型', 'Direct Gradient Boosted Trees'), score: '0.000', width: 2, cls: 'fail' },
    { name: 'OrthoTrace', sub: T('去混杂 FE-Ridge / FE-XGB', 'Deconfounded FE-Ridge / FE-XGB'), score: '1.000', width: 100, cls: 'win' },
  ];
  return E('details', { class: 'appendix-collapse', id: 'stress-test' },
    E('summary', {},
      E('span', { class: 'collapse-title-wrap' },
        E('span', {}, T('合成强混杂压力测试验证', 'Synthetic Strong-Confounding Stress Test')),
        E('small', {}, T('Precision@4：1.000 vs 0.000', 'Precision@4: 1.000 vs 0.000'))
      )
    ),
    E('div', { class: 'stress-body' },
      E('p', { class: 'stress-desc' }, T(
        '在人工构造的强联合混杂合成基准中（任务难度与模型能力与伪特征高度相关），常规模型全部选出伪特征（Precision@4 = 0.000），OrthoTrace 去混杂方法准确识别全部真实信号（Precision@4 = 1.000）。',
        'Under a synthetic strong joint-confounding stress test where spurious cues correlate strongly with task difficulty and model capability, standard baselines recover zero true signals (Precision@4 = 0.000), while OrthoTrace recovers all true signals (Precision@4 = 1.000).'
      )),
      E('div', { class: 'stress-bars', 'aria-label': T('合成强混杂压力测试 Precision@4 对比', 'Synthetic confounding stress test Precision@4 comparison') }, ...stressBars.map(b =>
        E('div', { class: `stress-row ${b.cls}` },
          E('div', { class: 'stress-label' }, E('strong', {}, b.name), E('span', {}, b.sub)),
          E('div', { class: 'stress-track' }, E('div', { class: 'stress-fill', style: `width:${b.width}%` })),
          E('span', { class: 'stress-val' }, b.score)
        )
      )),
      E('div', { class: 'stress-foot' },
        E('span', {}, T('LOHO 跨框架 TH 0.594', 'LOHO Cross-Harness TH 0.594')),
        E('span', {}, T('3 组实验零符号冲突', '0 Sign Conflicts Across 3 Splits')),
        E('span', {}, T('仅用于方法学边界验证，与上方真实数据隔离', 'Methodological boundary check only; isolated from real data above'))
      )
    )
  );
}

const POSTERS = [
  ['poster_fig1_audit_alignment.png', '审计与跨框架对齐', 'SWE-bench 标签审计、AST 工具恢复与代码语义拆分', 'Audit & Cross-Harness Alignment', 'SWE-bench label audit, AST tool recovery, and code semantic splitting'],
  ['poster_fig2_deconfounding_ood.png', '去混杂与跨框架迁移', '强联合混杂压力测试与 LOHO 跨框架迁移', 'Deconfounding & OOD Transfer', 'Strong joint-confounding stress test and leave-one-harness-out transfer'],
  ['poster_fig3_ablation_baselines.png', '主实验与消融', '3 组任务隔离实验的主表与阶梯消融', 'Main Benchmark & Ablations', '3-split task-disjoint evaluation and stepwise ablations'],
  ['poster_fig4_stable_rules.png', '稳定行为规律', '失败风险与有助成功规律的权重对照', 'Stable Behavioral Rules', 'Weight comparison of failure-risk vs. success-associated rules'],
];
function renderPosterGallery() {
  const details = E('details', { class: 'poster-gallery' },
    E('summary', {},
      E('span', { class: 'collapse-title-wrap' },
        E('span', {}, T('研究图表汇总', 'Research Figures')),
        E('small', {}, T('4 张高分辨率实验图表 · 点击可放大查看', '4 high-resolution figures · click to zoom'))
      )
    ),
    E('div', { class: 'poster-grid' }, ...POSTERS.map(([file, titleZh, capZh, titleEn, capEn]) => {
      const title = isEn() ? titleEn : titleZh;
      const caption = isEn() ? capEn : capZh;
      return E('button', { type: 'button', class: 'poster-card', onclick: () => openLightbox({ path: `assets/figures/${file}`, title, caption }) },
        E('img', { src: `assets/figures/${file}`, alt: title, loading: 'lazy' }), E('strong', {}, title), E('span', {}, caption));
    }))
  );
  return details;
}
function weightBar(rule, rules) {
  const max = Math.max(...rules.map(r => Math.abs(r.mean_weight_selected)), .001);
  const width = Math.abs(rule.mean_weight_selected)/max*50;
  return E('div', {class: 'rule-weight', 'aria-label': T(`去偏权重 ${rule.mean_weight_selected}`, `Deconfounded weight ${rule.mean_weight_selected}`)},
    E('span', {class: `weight-fill ${rule.sign > 0 ? 'risk' : 'protect'}`, style: `width:${width}%;${rule.sign > 0 ? 'left:50%' : 'right:50%'}`}),
    E('i', {class: 'weight-zero', 'aria-hidden': 'true'}));
}
function highlightPython(code, calls) {
  const functions = new Set(calls.map(c => c.func));
  const pre = E('pre', {class: 'code-block python-code', tabindex: '0', 'aria-label': T('原始 Python 代码，工具函数高亮', 'Raw Python code with highlighted tool calls')});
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
  if (!t) { host.append(empty(T('未找到该轨迹', 'Trajectory not found'), T('请从全部轨迹页选择有效的 Session ID。', 'Select a valid Session ID from the All Traces view.'))); return; }
  host.append(notice(T('此轨迹可查看动作摘要与精确来源，尚未打包完整离线日志。完整 Span 需原始 Parquet 数据与本地 API（?mode=local）。', 'Action summary and exact provenance are available here. Full OpenTelemetry spans require the local Parquet archive and API (?mode=local).')), sourcePanel(t, null));
  const sample = data.v2?.ast_samples.find(s => s.session_id === id);
  if (sample) host.append(panel(T('已收录 AST 拆解样本', 'Bundled AST Sample'), T('可直接查看该轨迹的原始 Python 代码与标准动作映射。', 'Inspect the bundled raw Python code and AST-unpacked action mapping for this trace.'), E('div', {class:'panel-body'}, button(T('查看 AST 拆解', 'Open AST View'), () => navigate('v2', {v2sample:id, jump:'ast-alignment'})))));
  host.append(panel(T('轨迹动作摘要', 'Trajectory Action Summary'), T('来自 traces.json；不是完整原始日志。', 'Loaded from traces.json; not the complete raw OpenTelemetry span log.'), E('div', {class: 'panel-body token-chain'}, ...(t.actions || []).map(a => E('span', {class: 'token', style:`border-left:3px solid ${colorFor(a)}`}, a)))));
}
function renderTraces(root, ts) {
  const snapshotIds = new Set(data.manifest.snapshot_sessions || []);
  const q = (state.traceq || '').trim().toLowerCase();
  const matches = ts.filter(t => (!state.offline || snapshotIds.has(t.session_id)) && (!q || [t.session_id,t.task_group,t.benchmark,t.model,t.harness,...(t.actions||[])].join(' ').toLowerCase().includes(q)));
  const size = 25, pages = Math.max(1,Math.ceil(matches.length/size));
  const page = Math.min(pages,Math.max(1,parseInt(state.tracepage,10)||1));
  const search = E('input', {id:'trace-search',type:'search',value:state.traceq||'',placeholder:T('搜索任务、Session、模型或动作…','Search task, session, model, or action…'),'aria-label':T('搜索全部轨迹','Search all trajectories')});
  search.addEventListener('input', e => { const pos=e.target.selectionStart; update({traceq:e.target.value,tracepage:null},{replace:true}); const next=$('#trace-search'); next?.focus(); next?.setSelectionRange(pos,pos); });
  root.append(E('section', {class:'panel corpus-panel'}, E('div',{class:'panel-head'},E('div',{},E('h2',{},T('全部审计轨迹','All Audited Trajectories')),E('p',{},T(`${fmt(matches.length)} 条匹配 · 每页 ${size} 条 · 27 份离线日志快照`, `${fmt(matches.length)} matching · ${size} per page · 27 offline log snapshots`)))),
    E('div',{class:'panel-body corpus-toolbar'},search,button(state.offline ? T('显示全部轨迹','Show All Traces') : T('只看离线日志','Offline Logs Only'),()=>update({offline:state.offline?null:'1',tracepage:null}),'secondary small whitespace-nowrap shrink-0',{'aria-pressed':!!state.offline})),
    matches.length ? E('div',{class:'table-scroll'},E('table',{},E('thead',{},E('tr',{},...(isEn()?['Task / Session','Model / Harness','Outcome','Actions','Inspect']:['任务 / Session','模型 / 框架','结果','动作数','操作']).map(x=>E('th',{scope:'col'},x)))),
      E('tbody',{},...matches.slice((page-1)*size,page*size).map(t=>E('tr',{},
        E('td',{},E('button',{type:'button',class:'table-link',onclick:()=>update({trace:t.session_id})},t.task_group),E('div',{class:'small-mono'},t.session_id)),
        E('td',{},prettyModel(t.model),E('div',{class:'small-mono'},t.harness)),E('td',{},statusBadge(t)),E('td',{},fmt(t.actions?.length)),
        E('td',{},E('div',{class:'example-actions'},button(T('轨迹回放','Playback'),()=>loadInFlightRecorder(t.session_id),'secondary small whitespace-nowrap shrink-0'),button(snapshotIds.has(t.session_id)?T('原始日志','Raw Logs'):T('动作摘要','Summary'),()=>navigate('evidence',{session:t.session_id,step:null,jump:null}),'secondary small whitespace-nowrap shrink-0')))))))) : empty(T('没有匹配的轨迹','No matching trajectories'),T('清空搜索或放宽顶部筛选范围。','Clear the search query or broaden the filters above.')),
    E('div',{class:'pagination'},button(T('上一页','Prev'),()=>update({tracepage:page-1}),'secondary small',{disabled:page===1}),E('span',{'aria-live':'polite'},`${page} / ${pages}`),button(T('下一页','Next'),()=>update({tracepage:page+1}),'secondary small',{disabled:page===pages}))));
  const selected = matches.find(t=>t.session_id===state.trace);
  if (selected) root.append(panel(selected.task_group,`${selected.session_id} · ${prettyModel(selected.model)} · ${selected.harness}`,E('div',{class:'panel-body'},
    E('div',{class:'actions-row'},statusBadge(selected),button(T('载入轨迹回放','Load in Playback'),()=>loadInFlightRecorder(selected.session_id),'small whitespace-nowrap shrink-0'),button(T('查看证据','Inspect Evidence'),()=>navigate('evidence',{session:selected.session_id,step:null,jump:null}),'secondary small whitespace-nowrap shrink-0'),button(T('导出摘要 JSON','Export JSON'),()=>downloadJSON(selected,`orthotrace-${selected.session_id}.json`),'secondary small whitespace-nowrap shrink-0')),
    E('div',{class:'token-chain spaced'},...(selected.actions||[]).map((a,i)=>E('span',{class:'token',title:`${T('动作','Action')} ${i+1}`,style:`border-left:3px solid ${colorFor(a)}`},a))))));
}

async function boot() {
  readState();
  applyChromeLocale();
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
      E('h2', {}, T('研究数据加载失败', 'Research data could not be loaded')),
      E('p', {}, T('请通过 HTTP 服务访问 explorer/dist 并确认 data/traces.json 存在。', 'Serve explorer/dist over HTTP and ensure data/traces.json is present.')),
      E('p', { class: 'caption' }, data.errors.map(e => `${e.file}: ${e.error}`).join(' · ')),
      button(T('重新加载', 'Retry'), () => location.reload())
    ));
    return;
  }
  const revEl = $('#revision');
  if (revEl) revEl.textContent = data.overview.dataset_revision ? `COMMIT / ${String(data.overview.dataset_revision).slice(0, 12)}` : 'DATASET / pinned local';
  setupFilters();
  $('#load-status').hidden = true;
  $('#load-status').style.display = 'none';
  $('#app-content').hidden = false;
  render();
}
boot();
})();
