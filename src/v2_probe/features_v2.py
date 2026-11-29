"""Deterministic, zero-leakage v2 feature extraction for AgentTrace (Step 1.5 refined).

Upgrades over v1 (and Step 1.5 refinements):
1. Cross-harness Python AST unpacking of code_text (rescues smolagents_code) with regex fallback.
   Triggered purely from message content (zero harness/model/task metadata used).
2. Deterministic 3-way semantic split of SWE-bench / bash `code_other` into:
   - `code_diff` (git diff / status / show / log)
   - `code_exec_script` (python / python3 custom reproduction or verification scripts)
   - `code_inspect` (sed -n, nl, awk, head, tail, cat, grep, rg, etc.)
   - `code_other` (remainder)
3. Strict cross-harness error alignment (`fb_err_clean` vs `fb_err_raw`):
   Excludes smolagents Python sandbox/wrapper errors (`SyntaxError` / `Code parsing failed`,
   `InterpreterError` / unauthorized import / indexing error, and 30s sandbox execution timeout)
   so `error_stagnation_rate` measures true environment tool errors uniformly across harnesses.
4. Unigram deduplication: length-1 motifs emitted once as `unigram:X`, plus global exact
   support-set deduplication across unigrams, 2-3 ngrams, and 2-3 PrefixSpan subsequences.
5. Fair unordered multiset (<=3) baseline extractor (`mode="unordered_multiset_v2"`).
"""
import ast
import collections
import gzip
import itertools
import json
import math
import pathlib
import re
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from prepare import decode, parts, classify as classify_v1
from analyze import ngrams, occurs, prefixspan
from phase2_common import membership

OUT_DIR = ROOT / "results_v2_probe"

PY_BUILTINS = {
    "print", "len", "range", "str", "int", "float", "bool", "list", "dict",
    "set", "tuple", "sorted", "enumerate", "zip", "min", "max", "sum", "abs",
    "round", "any", "all", "isinstance", "issubclass", "type", "hasattr",
    "getattr", "setattr", "delattr", "open", "map", "filter", "next", "iter",
    "reversed", "repr", "format", "chr", "ord", "id", "hash", "dir", "vars",
    "super", "object", "Exception", "ValueError", "KeyError", "TypeError",
    "RuntimeError", "IndexError", "AttributeError", "StopIteration", "OSError",
    "AssertionError", "NotImplementedError", "ZeroDivisionError", "FileNotFoundError",
    "input", "eval", "exec", "compile", "globals", "locals", "callable",
    "divmod", "pow", "hex", "bin", "oct", "slice", "frozenset", "bytes",
    "bytearray", "memoryview", "complex", "staticmethod", "classmethod",
    "property", "breakpoint", "help", "exit", "quit", "ascii",
    "__import__", "import", "def", "class", "if", "for", "while", "with",
    "return", "yield", "raise", "except", "try", "elif", "else", "lambda",
    "not", "and", "or", "in", "is", "pass", "break", "continue", "assert",
    "del", "global", "nonlocal", "from", "as",
}

SENSITIVE_KEYS = {
    "access_token", "token", "password", "authorization", "api_key", "secret"
}
NON_TARGET_KEYS = {
    "page", "page_index", "page_limit", "limit", "offset", "sort_by", "order",
    "ascending", "descending", "reverse", "only_latest_per_conversation",
    "max_results", "top_k", "k", "n", "count", "timeout", "verbose",
    "access_token", "token", "password", "authorization", "api_key",
}
SHELL_STOPWORDS = {
    "cd", "testbed", "and", "the", "for", "with", "from", "import", "echo",
    "grep", "sed", "awk", "cat", "head", "tail", "find", "ls", "python",
    "python3", "pytest", "git", "diff", "status", "log", "show", "bash",
    "sh", "env", "export", "mkdir", "rm", "cp", "mv", "touch", "chmod",
    "true", "false", "null", "dev", "tmp", "usr", "bin", "local", "run",
    "exit", "sys", "print", "file", "line", "lines", "output", "error",
}

CODE_DIFF_RE = re.compile(r"\bgit\s+(?:diff|status|show|log)\b")
CODE_EXEC_SCRIPT_RE = re.compile(r"\bpython3?(?:\.\d+)?\b")
CODE_INSPECT_EXTRA_RE = re.compile(
    r"\bsed\s+-[a-z]*n\b|\bsed\s+-n\b|\bnl\b|\bawk\b|\bhead\b|\btail\b|\bcat\b|\bgrep\b|\brg\b|\bless\b|\bwc\b|\bstat\b|\btree\b"
)

# Smolagents Python sandbox / wrapper error patterns (NOT environment tool errors!)
SMOL_SANDBOX_SYNTAX_RE = re.compile(r"Code parsing failed|SyntaxError:", re.IGNORECASE)
SMOL_SANDBOX_INTERP_RE = re.compile(
    r"Code execution failed at line|InterpreterError:|Import of .+ is not allowed|"
    r"Evaluating .+ is not allowed|not defined|Could not index",
    re.IGNORECASE,
)
SMOL_SANDBOX_TIMEOUT_RE = re.compile(
    r"Code execution exceeded the maximum execution time|Action ['\"][^'\"]+['\"] failed:\s*timed out",
    re.IGNORECASE,
)


def norm_tool_name(name: str) -> str:
    n = (name or "").strip().lower()
    if "mcp__environment__" in n:
        n = n.split("mcp__environment__")[-1]
    if n.startswith("functions."):
        n = n[len("functions."):]
    return n


def split_code_other(args_str: str) -> str:
    s = (args_str or "").lower()
    if CODE_DIFF_RE.search(s):
        return "code_diff"
    if CODE_EXEC_SCRIPT_RE.search(s):
        return "code_exec_script"
    if CODE_INSPECT_EXTRA_RE.search(s):
        return "code_inspect"
    return "code_other"


def classify_v2(name: str, args) -> str:
    base = classify_v1(name or "", args)
    if base == "code_other":
        return split_code_other(str(args))
    return base


def extract_code_from_text(text: str) -> str:
    if not text or not text.strip():
        return ""
    stripped = text.strip()
    if stripped.startswith("{") and '"code"' in stripped:
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("code"), str):
                return obj["code"]
        except (ValueError, TypeError):
            pass
    if '"code"' in text:
        decoder = json.JSONDecoder()
        for m in re.finditer(r"\{", text):
            pos = m.start()
            if '"code"' not in text[pos:]:
                break
            try:
                obj, _ = decoder.raw_decode(text, pos)
                if isinstance(obj, dict) and isinstance(obj.get("code"), str):
                    return obj["code"]
            except (ValueError, TypeError):
                continue
        m = re.search(r'"code"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.DOTALL)
        if m:
            raw = m.group(1)
            try:
                return json.loads('"' + raw + '"')
            except (ValueError, TypeError):
                return raw.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n".join(blocks)
    return ""


def _ast_arg_value(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        try:
            return ast.unparse(node)
        except Exception:
            return "<expr>"


class _OrderedCallCollector(ast.NodeVisitor):
    def __init__(self, defined_funcs):
        self.defined_funcs = defined_funcs
        self.calls = []

    def visit_Call(self, node):
        fname = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            chain = []
            cur = node.func
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id in ("apis", "tools", "env"):
                chain.append(cur.id)
                fname = "__".join(reversed(chain[0:-1])) if len(chain) >= 3 else chain[0]
        if fname and fname not in PY_BUILTINS and fname not in self.defined_funcs:
            args_dict = {}
            for idx, arg in enumerate(node.args):
                args_dict[f"arg{idx}"] = _ast_arg_value(arg)
            for kw in node.keywords:
                k = kw.arg if kw.arg is not None else "**kwargs"
                args_dict[k] = _ast_arg_value(kw.value)
            self.calls.append((fname, args_dict))
        self.generic_visit(node)


_REGEX_CALL = re.compile(r"(?<![.\w])([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^()\n]{0,500})\)")


def parse_code_calls(code_str: str):
    if not code_str or not code_str.strip():
        return [], False
    cleaned = code_str.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python|py)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    try:
        tree = ast.parse(cleaned)
        defined = {
            n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        collector = _OrderedCallCollector(defined)
        collector.visit(tree)
        return collector.calls, False
    except SyntaxError:
        defined = set(re.findall(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", cleaned))
        calls = []
        for m in _REGEX_CALL.finditer(cleaned):
            fname = m.group(1)
            if fname in PY_BUILTINS or fname in defined:
                continue
            raw_args = m.group(2).strip()
            calls.append((fname, {"raw": raw_args} if raw_args else {}))
        return calls, True


def canonicalize_args(args) -> str:
    if args is None:
        return ""
    if isinstance(args, dict):
        clean = {}
        for k, v in sorted(args.items()):
            kl = str(k).lower()
            if kl in SENSITIVE_KEYS:
                continue
            if isinstance(v, str):
                clean[kl] = re.sub(r"\s+", " ", v).strip()
            else:
                clean[kl] = v
        return json.dumps(clean, sort_keys=True, default=str)
    if isinstance(args, str):
        return re.sub(r"\s+", " ", args).strip()
    return json.dumps(args, sort_keys=True, default=str)


_PATH_RE = re.compile(r"(?:/testbed/)?[\w./-]+\.(?:py|js|ts|tsx|jsx|json|ya?ml|md|txt|cfg|ini|toml|sh|rst|html|csv|sql|c|h|cpp|java|go|rs)\b")
_ID_RE = re.compile(r"\b(?:[a-zA-Z]+_[a-zA-Z0-9_-]{3,}|[A-Z0-9]{5,}|#?\d{4,})\b")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]{2,}")


def extract_targets(tool_name: str, args) -> set:
    targets = set()
    tname = norm_tool_name(tool_name)

    def _from_text(s: str, is_shell: bool = False):
        if not s:
            return
        for p in _PATH_RE.findall(s):
            targets.add("path:" + p.lstrip("./").lower())
        if is_shell:
            for q in re.findall(r"['\"]([^'\"]{3,60})['\"]", s):
                ql = q.strip().lower()
                if re.fullmatch(r"[\d,p;$!/\s+-]+", ql):
                    continue
                for w in _WORD_RE.findall(ql):
                    if w not in SHELL_STOPWORDS and len(w) >= 3:
                        targets.add("tok:" + w)
            if not targets:
                for w in _WORD_RE.findall(s.lower()):
                    if w not in SHELL_STOPWORDS and not w.startswith("-") and len(w) >= 4:
                        targets.add("tok:" + w)
                        if len(targets) >= 4:
                            break
        else:
            sl = re.sub(r"\s+", " ", s).strip().lower()
            if len(sl) <= 64 and " " not in sl and len(sl) >= 2:
                targets.add("val:" + sl)
            else:
                for m in _ID_RE.findall(s):
                    targets.add("id:" + m.lower())
                words = [w for w in _WORD_RE.findall(sl) if w not in SHELL_STOPWORDS and len(w) >= 4]
                for w in words[:5]:
                    targets.add("kw:" + w)

    is_shell = bool(re.search(r"bash|shell|terminal|execute|python|code|run", tname))
    if isinstance(args, dict):
        for k, v in args.items():
            kl = str(k).lower()
            if kl in NON_TARGET_KEYS or kl in SENSITIVE_KEYS:
                continue
            if v is None or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                if any(tok in kl for tok in ("id", "num", "code", "phone", "zip")):
                    targets.add(f"{kl}:{v}")
            elif isinstance(v, str):
                _from_text(v, is_shell=(is_shell or kl in ("command", "cmd", "script")))
            elif isinstance(v, list):
                for item in v[:5]:
                    if isinstance(item, (str, int, float)):
                        _from_text(str(item), is_shell=False)
    elif isinstance(args, str):
        _from_text(args, is_shell=is_shell)
    return targets


_ERR_PREFIX_RE = re.compile(
    r"^\s*(?:error\s*:|validation error|traceback \(most recent call last\)|"
    r"command exited with|exit code\s*[:=]\s*[1-9]|"
    r"invalid\s+(?:credentials|argument|input|parameter|request|token|id))",
    re.IGNORECASE,
)


def _detect_env_tool_error_in_obj(obj_val, depth: int = 0) -> bool:
    """Detect strictly environment tool errors (structured flags, returncode!=0, tool Error: prefix)."""
    if obj_val is None or depth > 6:
        return False
    if isinstance(obj_val, str):
        s = obj_val.strip()
        if not s:
            return False
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")) or (s.startswith('"') and s.endswith('"') and len(s) >= 2):
            try:
                parsed = json.loads(s)
                if parsed != obj_val:
                    return _detect_env_tool_error_in_obj(parsed, depth + 1)
            except (ValueError, TypeError):
                pass
        head = s[:400]
        if _ERR_PREFIX_RE.search(head):
            return True
        m = re.search(r"['\"]?(?:returncode|exit_code)['\"]?\s*[:=]\s*(-?\d+)", s)
        if m and int(m.group(1)) != 0:
            return True
        if re.search(r"(?:^|\n)Exit code[:\s]+([1-9]\d*)", head, re.IGNORECASE):
            return True
        return False
    if isinstance(obj_val, list):
        return any(_detect_env_tool_error_in_obj(x, depth + 1) for x in obj_val)
    if isinstance(obj_val, dict):
        if obj_val.get("type") == "text" and "text" in obj_val:
            return _detect_env_tool_error_in_obj(obj_val["text"], depth + 1)
        if obj_val.get("isError") is True or obj_val.get("is_error") is True:
            return True
        for rk in ("returncode", "exit_code"):
            rv = obj_val.get(rk)
            if isinstance(rv, (int, float)) and rv != 0:
                return True
        val = obj_val.get("validation")
        if isinstance(val, dict) and val.get("valid") is False:
            return True
        err = obj_val.get("error")
        if err not in (None, False, "", 0, [], {}) and isinstance(err, (str, dict)):
            return True
        if "result" in obj_val:
            res = obj_val["result"]
            if isinstance(res, dict) and res.get("sender") == "user":
                return False
            if _detect_env_tool_error_in_obj(res, depth + 1):
                return True
        if "invoking_actions" in obj_val:
            if _detect_env_tool_error_in_obj(obj_val["invoking_actions"], depth + 1):
                return True
        if "output" in obj_val and isinstance(obj_val["output"], str):
            if _ERR_PREFIX_RE.search(obj_val["output"][:400]):
                return True
    return False


_APP_LOG_ERR_RE = re.compile(
    r"(?:^|:\s+)Error:\s*(?:Validation error|\[['\"]|Invalid\s|User not found|Not found|Unauthorized|Missing\s|Access\s|Cannot\s|Failed\s)",
    re.IGNORECASE,
)


def detect_step_feedback_error_v15(next_span_attrs: dict, prev_tool_names: list) -> tuple:
    """Inspect subsequent span's input messages for tool feedback.

    Returns (observed: bool, err_clean: bool, err_raw: bool, err_cause: str).
    `err_clean` strictly isolates environment tool errors and excludes smolagents Python
    sandbox wrapper errors (SyntaxError, InterpreterError, 30s sandbox timeout) so all
    5 harnesses share an aligned error definition.
    """
    inp = decode(next_span_attrs.get("gen_ai.input.messages"))
    if not inp:
        return False, False, False, "none"

    tail = []
    for m in reversed(inp):
        if m.get("role") == "assistant":
            break
        tail.append(m)
    if not tail:
        return False, False, False, "none"

    non_msg_tools = [n for n in prev_tool_names if norm_tool_name(n) not in ("message", "communicate", "ask_user")]
    if prev_tool_names and not non_msg_tools:
        observed = False
        err_clean = False
        err_raw = False
        cause = "none"
        for m in tail:
            for p in (m.get("parts") or []):
                if p.get("type") == "tool_call_response":
                    observed = True
                    resp = p.get("result") if "result" in p else (p.get("response") if "response" in p else p.get("content"))
                    if isinstance(resp, dict) and (resp.get("isError") or (resp.get("validation") or {}).get("valid") is False):
                        err_clean = True
                        err_raw = True
                        cause = "env_tool_validation"
                elif p.get("type") == "text":
                    txt = str(p.get("content", ""))
                    if txt.startswith("Observation:") or txt.startswith("Call id:"):
                        observed = True
                        if "\nError:\n" in txt[:220] or txt.startswith("Error:\n"):
                            err_raw = True
                            cause = "smol_sandbox_syntax" if SMOL_SANDBOX_SYNTAX_RE.search(txt[:400]) else "smol_sandbox_interp"
        return observed, err_clean, err_raw, cause

    observed = False
    err_clean = False
    err_raw = False
    cause = "none"
    for m in tail:
        for p in (m.get("parts") or []):
            ptype = p.get("type")
            if ptype == "tool_call_response":
                observed = True
                resp = p.get("result") if "result" in p else (p.get("response") if "response" in p else p.get("content"))
                if _detect_env_tool_error_in_obj(resp):
                    err_clean = True
                    err_raw = True
                    cause = "env_tool_error"
            elif ptype == "text":
                txt = str(p.get("content", ""))
                if txt.startswith("Observation:") or txt.startswith("Call id:") or "Execution logs:" in txt[:120] or "\nError:\n" in txt[:120]:
                    observed = True
                    head = txt[:500]
                    # 1. Check for smolagents Python sandbox wrapper errors first
                    is_sandbox_err = False
                    if "\nError:\n" in head or head.startswith("Error:\n"):
                        err_raw = True
                        if SMOL_SANDBOX_TIMEOUT_RE.search(head):
                            is_sandbox_err = True
                            cause = "smol_sandbox_timeout"
                        elif SMOL_SANDBOX_SYNTAX_RE.search(head):
                            is_sandbox_err = True
                            cause = "smol_sandbox_syntax"
                        elif SMOL_SANDBOX_INTERP_RE.search(head):
                            is_sandbox_err = True
                            cause = "smol_sandbox_interp"
                        else:
                            # Genuine tool exception surfaced through smolagents Error block
                            err_clean = True
                            cause = "env_tool_error"
                    # 2. Check environment tool outputs inside Execution logs / Last output
                    if not is_sandbox_err:
                        m_out = re.search(r"Last output from code snippet:\s*\n(.{0,500})", txt, flags=re.DOTALL)
                        if m_out and _detect_env_tool_error_in_obj(m_out.group(1)):
                            err_clean = True
                            err_raw = True
                            cause = "env_tool_error"
                        else:
                            m_rc = re.search(r"['\"]returncode['\"]\s*:\s*(-?\d+)", txt)
                            if m_rc and int(m_rc.group(1)) != 0:
                                err_clean = True
                                err_raw = True
                                cause = "env_tool_returncode"
                            else:
                                m_log = re.search(r"Execution logs:\s*\n(.{0,800})", txt, flags=re.DOTALL)
                                if m_log:
                                    log_seg = m_log.group(1)
                                    if SMOL_SANDBOX_TIMEOUT_RE.search(log_seg):
                                        err_raw = True
                                        cause = "smol_sandbox_timeout"
                                    elif _ERR_PREFIX_RE.search(log_seg) or _APP_LOG_ERR_RE.search(log_seg):
                                        err_clean = True
                                        err_raw = True
                                        cause = "env_tool_error"
    return observed, err_clean, err_raw, cause


def build_unified_event_cache_v15(cache_path: pathlib.Path = None, force: bool = False):
    """Build Step 1.5 event cache with both clean cross-harness errors and raw error breakdown."""
    if cache_path is None:
        cache_path = OUT_DIR / "events_v2_cache_v15.jsonl.gz"
    stats_path = OUT_DIR / "features_v15_audit.json"

    if cache_path.exists() and stats_path.exists() and not force:
        records = {}
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                records[rec["session_id"]] = rec
        audit = json.loads(stats_path.read_text())
        return records, audit

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(map(json.loads, (ROOT / "data/final/traces.jsonl").open()))
    sid_info = df.set_index("session_id")[["benchmark", "harness", "model", "n_spans"]].to_dict("index")

    smol_err_causes = collections.defaultdict(collections.Counter)
    by_file = collections.defaultdict(set)
    for _, r in df.iterrows():
        by_file[r.source_file].add(r.session_id)

    records = {}
    for fname, wanted_sids in sorted(by_file.items()):
        pf = pq.ParquetFile(ROOT / "data/raw" / fname)
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg, columns=["session_id", "spans"]).to_pylist():
                sid = row["session_id"]
                if sid not in wanted_sids:
                    continue
                info = sid_info[sid]
                is_smol = (info["harness"] == "smolagents_code")
                spans = row.get("spans") or []

                span_parsed = []
                for si, s in enumerate(spans):
                    a = s.get("attributes") or {}
                    op = decode(a.get("gen_ai.output.messages"))
                    is_api_err = ((s.get("status") or {}).get("code") == 2) or bool(a.get("error.type"))
                    calls = [(mi, pi, p) for mi, pi, p in parts(op) if p.get("type") == "tool_call"]
                    step_num = si + 1
                    ev_list = []

                    if is_api_err:
                        ev_list.append(dict(step=step_num, act="api_error", is_tool=False, tool="", sig="", targets=[]))
                    elif calls:
                        for _, _, p in calls:
                            raw_name = p.get("name") or "unknown"
                            raw_args = p.get("arguments")
                            if isinstance(raw_args, str):
                                try:
                                    parsed_a = json.loads(raw_args)
                                except (ValueError, TypeError):
                                    parsed_a = raw_args
                            else:
                                parsed_a = raw_args
                            act = classify_v2(raw_name, parsed_a)
                            nt = norm_tool_name(raw_name)
                            csig = nt + "|" + canonicalize_args(parsed_a)
                            targs = sorted(extract_targets(nt, parsed_a))
                            ev_list.append(dict(step=step_num, act=act, is_tool=True, tool=nt, sig=csig, targets=targs))
                    else:
                        text = "\n".join(str(p.get("content", "")) for _, _, p in parts(op) if p.get("type") == "text")
                        if not op:
                            ev_list.append(dict(step=step_num, act="missing_output", is_tool=False, tool="", sig="", targets=[]))
                        else:
                            code_str = extract_code_from_text(text)
                            if code_str:
                                unpacked, _ = parse_code_calls(code_str)
                                if unpacked:
                                    for fname_c, fargs in unpacked:
                                        act = classify_v2(fname_c, fargs)
                                        nt = norm_tool_name(fname_c)
                                        csig = nt + "|" + canonicalize_args(fargs)
                                        targs = sorted(extract_targets(nt, fargs))
                                        ev_list.append(dict(step=step_num, act=act, is_tool=True, tool=nt, sig=csig, targets=targs))
                                else:
                                    ev_list.append(dict(step=step_num, act="code_text", is_tool=False, tool="", sig="", targets=[]))
                            else:
                                act_t = "code_text" if re.search(r'"code"\s*:|```python|Calling tools:', text) else "text"
                                ev_list.append(dict(step=step_num, act=act_t, is_tool=False, tool="", sig="", targets=[]))

                    span_parsed.append((a, ev_list))

                step_events = []
                for si, (a, ev_list) in enumerate(span_parsed):
                    tool_evs = [e for e in ev_list if e["is_tool"] and e["act"] != "finish"]
                    obs = False
                    ec = False
                    er = False
                    cause = "none"
                    obs_step = None
                    if tool_evs:
                        tnames = [e["tool"] for e in tool_evs]
                        for offset in (1, 2):
                            if si + offset < len(span_parsed):
                                o, c_flag, r_flag, c_tag = detect_step_feedback_error_v15(span_parsed[si + offset][0], tnames)
                                if o:
                                    obs, ec, er, cause = o, c_flag, r_flag, c_tag
                                    obs_step = si + offset + 1
                                    break
                        if is_smol and er:
                            smol_err_causes[info["benchmark"]][cause] += 1
                    for e in ev_list:
                        is_nf_tool = e["is_tool"] and e["act"] != "finish"
                        e["fb_obs"] = bool(obs) if is_nf_tool else False
                        e["fb_err"] = bool(ec) if is_nf_tool else False
                        e["fb_err_raw"] = bool(er) if is_nf_tool else False
                        e["fb_step"] = obs_step if is_nf_tool else None
                        step_events.append(e)

                records[sid] = dict(session_id=sid, n_spans=len(spans), events=step_events)

    # Observability summary: compare err_rate_raw vs err_rate_clean across 6x5 cells
    obs_rows = []
    for _, r in df.iterrows():
        rec = records[r.session_id]
        tevs = [e for e in rec["events"] if e["is_tool"] and e["act"] != "finish"]
        n_t = len(tevs)
        obs_rows.append(dict(
            benchmark=r.benchmark,
            harness=r.harness,
            err_rate_raw=sum(1 for e in tevs if e["fb_err_raw"]) / max(1, n_t) if n_t > 0 else np.nan,
            err_rate_clean=sum(1 for e in tevs if e["fb_err"]) / max(1, n_t) if n_t > 0 else np.nan,
            has_err_clean=int(any(e["fb_err"] for e in tevs)),
        ))
    obs_df = pd.DataFrame(obs_rows)

    audit = dict(
        n_traces=len(records),
        elapsed_sec=round(time.time() - t0, 2),
        smolagents_error_causes_by_benchmark={b: dict(cnt) for b, cnt in sorted(smol_err_causes.items())},
        err_rate_raw_table=obs_df.pivot_table(index="benchmark", columns="harness", values="err_rate_raw", aggfunc="mean").round(3).to_dict(),
        err_rate_clean_table=obs_df.pivot_table(index="benchmark", columns="harness", values="err_rate_clean", aggfunc="mean").round(3).to_dict(),
        has_err_clean_table=obs_df.pivot_table(index="benchmark", columns="harness", values="has_err_clean", aggfunc="mean").round(3).to_dict(),
    )

    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        for sid in df.session_id:
            f.write(json.dumps(records[sid]) + "\n")
    stats_path.write_text(json.dumps(audit, indent=2))
    return records, audit


def get_action_sequence(rec: dict, max_step: int = None, exclude_finish: bool = True) -> list:
    evs = rec["events"]
    if max_step is not None:
        evs = [e for e in evs if e["step"] <= max_step]
    if exclude_finish:
        return [e["act"] for e in evs if e["act"] != "finish"]
    return [e["act"] for e in evs]


def compute_progression_primitives(rec: dict, max_step: int = None, use_raw_error: bool = False) -> dict:
    evs = rec["events"]
    if max_step is not None:
        evs = [e for e in evs if e["step"] <= max_step]
    tool_evs = [e for e in evs if e["is_tool"] and e["act"] != "finish"]
    M = len(tool_evs)
    if M == 0:
        return dict(
            repeat_stagnation_rate=0.0,
            novel_target_ratio=0.0,
            error_stagnation_rate=0.0,
            error_pivot_rate_raw=np.nan,
        )

    seen_sigs = set()
    seen_targets = set()
    n_repeat = 0
    n_novel = 0
    for e in tool_evs:
        sig = e["sig"]
        if sig in seen_sigs:
            n_repeat += 1
        else:
            seen_sigs.add(sig)
        tset = set(e["targets"])
        if tset and (tset - seen_targets):
            n_novel += 1
        seen_targets.update(tset)

    err_key = "fb_err_raw" if use_raw_error else "fb_err"
    n_err_trans = 0
    n_err_pivots = 0
    n_err_stagnant = 0
    for idx, e in enumerate(tool_evs):
        fb_step = e.get("fb_step") or (e["step"] + 1)
        if max_step is not None and fb_step > max_step:
            continue
        if not e.get(err_key, False):
            continue
        nxt = None
        for j in range(idx + 1, M):
            if tool_evs[j]["step"] > e["step"]:
                nxt = tool_evs[j]
                break
        if nxt is None:
            n_err_stagnant += 1
            continue
        n_err_trans += 1
        if nxt["sig"] != e["sig"]:
            n_err_pivots += 1
        else:
            n_err_stagnant += 1

    return dict(
        repeat_stagnation_rate=float(n_repeat / M),
        novel_target_ratio=float(n_novel / M),
        error_stagnation_rate=float(n_err_stagnant / M),
        error_pivot_rate_raw=float(n_err_pivots / n_err_trans) if n_err_trans > 0 else np.nan,
    )


def _unordered_multiset_mine(seqs: list, min_support: float = 0.05, max_len: int = 3):
    """Exact counterpart to final_mining.unordered_candidates on v2 vocabulary (length 1..3)."""
    alphabet = sorted({a for s in seqs for a in s if a != "finish"})
    if not alphabet:
        return [], np.zeros((len(seqs), 0), dtype=np.float64)
    counts = np.array([[s.count(a) for a in alphabet] for s in seqs], dtype=np.int32)
    threshold = max(10, math.ceil(min_support * len(seqs)))
    pats = []
    cols = []
    seen = set()
    # Emit length 1, 2, 3 (keep longest or shortest? Match final_mining.py: n in [3, 2, 1] with exact support dedup)
    for n in [1, 2, 3]:
        for p in itertools.combinations_with_replacement(range(len(alphabet)), n):
            req = collections.Counter(p)
            x = np.all(np.array([counts[:, j] >= num for j, num in req.items()]), axis=0)
            if int(x.sum()) < threshold:
                continue
            key = np.packbits(x).tobytes()
            if key in seen:
                continue
            seen.add(key)
            pats.append(("multiset", tuple(alphabet[j] for j in p)))
            cols.append(x.astype(np.float64))
    X = np.column_stack(cols) if cols else np.zeros((len(seqs), 0), dtype=np.float64)
    return pats, X


def _unordered_multiset_apply(seqs: list, pats: list):
    if not pats:
        return np.zeros((len(seqs), 0), dtype=np.float64)
    cs = [collections.Counter(s) for s in seqs]
    reqs = [collections.Counter(p) for _, p in pats]
    return np.array([[float(not (req - c)) for req in reqs] for c in cs], dtype=np.float64)


class V2FeatureExtractor:
    """Zero-leakage v1.5 feature extractor fitted strictly on training tasks.

    Modes:
      - `motifs_v1`: original flat fine actions (A0 exact baseline)
      - `motifs_v2`: AST-unpacked + code_other 3-way split + deduplicated unigrams/2-3 motifs (A1)
      - `full_v2_2prim`: motifs_v2 + 2 pure param primitives (repeat_stagnation_rate, novel_target_ratio) (A2-2p)
      - `full_v2_clean`: motifs_v2 + 3 primitives with clean cross-harness error_stagnation_rate (A2-3p clean)
      - `full_v2_raw`: motifs_v2 + 3 primitives with raw error_stagnation_rate (A2-3p raw comparison)
      - `unordered_multiset_v2`: fair length 1-3 unordered action multisets on v2 vocab (no order, no prims)
    """

    def __init__(self, mode: str = "full_v2_clean", min_support: float = 0.05, max_len: int = 3, max_step: int = None):
        self.mode = mode
        self.min_support = min_support
        self.max_len = max_len
        self.max_step = max_step
        self.patterns_ = []
        self.feature_names_ = []
        self.mean_ = None
        self.std_ = None

    def _get_seqs(self, df: pd.DataFrame, records: dict):
        if self.mode == "motifs_v1":
            seqs = []
            for _, r in df.iterrows():
                if self.max_step is not None:
                    s = [a for a, st in zip(r.fine, r.event_steps) if st <= self.max_step and a != "finish"]
                else:
                    s = [a for a in r.fine if a != "finish"]
                seqs.append(s)
            return seqs
        return [get_action_sequence(records[sid], max_step=self.max_step, exclude_finish=True) for sid in df.session_id]

    def _mine_ordered_motifs_dedup(self, seqs: list):
        """Deduplicated mining: single `unigram:X` for len=1 + globally support-deduped 2-3 ngrams & subseqs."""
        threshold = max(10, math.ceil(self.min_support * len(seqs)))
        out = []
        global_seen_support = set()

        # 1. Unigrams (length 1) emitted ONCE as ("unigram", (a,))
        uni_map = collections.defaultdict(set)
        ng_map = collections.defaultdict(set)
        for i, s in enumerate(seqs):
            for p in ngrams(s):
                if "finish" in p or len(p) > self.max_len:
                    continue
                if len(p) == 1:
                    uni_map[p].add(i)
                else:
                    ng_map[p].add(i)

        for p, ids in sorted(uni_map.items()):
            if len(ids) < threshold:
                continue
            k = tuple(sorted(ids))
            if k not in global_seen_support:
                global_seen_support.add(k)
                out.append(("unigram", p))

        # 2. Length 2-3 contiguous n-grams
        for p, ids in sorted(ng_map.items(), key=lambda z: (-len(z[0]), z[0])):
            if len(ids) < threshold:
                continue
            k = tuple(sorted(ids))
            if k not in global_seen_support:
                global_seen_support.add(k)
                out.append(("ngram", p))

        # 3. Length 2-3 PrefixSpan subsequences (skip len=1, skip any exact support-set duplicate)
        sub_map = prefixspan(seqs, self.min_support, self.max_len)
        for p, ids in sorted(sub_map.items(), key=lambda z: (-len(z[0]), z[0])):
            if len(p) == 1 or "finish" in p:
                continue
            k = tuple(sorted(ids))
            if k not in global_seen_support:
                global_seen_support.add(k)
                out.append(("subsequence", p))
        return out

    def _mine_ordered_motifs_v1_exact(self, seqs: list):
        """Exact legacy v1 mining (for A0 exact comparability)."""
        threshold = max(10, math.ceil(self.min_support * len(seqs)))
        out = []
        ng_map = collections.defaultdict(set)
        for i, s in enumerate(seqs):
            for p in ngrams(s):
                if "finish" not in p and len(p) <= self.max_len:
                    ng_map[p].add(i)
        seen = set()
        for p, ids in sorted(ng_map.items(), key=lambda z: (-len(z[0]), z[0])):
            if len(ids) < threshold:
                continue
            k = tuple(sorted(ids))
            if k not in seen:
                seen.add(k)
                out.append(("ngram", p))
        sub_map = prefixspan(seqs, self.min_support, self.max_len)
        seen_sub = set()
        for p, ids in sorted(sub_map.items(), key=lambda z: (-len(z[0]), z[0])):
            if "finish" in p:
                continue
            k = tuple(sorted(ids))
            if k not in seen_sub:
                seen_sub.add(k)
                out.append(("subsequence", p))
        return out

    def _apply_ordered_motifs(self, seqs: list, pats: list):
        if not pats:
            return np.zeros((len(seqs), 0), dtype=np.float64)
        # Treat "unigram" identically to "ngram" (len 1)
        mapped = [("ngram" if f == "unigram" else f, p) for f, p in pats]
        return membership(seqs, mapped).astype(np.float64)

    def _build_raw_matrix(self, df: pd.DataFrame, records: dict, fit: bool = False):
        seqs = self._get_seqs(df, records)
        cols = []
        names = []

        if self.mode == "unordered_multiset_v2":
            if fit:
                self.patterns_, X_ms = _unordered_multiset_mine(seqs, self.min_support, self.max_len)
            else:
                X_ms = _unordered_multiset_apply(seqs, self.patterns_)
            cols.append(X_ms)
            names.extend([f"multiset:{' + '.join(p)}" for _, p in self.patterns_])
        else:
            if fit:
                if self.mode == "motifs_v1":
                    self.patterns_ = self._mine_ordered_motifs_v1_exact(seqs)
                else:
                    self.patterns_ = self._mine_ordered_motifs_dedup(seqs)
            X_pat = self._apply_ordered_motifs(seqs, self.patterns_)
            cols.append(X_pat)
            names.extend([f"{fam}:{' > '.join(p)}" for fam, p in self.patterns_])

        if self.mode in ("full_v2_2prim", "full_v2_clean", "full_v2_raw"):
            use_raw = (self.mode == "full_v2_raw")
            prims = [compute_progression_primitives(records[sid], max_step=self.max_step, use_raw_error=use_raw) for sid in df.session_id]
            rep_rate = np.array([p["repeat_stagnation_rate"] for p in prims], dtype=np.float64)
            nov_rate = np.array([p["novel_target_ratio"] for p in prims], dtype=np.float64)
            if self.mode == "full_v2_2prim":
                cols.append(np.column_stack([rep_rate, nov_rate]))
                names.extend(["prim:repeat_stagnation_rate", "prim:novel_target_ratio"])
            else:
                err_stag = np.array([p["error_stagnation_rate"] for p in prims], dtype=np.float64)
                cols.append(np.column_stack([rep_rate, nov_rate, err_stag]))
                names.extend(["prim:repeat_stagnation_rate", "prim:novel_target_ratio", "prim:error_stagnation_rate"])

        X = np.hstack(cols) if cols else np.zeros((len(df), 0), dtype=np.float64)
        if fit:
            self.feature_names_ = names
        return X

    def fit_transform(self, df_train: pd.DataFrame, records: dict, standardize: bool = True):
        X = self._build_raw_matrix(df_train, records, fit=True)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        if standardize:
            return (X - self.mean_) / self.std_
        return X

    def transform(self, df: pd.DataFrame, records: dict, standardize: bool = True):
        X = self._build_raw_matrix(df, records, fit=False)
        if standardize:
            return (X - self.mean_) / self.std_
        return X


if __name__ == "__main__":
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    recs, aud = build_unified_event_cache_v15(force=True)
    print(f"=== V1.5 EVENT CACHE BUILT ({aud['n_traces']} traces in {aud['elapsed_sec']}s) ===")
    print("\n1. smolagents_code error cause breakdown by benchmark:")
    for b, cnts in aud["smolagents_error_causes_by_benchmark"].items():
        print(f"  {b:15s}: {cnts}")
    print("\n2. Error rate BEFORE (raw, incl. Python sandbox errors):")
    print(pd.DataFrame(aud["err_rate_raw_table"]).round(3))
    print("\n3. Error rate AFTER (clean, strict env tool errors only):")
    print(pd.DataFrame(aud["err_rate_clean_table"]).round(3))
