"""Build lightweight `explorer/dist/data/v2_demo.json` for the AgentTrace Explorer v2 tab.

Packages:
  1. All 27 `Relaxed FE-Sparse (|S|=30)` stable rules (>=2/3 seeds, 0 sign conflicts) from
     `results_v2_final/summary.json`, linked to real matching trajectories & hit steps
     (prioritizing existing offline snapshot sessions so Source Evidence jumps work anywhere).
  2. 5 curated `smolagents_code` AST before/after samples across 5 distinct benchmarks,
     pairing exact raw Python code blocks from `data/raw/*.parquet` with AST-unpacked
     standard v2 action sequences.

Zero modification to `results_final/`, `figures_paper/`, or existing Explorer data files.
"""
import collections
import json
import pathlib
import sys
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/v2_probe"))

from prepare import decode, parts
from features_v2 import (
    build_unified_event_cache_v15,
    classify_v2,
    compute_progression_primitives,
    extract_code_from_text,
    norm_tool_name,
    parse_code_calls,
)

RULE_GLOSS = {
    "ngram:search > search > read": "连续检索后及时阅读查证（避免停留在摘要层）",
    "subsequence:code_test > code_test > code_diff": "多轮测试后执行 git diff/status 变更审计（v2 语义拆分新发现）",
    "subsequence:read > other_tool > other_tool": "先读上下文再连续执行业务工具",
    "subsequence:read > search > read": "阅读→补充检索→再次读取核验",
    "unigram:read": "主动读取文档/详情而非凭猜测作答",
    "ngram:communicate > other_tool": "先与用户沟通澄清，再调用业务工具",
    "subsequence:search > read > read": "检索后深度连续阅读多个目标",
    "subsequence:search > communicate > modify": "检索→沟通确认→精准修改状态",
    "ngram:search > read > read": "相邻检索后连续读取落地",
    "ngram:search > read": "检索后紧跟读取文档/详情",
    "subsequence:search > search > search": "反复搜索却未读取/推进（典型搜索停滞）",
    "subsequence:search > modify": "检索定位后进入修改动作",
    "subsequence:search > search": "重复搜索循环信号",
    "prim:repeat_stagnation_rate": "重复调用同一 (工具, 规范化参数) 的步数占比（v2 推进原语）",
    "ngram:api_error > api_error > api_error": "连续 3 步 API 调用报错（基础设施/限流失败）",
    "ngram:communicate > text": "与用户沟通后清晰总结回应",
    "subsequence:other_tool > modify": "杂项工具调用后直接修改（缺乏阅读核验）",
    "ngram:text > modify": "纯文本推理后未经查证直接修改",
    "subsequence:text > other_tool > text": "规划→工具执行→总结的有序节奏",
    "subsequence:code_edit > code_diff > code_diff": "代码编辑后反复 git diff 审阅改动（v2 新发现）",
    "ngram:code_test > code_test > code_test": "持续运行测试验证补丁效果",
    "ngram:other_tool > communicate > communicate": "工具操作后多轮向用户确认状态",
    "subsequence:read > read": "多次读取交叉验证信息",
    "ngram:code_exec_script > code_test": "先跑定制复现脚本再跑测试套件（v2 语义拆分新发现）",
    "subsequence:search > read > modify": "检索→阅读核验→执行修改完整闭环",
    "subsequence:code_test > code_diff": "测试后紧跟变更审计（v2 语义拆分新发现）",
    "subsequence:communicate > communicate > other_tool": "充分多轮沟通后再调用工具",
}


def find_motif_hit_steps(events: list, family: str, tokens: list):
    """Return list of LLM step numbers where the ordered motif hits inside v2 events."""
    seq = [(e["act"], e["step"]) for e in events if e["act"] != "finish"]
    acts = [a for a, _ in seq]
    m = len(tokens)
    if not m or len(acts) < m:
        return []
    hits = []
    if family in ("unigram", "ngram"):
        for i in range(len(acts) - m + 1):
            if acts[i : i + m] == tokens:
                hits.extend(seq[j][1] for j in range(i, i + m))
                if len(hits) >= 12:
                    break
    elif family == "subsequence":
        j = 0
        for a, st in seq:
            if a == tokens[j]:
                hits.append(st)
                j += 1
                if j == m:
                    break
        if j < m:
            return []
    return sorted(set(hits))


def pick_rule_examples(rules, traces, records, snapshot_set, max_examples=6):
    """For each stable rule, find up to 6 real matching trajectories (prioritizing snapshots & diverse benchmarks)."""
    # Precompute repeat_stagnation_rate for prim rule & quick index of opposite-outcome tasks
    by_task_h = collections.defaultdict(lambda: {0: [], 1: []})
    for t in traces:
        by_task_h[(t["task_group"], t["harness"])][int(bool(t["success"]))].append(t["session_id"])

    # Order candidate traces: snapshot sessions first, then medium-length rich traces
    ordered_traces = sorted(
        traces,
        key=lambda t: (
            0 if t["session_id"] in snapshot_set else 1,
            abs(t["n_spans"] - 14),
            t["session_id"],
        ),
    )

    prim_vals = {}
    for t in ordered_traces:
        sid = t["session_id"]
        rec = records[sid]
        prim_vals[sid] = compute_progression_primitives(rec)["repeat_stagnation_rate"]

    enriched = []
    for rule in rules:
        feat = rule["feature"]
        fam = rule["family"]
        pat = rule["pattern"]
        tokens = [x.strip() for x in pat.split(" > ")] if fam != "prim" else []

        chosen = []
        seen_bench = collections.Counter()
        want_succ = (rule["sign"] < 0)

        if fam == "prim":
            # Pick high-stagnation failed runs + low-stagnation contrast or snapshot runs
            cands = sorted(
                ordered_traces,
                key=lambda t: (
                    0 if (t["session_id"] in snapshot_set and prim_vals[t["session_id"]] >= 0.20) else 1,
                    0 if (not t["success"]) else 1,
                    -prim_vals[t["session_id"]],
                ),
            )
            for t in cands:
                val = prim_vals[t["session_id"]]
                if val < 0.15:
                    continue
                if seen_bench[t["benchmark"]] >= 2 and len(chosen) < max_examples - 1:
                    continue
                rec = records[t["session_id"]]
                # Find first repeated tool step
                seen_sig = set()
                rep_steps = []
                for e in rec["events"]:
                    if e["is_tool"] and e["act"] != "finish":
                        if e["sig"] in seen_sig:
                            rep_steps.append(e["step"])
                        else:
                            seen_sig.add(e["sig"])
                opp_list = by_task_h[(t["task_group"], t["harness"])][1 - int(bool(t["success"]))]
                chosen.append(dict(
                    session_id=t["session_id"],
                    benchmark=t["benchmark"],
                    model=t["model"],
                    harness=t["harness"],
                    task_group=t["task_group"],
                    success=bool(t["success"]),
                    n_spans=int(t["n_spans"]),
                    hit_steps=sorted(set(rep_steps))[:8],
                    prim_value=round(float(val), 3),
                    has_snapshot=(t["session_id"] in snapshot_set),
                    contrast_session=opp_list[0] if opp_list else None,
                ))
                seen_bench[t["benchmark"]] += 1
                if len(chosen) >= max_examples:
                    break
        else:
            # Prefer matching outcome direction first, then diverse benchmarks & snapshots
            cands_dir = [t for t in ordered_traces if bool(t["success"]) == want_succ] + [
                t for t in ordered_traces if bool(t["success"]) != want_succ
            ]
            for t in cands_dir:
                sid = t["session_id"]
                hits = find_motif_hit_steps(records[sid]["events"], fam, tokens)
                if not hits:
                    continue
                if seen_bench[t["benchmark"]] >= 2 and len(chosen) < max_examples - 1:
                    continue
                opp_list = by_task_h[(t["task_group"], t["harness"])][1 - int(bool(t["success"]))]
                chosen.append(dict(
                    session_id=sid,
                    benchmark=t["benchmark"],
                    model=t["model"],
                    harness=t["harness"],
                    task_group=t["task_group"],
                    success=bool(t["success"]),
                    n_spans=int(t["n_spans"]),
                    hit_steps=hits[:8],
                    prim_value=None,
                    has_snapshot=(sid in snapshot_set),
                    contrast_session=opp_list[0] if opp_list else None,
                ))
                seen_bench[t["benchmark"]] += 1
                if len(chosen) >= max_examples:
                    break

        enriched.append(dict(
            **rule,
            tokens=tokens,
            gloss=RULE_GLOSS.get(feat, ""),
            examples=chosen,
        ))
    return enriched


def pick_smolagents_ast_samples(traces, records, snapshot_set):
    """Select 5 curated smolagents_code traces across 5 benchmarks with raw Python code vs AST-unpacked actions."""
    target_benches = ["swebench", "appworld", "browsecompplus", "tau2_retail", "tau2_airline"]
    smol_by_b = collections.defaultdict(list)
    for t in traces:
        if t["harness"] == "smolagents_code" and t["n_spans"] >= 5:
            rec = records[t["session_id"]]
            v2_tools = [e for e in rec["events"] if e["is_tool"] and e["act"] != "finish"]
            distinct_acts = len({e["act"] for e in v2_tools})
            if len(v2_tools) >= 4 and distinct_acts >= 2:
                smol_by_b[t["benchmark"]].append((t, len(v2_tools), distinct_acts))

    chosen_traces = []
    for b in target_benches:
        cands = smol_by_b[b]
        if not cands:
            continue
        # Prefer snapshot-backed, rich distinct actions, moderate length (8-22 spans)
        cands.sort(key=lambda x: (
            0 if x[0]["session_id"] in snapshot_set else 1,
            -x[2],
            abs(x[0]["n_spans"] - 12),
            x[0]["session_id"],
        ))
        chosen_traces.append(cands[0][0])

    # Load exact raw spans for ONLY these 5 sessions from data/raw/*.parquet
    by_file = collections.defaultdict(list)
    for t in chosen_traces:
        by_file[t["source_file"]].append(t)

    raw_spans_map = {}
    for fname, tlist in by_file.items():
        pf = pq.ParquetFile(ROOT / "data/raw" / fname)
        by_rg = collections.defaultdict(list)
        for t in tlist:
            by_rg[int(t["row_group"])].append(t)
        for rg, rlist in by_rg.items():
            tbl = pf.read_row_group(rg, columns=["session_id", "spans"]).to_pylist()
            for t in rlist:
                row = tbl[int(t["row_in_group"])]
                raw_spans_map[t["session_id"]] = row.get("spans") or []

    samples = []
    for t in chosen_traces:
        sid = t["session_id"]
        rec = records[sid]
        spans = raw_spans_map[sid]
        v1_seq = [a for a in t["fine"] if a != "finish"]
        v2_seq = [e["act"] for e in rec["events"] if e["act"] != "finish"]

        step_cards = []
        for si, sp in enumerate(spans):
            a = sp.get("attributes") or {}
            op = decode(a.get("gen_ai.output.messages"))
            text = "\n".join(str(p.get("content", "")) for _, _, p in parts(op) if p.get("type") == "text")
            code_str = extract_code_from_text(text)
            if not code_str:
                continue
            unpacked, used_regex = parse_code_calls(code_str)
            calls_out = []
            for fname_c, fargs in unpacked:
                act = classify_v2(fname_c, fargs)
                nt = norm_tool_name(fname_c)
                if isinstance(fargs, dict):
                    arg_prev = ", ".join(f"{k}={repr(v)[:70]}" for k, v in list(fargs.items())[:3])
                else:
                    arg_prev = str(fargs)[:120]
                calls_out.append(dict(
                    func=nt,
                    action=act,
                    is_finish=(act == "finish"),
                    args_preview=arg_prev,
                ))
            if not calls_out:
                continue
            step_cards.append(dict(
                step=si + 1,
                v1_action="code_text",
                parse_mode="regex fallback" if used_regex else "ast.parse",
                raw_code=code_str[:900] + ("\n# ... (truncated for preview)" if len(code_str) > 900 else ""),
                v2_calls=calls_out[:8],
            ))
            if len(step_cards) >= 5:
                break

        samples.append(dict(
            session_id=sid,
            benchmark=t["benchmark"],
            model=t["model"],
            harness=t["harness"],
            task_group=t["task_group"],
            success=bool(t["success"]),
            score=t["score"],
            n_spans=int(t["n_spans"]),
            has_snapshot=(sid in snapshot_set),
            v1_tool_count=0,
            v2_tool_count=sum(1 for e in rec["events"] if e["is_tool"] and e["act"] != "finish"),
            v1_sequence=v1_seq[:24],
            v2_sequence=v2_seq[:24],
            steps=step_cards,
        ))
    return samples


def main():
    summary = json.loads((ROOT / "results_v2_final/summary.json").read_text())
    audit_v2 = json.loads((ROOT / "results_v2_probe/features_v2_audit.json").read_text())
    manifest = json.loads((ROOT / "explorer/dist/data/evidence_manifest.json").read_text())
    snapshot_set = set(manifest.get("snapshot_sessions") or [])

    traces = [json.loads(l) for l in (ROOT / "data/final/traces.jsonl").open()]
    records, _ = build_unified_event_cache_v15(force=False)

    rules = summary["part4_stable_rules"]["rules"]
    enriched_rules = pick_rule_examples(rules, traces, records, snapshot_set, max_examples=6)
    ast_samples = pick_smolagents_ast_samples(traces, records, snapshot_set)

    fe_ridge_loho = next(r for r in summary["part2_loho_summary"] if r["model"] == "FE-Ridge")
    fe_ridge_main = next(r for r in summary["part1_main_summary"] if r["model"] == "FE-Ridge")
    rel30_main = next(r for r in summary["part1_main_summary"] if r["model"] == "Relaxed FE-Sparse (|S|=30)")

    out_payload = dict(
        meta=dict(
            n_stable_rules=len(enriched_rules),
            n_3of3=summary["part4_stable_rules"]["n_stable_3of3"],
            n_2of3=summary["part4_stable_rules"]["n_stable_2of3"],
            n_sign_conflicts=summary["part4_stable_rules"]["n_sign_conflicts"],
            ast_overall_recovery=round(audit_v2["smolagents_ast"]["recovery_by_benchmark"]["OVERALL"]["recovered_nonfinish_rate"], 4),
            ast_recovered_traces=audit_v2["smolagents_ast"]["recovery_by_benchmark"]["OVERALL"]["recovered_nonfinish"],
            ast_total_traces=audit_v2["smolagents_ast"]["recovery_by_benchmark"]["OVERALL"]["total"],
            fe_ridge_tm=round(fe_ridge_main["TM_mean"], 4),
            fe_ridge_th=round(fe_ridge_main["TH_mean"], 4),
            fe_ridge_loho_th=round(fe_ridge_loho["macro_TH_mean"], 4),
            fe_ridge_loho_th_len=round(fe_ridge_loho["macro_TH_len_mean"], 4),
            relaxed30_tm=round(rel30_main["TM_mean"], 4),
            relaxed30_th=round(rel30_main["TH_mean"], 4),
        ),
        stable_rules=enriched_rules,
        ast_samples=ast_samples,
    )

    out_path = ROOT / "explorer/dist/data/v2_demo.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB): "
          f"{len(enriched_rules)} stable rules, {len(ast_samples)} smolagents AST samples.")


if __name__ == "__main__":
    main()
