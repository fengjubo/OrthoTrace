"""Task 1 diagnostic + data audit for Task 2 (v2_probe). Never writes to results_final."""
import json, pathlib, collections, re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phase2_common import evaluate_patterns, candidates, membership, paired_concordance, split
from final_mining import rank
from prepare import decode, parts, classify

OUT = ROOT / "results_v2_probe"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/final"


def paired_concordance_detailed(df, scores, cols):
    """Exact replica of paired_concordance, plus tie rate and non-tie accuracy."""
    bytask = collections.defaultdict(list)
    bytask_tie = collections.defaultdict(list)
    bytask_nontie_acc = collections.defaultdict(list)
    bytask_bench = {}
    total_pairs = 0
    total_ties = 0
    total_wins = 0

    y = df.failure.to_numpy()
    for _, ix in df.groupby(cols).indices.items():
        bad = [i for i in ix if y[i] == 1]
        good = [i for i in ix if y[i] == 0]
        if not bad or not good:
            continue
        diff = scores[bad, None] - scores[None, good]
        wins = (diff > 0)
        ties = (diff == 0)
        val = float(np.mean(wins + 0.5 * ties))
        tie_rate = float(np.mean(ties))
        t = df.iloc[ix[0]].task_group
        bytask[t].append(val)
        bytask_tie[t].append(tie_rate)
        bytask_bench[t] = df.iloc[ix[0]].benchmark
        if np.any(~ties):
            bytask_nontie_acc[t].append(float(np.mean(wins[~ties])))
        total_pairs += diff.size
        total_ties += int(np.sum(ties))
        total_wins += int(np.sum(wins))

    task_conc = {t: float(np.mean(v)) for t, v in bytask.items()}
    task_tie = {t: float(np.mean(v)) for t, v in bytask_tie.items()}
    task_nt_acc = {t: float(np.mean(v)) for t, v in bytask_nontie_acc.items()}

    per_bench = {}
    for b in sorted(df.benchmark.unique()):
        ts = [t for t, bb in bytask_bench.items() if bb == b]
        ts_nt = [t for t in ts if t in task_nt_acc]
        per_bench[b] = dict(
            n_tasks=len(ts),
            concordance=float(np.mean([task_conc[t] for t in ts])) if ts else np.nan,
            tie_rate_task_avg=float(np.mean([task_tie[t] for t in ts])) if ts else np.nan,
            nontie_acc_task_avg=float(np.mean([task_nt_acc[t] for t in ts_nt])) if ts_nt else np.nan,
        )

    nontie_pairs = total_pairs - total_ties
    return dict(
        n_tasks=len(task_conc),
        concordance=float(np.mean(list(task_conc.values()))) if task_conc else np.nan,
        tie_rate_task_avg=float(np.mean(list(task_tie.values()))) if task_tie else np.nan,
        nontie_cov_task_avg=float(1.0 - np.mean(list(task_tie.values()))) if task_tie else np.nan,
        nontie_acc_task_avg=float(np.mean(list(task_nt_acc.values()))) if task_nt_acc else np.nan,
        total_pairs=int(total_pairs),
        tie_pairs=int(total_ties),
        tie_rate_pair_pooled=float(total_ties / max(1, total_pairs)),
        nontie_cov_pair_pooled=float(nontie_pairs / max(1, total_pairs)),
        nontie_acc_pair_pooled=float(total_wins / max(1, nontie_pairs)),
        per_bench=per_bench,
    )


def run_task1_diagnostics():
    df = pd.DataFrame(map(json.loads, (DATA / "traces.jsonl").open()))
    df_all = df.copy()
    df = df[df.n_spans >= 3].reset_index(drop=True)
    tr, te = split(df, 4101)
    train = df.iloc[tr].reset_index(drop=True)
    test = df.iloc[te].reset_index(drop=True)
    A = train.agent_actions.tolist()
    B = test.agent_actions.tolist()

    pats = [p for p in candidates(A) if "finish" not in p[1]]
    X = membership(A, pats)
    Z = membership(B, pats)
    a, _, _ = evaluate_patterns(train, X)

    diag = {}
    for method in ["cab", "dual_adjusted"]:
        ix, dirs = rank(a, X, method, 10)
        risk = Z[:, ix] @ dirs[ix] / max(1, len(ix))
        diag[method] = {}
        for cname, cols in [
            ("TM", ["task_group", "model"]),
            ("TH", ["task_group", "harness"]),
            ("TM_len", ["task_group", "model", "length_bin"]),
            ("TH_len", ["task_group", "harness", "length_bin"]),
        ]:
            diag[method][cname] = paired_concordance_detailed(test, risk, cols)

    print("=== TASK 1: OLD FULL CAB (TOP-10) ON SEED 4101 TEST ===")
    for cname in ["TM", "TH", "TM_len", "TH_len"]:
        d = diag["cab"][cname]
        print(
            f"  {cname:6s}: conc={d['concordance']:.4f} (tasks={d['n_tasks']}), "
            f"tie_pair={d['tie_rate_pair_pooled']:.4f} ({d['tie_pairs']}/{d['total_pairs']}), "
            f"tie_task={d['tie_rate_task_avg']:.4f}, "
            f"nontie_acc_pair={d['nontie_acc_pair_pooled']:.4f}, "
            f"nontie_acc_task={d['nontie_acc_task_avg']:.4f}"
        )
    print("\n--- Per-Benchmark TM / TH for Old Full CAB (Top-10) ---")
    for b in sorted(test.benchmark.unique()):
        tm_b = diag["cab"]["TM"]["per_bench"][b]
        th_b = diag["cab"]["TH"]["per_bench"][b]
        print(
            f"  {b:15s}: TM={tm_b['concordance']:.4f} (n={tm_b['n_tasks']}, tie={tm_b['tie_rate_task_avg']:.3f}, nt_acc={tm_b['nontie_acc_task_avg']:.3f}) | "
            f"TH={th_b['concordance']:.4f} (n={th_b['n_tasks']}, tie={th_b['tie_rate_task_avg']:.3f}, nt_acc={th_b['nontie_acc_task_avg']:.3f})"
        )

    return df_all, df, diag


def audit_data_sources(df_all):
    print("\n=== TASK 2 PRE-AUDIT: DATA SOURCES & COVERAGE ===")
    # 1. Check phase2 traces vs final traces
    p2 = {r["session_id"]: r for r in map(json.loads, (ROOT / "data/processed_phase2/traces.jsonl").open())}
    print(f"Final traces: {len(df_all)}, n_spans>=3: {(df_all.n_spans>=3).sum()}, phase2 traces: {len(p2)}")

    # Check harness x benchmark counts and tool_actions / tools / linked_tools coverage in phase2
    rows = []
    for _, r in df_all.iterrows():
        p = p2[r.session_id]
        rows.append(dict(
            session_id=r.session_id,
            benchmark=r.benchmark,
            harness=r.harness,
            n_spans=r.n_spans,
            n_fine=len(r.fine),
            n_p2_chat=p["agent_chats"],
            n_p2_calls=p["agent_calls"],
            n_p2_tools=p["tools"],
            n_p2_linked=p["linked_tools"],
            has_code_text=("code_text" in r.fine),
            n_code_text=sum(1 for a in r.fine if a == "code_text"),
            n_code_other_fine=sum(1 for a in r.fine if a == "code_other"),
        ))
    aud = pd.DataFrame(rows)
    print("\nBy harness:")
    print(aud.groupby("harness")[["n_spans", "n_p2_calls", "n_p2_tools", "n_p2_linked", "has_code_text", "n_code_text", "n_code_other_fine"]].mean().round(2))
    print("\nFraction of sessions with >=1 execute_tool span (n_p2_tools>0) by benchmark x harness:")
    print(aud.pivot_table(index="benchmark", columns="harness", values="n_p2_tools", aggfunc=lambda s: (s > 0).mean()).round(3))
    print("\nFraction of sessions with >=1 chat tool_call (n_p2_calls>0) by benchmark x harness:")
    print(aud.pivot_table(index="benchmark", columns="harness", values="n_p2_calls", aggfunc=lambda s: (s > 0).mean()).round(3))

    # 2. Sample raw_full spans for smolagents_code across all 6 benchmarks
    print("\n--- Inspecting smolagents_code raw spans (1 session per benchmark) ---")
    smol = df_all[df_all.harness == "smolagents_code"].groupby("benchmark").first().reset_index()
    by_file = collections.defaultdict(list)
    for _, r in smol.iterrows():
        by_file[r.full_source_file].append((r.full_row_group, r.full_row_in_group, r.benchmark, r.session_id))

    for fname, items in sorted(by_file.items()):
        pf = pq.ParquetFile(ROOT / "data/raw_full" / fname)
        for rg, ri, bench, sid in items:
            row = pf.read_row_group(rg).to_pylist()[ri]
            spans = row["spans"]
            ops = collections.Counter((s.get("attributes") or {}).get("gen_ai.operation.name") for s in spans)
            tool_names = collections.Counter(
                (s.get("attributes") or {}).get("gen_ai.tool.name")
                for s in spans if (s.get("attributes") or {}).get("gen_ai.operation.name") == "execute_tool"
            )
            sample_texts = []
            for s in spans:
                a = s.get("attributes") or {}
                if a.get("gen_ai.operation.name") == "chat":
                    msgs = decode(a.get("gen_ai.output.messages"))
                    txt = "\n".join(str(p.get("content", "")) for _, _, p in parts(msgs) if p.get("type") == "text")
                    if txt.strip():
                        sample_texts.append(txt[:500])
                        if len(sample_texts) >= 2:
                            break
            print(f"\n[{bench}] sid={sid} ops={dict(ops)} execute_tool_names={dict(tool_names.most_common(8))}")
            for k, t in enumerate(sample_texts):
                print(f"  chat_text[{k}]: {repr(t[:320])}")

    # 3. Inspect SWE-bench code_other in tools.jsonl AND raw chat spans
    print("\n--- Checking SWE-bench code_other counts in tools.jsonl vs fine ---")
    swe_sids = set(df_all[df_all.benchmark == "swebench"].session_id)
    cnt_tool = collections.Counter()
    sample_cmds = []
    with (ROOT / "data/processed_phase2/tools.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            if e["session_id"] in swe_sids:
                cnt_tool[e["action"]] += 1
                if e["action"] == "code_other" and len(sample_cmds) < 20:
                    sample_cmds.append(e["arguments"])
    print("SWE-bench tools.jsonl action counts:", dict(cnt_tool.most_common(10)))
    print("Sample SWE-bench code_other args:")
    for c in sample_cmds[:10]:
        print(" ", repr(str(c)[:200]))


if __name__ == "__main__":
    df_all, df, diag = run_task1_diagnostics()
    (OUT / "task1_diagnostics.json").write_text(json.dumps(diag, indent=2))
    audit_data_sources(df_all)
