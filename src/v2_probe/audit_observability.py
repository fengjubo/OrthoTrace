"""Detailed observability & schema audit for Task 2 (smolagents_code code_text, SWE-bench code_other, args & errors)."""
import json, pathlib, collections, re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prepare import decode, parts, classify

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)

def main():
    df = pd.DataFrame(map(json.loads, (ROOT / "data/final/traces.jsonl").open()))
    df_main = df[df.n_spans >= 3].reset_index(drop=True)
    sid_set = set(df.session_id)
    sid_meta = df.set_index("session_id")[["benchmark", "harness", "model", "n_spans"]].to_dict("index")

    # 1. Audit tools.jsonl across ALL 6 benchmarks x 5 harnesses
    sess_stats = {
        sid: dict(n_tools=0, n_with_args=0, n_nonempty_args=0, n_result_present=0, n_error=0, n_ok=0, n_observed=0, n_missing=0)
        for sid in sid_set
    }
    swe_code_other_by_harness = collections.Counter()
    with (ROOT / "data/processed_phase2/tools.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            sid = e["session_id"]
            if sid not in sess_stats:
                continue
            st = sess_stats[sid]
            st["n_tools"] += 1
            if e["arguments"] is not None:
                st["n_with_args"] += 1
                if e["arguments"] != {} and e["arguments"] != "":
                    st["n_nonempty_args"] += 1
            if e["result_present"]:
                st["n_result_present"] += 1
            fb = e["feedback"]
            if fb in ("error", "ok", "observed", "missing"):
                st["n_" + fb] += 1
            if sid_meta[sid]["benchmark"] == "swebench" and e["action"] == "code_other":
                swe_code_other_by_harness[sid_meta[sid]["harness"]] += 1

    st_df = pd.DataFrame.from_dict(sess_stats, orient="index")
    st_df.index.name = "session_id"
    m = df.merge(st_df, on="session_id")
    m["has_tools"] = (m.n_tools > 0).astype(float)
    m["has_args"] = (m.n_with_args > 0).astype(float)
    m["has_result"] = (m.n_result_present > 0).astype(float)
    m["has_error"] = (m.n_error > 0).astype(float)
    m["err_rate_per_tool"] = m.n_error / np.maximum(1, m.n_tools)
    m["res_rate_per_tool"] = m.n_result_present / np.maximum(1, m.n_tools)
    m["arg_rate_per_tool"] = m.n_with_args / np.maximum(1, m.n_tools)

    print("=== TOOLS.JSONL OBSERVABILITY (ALL 10,038 TRACES) ===")
    print("\n1) Session has >=1 execute_tool span (benchmark x harness):")
    print(m.pivot_table(index="benchmark", columns="harness", values="has_tools", aggfunc="mean").round(3))
    print("\n2) Mean execute_tool count per session (benchmark x harness):")
    print(m.pivot_table(index="benchmark", columns="harness", values="n_tools", aggfunc="mean").round(1))
    print("\n3) Tool-level argument presence rate (benchmark x harness):")
    print(m[m.n_tools > 0].pivot_table(index="benchmark", columns="harness", values="arg_rate_per_tool", aggfunc="mean").round(3))
    print("\n4) Tool-level result_present rate (benchmark x harness):")
    print(m[m.n_tools > 0].pivot_table(index="benchmark", columns="harness", values="res_rate_per_tool", aggfunc="mean").round(3))
    print("\n5) Session has >=1 detected tool error (benchmark x harness):")
    print(m.pivot_table(index="benchmark", columns="harness", values="has_error", aggfunc="mean").round(3))
    print("\n6) Mean error rate per tool call (benchmark x harness):")
    print(m[m.n_tools > 0].pivot_table(index="benchmark", columns="harness", values="err_rate_per_tool", aggfunc="mean").round(3))

    print("\n=== SWE-BENCH code_other in tools.jsonl by harness ===")
    print(dict(swe_code_other_by_harness), "TOTAL =", sum(swe_code_other_by_harness.values()))

    # 2. Check smolagents_code chat spans in data/raw/*.parquet vs data/raw_full/*.parquet
    print("\n=== SMOLAGENTS_CODE FORMAT AUDIT IN data/raw/*.parquet ===")
    smol_sids = set(df[df.harness == "smolagents_code"].session_id)
    fmt_counts = collections.Counter()
    samples_by_fmt = {}
    for f in sorted((ROOT / "data/raw").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["session_id", "spans"]).to_pylist():
                sid = r["session_id"]
                if sid not in smol_sids:
                    continue
                for s in r["spans"] or []:
                    a = s.get("attributes") or {}
                    op = decode(a.get("gen_ai.output.messages"))
                    calls = [p for _, _, p in parts(op) if p.get("type") == "tool_call"]
                    if calls:
                        fmt_counts["has_tool_call"] += 1
                        continue
                    text = "\n".join(str(p.get("content", "")) for _, _, p in parts(op) if p.get("type") == "text")
                    if not text.strip():
                        fmt_counts["empty"] += 1
                        continue
                    # Detect format
                    stripped = text.strip()
                    if stripped.startswith("{") and '"code"' in stripped:
                        fmt = "json_code"
                    elif "```python" in text or "```py" in text:
                        fmt = "markdown_python"
                    elif "<code>" in text:
                        fmt = "xml_code"
                    elif "Calling tools:" in text:
                        fmt = "calling_tools"
                    elif '"code"' in text:
                        fmt = "embedded_json_code"
                    else:
                        fmt = "other_text"
                    fmt_counts[fmt] += 1
                    if fmt not in samples_by_fmt:
                        samples_by_fmt[fmt] = text[:500]
    print("smolagents_code span text formats in data/raw:", dict(fmt_counts))
    for k, v in samples_by_fmt.items():
        print(f"\n  [sample {k}]: {repr(v[:400])}")


if __name__ == "__main__":
    main()
