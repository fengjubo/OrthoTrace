"""Generate `results_v2_probe/step1_5_report.md` from saved Step 1.5 JSON outputs."""
import json
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2_probe"


def fmt(x, d=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}"


def fmt_pct(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100.0 * x:.{d}f}%"


def main():
    aud = json.loads((OUT / "features_v15_audit.json").read_text())
    res = json.loads((OUT / "step1_5_results.json").read_text())

    lines = []
    lines.append("# AgentTrace v2 Step 1.5 精修实验报告")
    lines.append("")
    lines.append("> **严格隔离与零泄漏核验**：全部代码与产物位于 `src/v2_probe/` 与 `results_v2_probe/`，未触碰 `results_final/`、`figures_paper/`、`explorer/dist/` 或任何主脚本。全部特征枚举、标准化、支撑集筛选、$\\lambda_1/\\lambda_2$ 交叉验证均严格限定于训练集任务内部（LOHO/LOMO 冷迁移中每折独立重挖 Motif 与重标准化），测试推理期严禁使用任何模型/框架/任务元数据。")
    lines.append("")

    # =========================================================================
    # SECTION 1: REFINEMENT 1
    # =========================================================================
    lines.append("## 1. 精修 1：特征清理与跨框架报错口径对齐")
    lines.append("")
    dims = res["feature_dims"]
    lines.append("### 1.1 Unigram 去重与维度核验")
    lines.append(f"- 合并完全等价的长度 1 `ngram:X` 与 `subsequence:X` 为单一 `unigram:X`，并对全部候选执行全局精确支持集去重。")
    lines.append(f"- `seed 4101` 训练集特征维度：旧版 `v1` = **{dims['v1_motifs']}**，去重后 `v2_motifs` = **{dims['v2_motifs_dedup']}**（相比 Step 1 的 422 维消除全部重复列，断言 `unique_cols == d` 100% 通过），`v2_2prim` = **{dims['v2_2prim']}**，`v2_3prim_clean` = **{dims['v2_3prim_clean']}**，公平无序多重集 `unordered_multiset_v2 (<=3)` = **{dims['v2_unordered_multiset']}**。")
    lines.append("")

    lines.append("### 1.2 `smolagents_code` 报错率漂移根因审计与修复前后对照")
    lines.append("")
    lines.append("逐条抽检 `smolagents_code` 触发 `fb_err` 的原始日志发现，Step 1 中 BrowseComp+（0.261）与 SWE-bench（0.184）报错率畸高的根因是将 **smolagents Python 沙盒/代码包装层错误** 混入了 **环境工具报错**：")
    lines.append("- **Python 语法解析错（`smol_sandbox_syntax`）**：如 `Code parsing failed on line 1 due to: SyntaxError: unterminated string literal`（其他框架不经过 Python 胶水代码执行）；")
    lines.append("- **Python 沙盒解释器限制（`smol_sandbox_interp`）**：如 `InterpreterError: Import of os/json is not allowed`、`Could not index ...`；")
    lines.append("- **30 秒沙盒执行超时（`smol_sandbox_timeout`）**：BrowseComp+ 上大量 `Code execution exceeded the maximum execution time of 30 seconds`。")
    lines.append("")
    lines.append("**`smolagents_code` 原始报错触发事件按根因拆解（span 级计数）**：")
    lines.append("")
    causes = aud["smolagents_error_causes_by_benchmark"]
    all_ckeys = sorted({k for c in causes.values() for k in c})
    lines.append("| Benchmark | " + " | ".join(f"`{k}`" for k in all_ckeys) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(all_ckeys)) + "|")
    for b in sorted(causes):
        vals = [str(causes[b].get(k, 0)) for k in all_ckeys]
        lines.append(f"| `{b}` | " + " | ".join(vals) + " |")
    lines.append("")

    for key, title in [
        ("err_rate_raw_table", "修复前（含 Python 沙盒错，`err_rate_raw`）"),
        ("err_rate_clean_table", "修复后（严格环境工具报错，`err_rate_clean`）"),
    ]:
        tbl = pd.DataFrame(aud[key])
        hs = list(tbl.columns)
        lines.append(f"**{title}**：")
        lines.append("")
        lines.append("| Benchmark | " + " | ".join(f"`{h}`" for h in hs) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(hs)) + "|")
        for b in sorted(tbl.index):
            lines.append(f"| `{b}` | " + " | ".join(fmt(tbl.loc[b, h], 3) for h in hs) + " |")
        lines.append("")

    lines.append("### 1.3 `A2` 原语子消融（2 纯参数原语 vs 3 原语 Clean vs 3 原语 Raw）")
    lines.append("")
    lines.append("| 模型变体 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in res["ladder"][:5]:
        lines.append(f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | {r['nnz']} |")
    p_cv = res["prim_cv_check"]
    lines.append("")
    lines.append(
        f"- 训练集 3 折 CV `FE-Ridge` 核验：`2-prim` CV Mean(TM,TH) = **{fmt(p_cv['two_prim']['best_cv_mean'])}** "
        f"(`TM={fmt(p_cv['two_prim']['best_cv_TM'])}`, `TH={fmt(p_cv['two_prim']['best_cv_TH'])}`) vs "
        f"`3-prim (clean)` CV Mean(TM,TH) = **{fmt(p_cv['three_prim_clean']['best_cv_mean'])}** "
        f"(`TM={fmt(p_cv['three_prim_clean']['best_cv_TM'])}`, `TH={fmt(p_cv['three_prim_clean']['best_cv_TH'])}`)。"
        f"严格依据训练集 CV 自动锁定 **`{res['chosen_mode']}`** 为主特征集（备选 `{res['alt_mode']}` 测试集参考：`FE-Ridge TM/TH = {fmt(p_cv['alt_mode_test_ridge']['TM'])}/{fmt(p_cv['alt_mode_test_ridge']['TH'])}`，`FE-ElasticNet TM/TH = {fmt(p_cv['alt_mode_test_en']['TM'])}/{fmt(p_cv['alt_mode_test_en']['TH'])}`）。"
    )
    lines.append("")

    # =========================================================================
    # SECTION 2: REFINEMENT 2
    # =========================================================================
    lines.append("## 2. 精修 2：`FE-ElasticNet` 联合正则与 `Relaxed FE-Sparse` 两步去偏")
    lines.append("")
    lines.append("### 2.1 配对构造对照（全部同任务相反结局配对 vs `TM ∪ TH` 精确单轴配对，训练集 3 折 CV）")
    lines.append("")
    lines.append("| 配对策略 | 有效训练任务数 | 训练配对总数 | `FE-Ridge` 最优 $\\lambda_2$ | `FE-Ridge` CV TM/TH (Mean) | `FE-ElasticNet` 最优 $(\\lambda_1, \\lambda_2)$ | `FE-EN` CV TM/TH (Mean) | `nnz` |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for pm, d in res["pair_mode_check"].items():
        mark = " ★" if pm == res["chosen_pair_mode"] else ""
        lines.append(
            f"| `{pm}`{mark} | {d['train_mixed_tasks']} | {d['train_pairs']:,} | {d['ridge_best_l2']} | "
            f"{fmt(d['ridge_cv_TM'])} / {fmt(d['ridge_cv_TH'])} (**{fmt(d['ridge_cv_mean'])}**) | "
            f"({d['en_best_l1']:.5f}, {d['en_best_l2']}) | "
            f"{fmt(d['en_cv_TM'])} / {fmt(d['en_cv_TH'])} (**{fmt(d['en_cv_mean'])}**) | {d['en_nnz']} |"
        )
    opm = res["other_pair_mode_diag"]
    lines.append("")
    lines.append(
        f"> 严格按训练集 CV 选定 **`{res['chosen_pair_mode']}`**（诊断参考：另一配对策略 `{opm['pair_mode']}` 在测试集上 "
        f"`FE-Ridge TM/TH = {fmt(opm['ridge_test']['TM'])}/{fmt(opm['ridge_test']['TH'])}`，`FE-ElasticNet TM/TH = {fmt(opm['en_test']['TM'])}/{fmt(opm['en_test']['TH'])}`）。"
    )
    lines.append("")

    lines.append("### 2.2 `FE-Ridge` $\\lambda_2$ 网格（训练集 3 折 CV）与 `Relaxed FE-Sparse` 紧凑支撑集 CV")
    lines.append("")
    lines.append("| `FE-Ridge` $\\lambda_2$ | CV `TM` | CV `TH` | CV `Mean(TM,TH)` | CV `TM_len` | CV `TH_len` |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in res["fe_ridge_cv_grid"]:
        lines.append(
            f"| `{r['lambda2']}` | {fmt(r['cv_TM'])} | {fmt(r['cv_TH'])} | **{fmt(r['cv_mean_TM_TH'])}** | "
            f"{fmt(r['cv_TM_len'])} | {fmt(r['cv_TH_len'])} |"
        )
    lines.append("")

    lines.append("### 2.3 精修后完整阶梯消融表（`seed 4101` 留出测试集）")
    lines.append("")
    lines.append("| 消融阶段 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz(w)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in res["ladder"]:
        lines.append(
            f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | "
            f"{fmt_pct(r['TM_nontie_cov'])} / {fmt_pct(r['TH_nontie_cov'])} | "
            f"{fmt(r['TM_nontie_acc'])} / {fmt(r['TH_nontie_acc'])} | {r['nnz']} |"
        )
    lines.append("")

    lines.append("### 2.4 `Relaxed FE-Sparse (|S|=30)` 学出的全部 30 个非零特征与权重（按 $|w_j|$ 排序）")
    lines.append("")
    lines.append("| 排名 | 特征名 | 去偏权重 $w_j$ | 关联方向 |")
    lines.append("|---:|---|---:|---|")
    for item in res["relaxed30_weights"]:
        lines.append(f"| {item['rank']} | `{item['feature']}` | **{item['weight']:+.4f}** | {item['direction']} |")
    lines.append("")

    # =========================================================================
    # SECTION 3: REFINEMENT 3
    # =========================================================================
    lines.append("## 3. 精修 3：公平无序多重集对照、半合成全基线与 OOD 冷迁移（LOHO / LOMO）")
    lines.append("")
    lines.append("### 3.1 强基线与公平无序多重集（`<=3`）主对照表 + 6 大基准分项 `TM / TH`")
    lines.append("")
    lines.append("| 模型 / 方法 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in res["comparison"]:
        lines.append(f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | {r['nnz']} |")
    lines.append("")

    bench_order = ["appworld", "browsecompplus", "swebench", "tau2_airline", "tau2_retail", "tau2_telecom"]
    lines.append("**6 大基准分项 `TM / TH` 细粒度对照（含 `A2 Pooled LogReg` 直接对比）**：")
    lines.append("")
    lines.append("| 模型 / 方法 | " + " | ".join(f"`{b}` (TM/TH)" for b in bench_order) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(bench_order)) + "|")
    for r in res["comparison"]:
        cells = [
            f"{fmt(r['per_bench']['TM'][b]['concordance'], 3)} / {fmt(r['per_bench']['TH'][b]['concordance'], 3)}"
            for b in bench_order
        ]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("### 3.2 半合成压力测试全基线对比（10 次重复，接入 `Pooled LogReg` 与 `Task-Grouped XGBRanker`）")
    lines.append("")
    ss = pd.DataFrame(res["semisynthetic_summary"])
    method_order = [
        "pooled_logreg", "xgb_ranker", "task_only", "dual_adjusted", "cab",
        "fe_elasticnet", "relaxed_fe_sparse", "oracle_context_reference",
    ]
    method_labels = {
        "pooled_logreg": "`A2: Pooled LogReg`",
        "xgb_ranker": "`Task-Grouped XGBRanker`",
        "task_only": "Task-Only",
        "dual_adjusted": "Simple Dual Adjusted",
        "cab": "Old Marginal CAB",
        "fe_elasticnet": "**FE-ElasticNet (CV)**",
        "relaxed_fe_sparse": "**Relaxed FE-Sparse (|S|=4)**",
        "oracle_context_reference": "Oracle Reference",
    }
    lines.append("| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for regime, strength in [("task", 1.5), ("task", 3.0), ("joint", 0.0), ("joint", 1.5), ("joint", 3.0)]:
        sub = ss[(ss.regime == regime) & (ss.strength == strength)].set_index("method")
        for m in method_order:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            lines.append(
                f"| `{regime}` | {strength:.1f} | {method_labels[m]} | **{fmt(r['precision_at4'], 3)}** | "
                f"{fmt(r['false_context_at4'], 3)} | {fmt(r['direct_correct_sign_at4'], 3)} | {fmt(r['heldout_direction'], 3)} |"
            )
    lines.append("")

    lines.append("### 3.3 OOD 冷迁移验证：Leave-One-Harness-Out (LOHO) 与 Leave-One-Model-Out (LOMO)")
    lines.append("")
    loho_df = pd.DataFrame(res["loho_rows"])
    lomo_df = pd.DataFrame(res["lomo_rows"])
    model_order = [
        "A2: Pooled LogReg (v2)",
        "Task-Grouped XGBRanker (v2)",
        "A3: FE-Ridge (v2)",
        "A4: FE-ElasticNet (v2)",
        "Relaxed FE-Sparse (nnz=30)",
    ]

    lines.append("**（a）LOHO 跨框架冷迁移（留出 1 个未见框架 + 严格隔离测试任务，评 `TH / TH_len`）**：")
    lines.append("")
    harnesses = ["claude_code", "openai_solo", "smolagents_code", "tool_calling"]
    lines.append("| 模型 | " + " | ".join(f"`{h}` (TH/TH_len)" for h in harnesses) + " | **Mean TH** | **Mean TH_len** |")
    lines.append("|---|" + "|".join(["---:"] * len(harnesses)) + "|---:|---:|")
    for m in model_order:
        sub = loho_df[loho_df.model == m].set_index("heldout")
        cells = [f"{fmt(sub.loc[h, 'main_conc'], 3)} / {fmt(sub.loc[h, 'len_conc'], 3)}" for h in harnesses]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **{fmt(sub['main_conc'].mean())}** | **{fmt(sub['len_conc'].mean())}** |")
    lines.append("")

    lines.append("**（b）LOMO 跨模型冷迁移（留出 1 个未见模型 + 严格隔离测试任务，评 `TM / TM_len`）**：")
    lines.append("")
    models = sorted(lomo_df["heldout"].unique().tolist())
    lines.append("| 模型 | " + " | ".join(f"`{md}` (TM/TM_len)" for md in models) + " | **Mean TM** | **Mean TM_len** |")
    lines.append("|---|" + "|".join(["---:"] * len(models)) + "|---:|---:|")
    for m in model_order:
        sub = lomo_df[lomo_df.model == m].set_index("heldout")
        cells = [f"{fmt(sub.loc[md, 'main_conc'], 3)} / {fmt(sub.loc[md, 'len_conc'], 3)}" for md in models]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **{fmt(sub['main_conc'].mean())}** | **{fmt(sub['len_conc'].mean())}** |")
    lines.append("")

    out_md = OUT / "step1_5_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
