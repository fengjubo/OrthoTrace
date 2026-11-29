"""Generate `results_v2_probe/step1_8_report.md` from Step 1.8 + Step 1.5 reference JSONs."""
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


def main():
    r18 = json.loads((OUT / "step1_8_results.json").read_text())
    r15 = json.loads((OUT / "step1_5_results.json").read_text())

    lines = []
    lines.append("# AgentTrace v2 Step 1.8 最终定型检验报告")
    lines.append("")
    lines.append("> **严格隔离与零泄漏核验**：仅运行于 `seed 4101`，全部新代码与产物位于 `src/v2_probe/` 与 `results_v2_probe/`，未触碰 `results_final/`、`figures_paper/` 或 `explorer/`。贪心 Jaccard 去冗余严格无监督、仅在训练集内拟合；`FE-XGBRanker` 的 3 轮 `base_margin` 交替优化严格在训练集及 CV 折内完成，测试期彻底丢弃 $\\hat{\\boldsymbol{\\eta}}$（`base_margin=0`）。")
    lines.append("")

    # =========================================================================
    # TEST 1
    # =========================================================================
    lines.append("## 1. 检验 1：贪心 Jaccard 去冗余聚类（`tau = 0.85` 与 `0.80`）")
    lines.append("")
    for tau_str in ["0.85", "0.8"]:
        if tau_str not in r18["test1_tau_results"]:
            continue
        tr = r18["test1_tau_results"][tau_str]
        ji = tr["dedup_info"]
        lines.append(f"### 1.{1 if tau_str=='0.85' else 2} 阈值 `tau = {float(tau_str):.2f}`（Motif `{ji['n_motifs_before']} -> {ji['n_motifs_after']}`，合并 `{ji['n_merged']}` 个克隆变体，加 3 原语总计 `{ji['total_after']}` 维）")
        lines.append("")
        lines.append("| 模型配置 | Train CV | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in tr["rows"]:
            lines.append(
                f"| {row['model']} | {fmt(row.get('cv_mean'))} | **{fmt(row['TM'])}** | **{fmt(row['TH'])}** | "
                f"{fmt(row['TM_len'])} | {fmt(row['TH_len'])} | {row['nnz']} |"
            )
        lines.append("")

    # Step 1.5 reference comparison for |S|=30 + 6 benchmarks
    best_tau_str = str(r18["best_tau"])
    best_tr = r18["test1_tau_results"][best_tau_str]
    bench_order = ["appworld", "browsecompplus", "swebench", "tau2_airline", "tau2_retail", "tau2_telecom"]

    lines.append(f"### 1.3 去冗余前后与无序多重集（`|S|=30`）6 大基准分项直面对比（Train-CV 选定 `tau = {r18['best_tau']:.2f}`）")
    lines.append("")
    # Pull Step 1.5 references
    ref_rel30_old = next(r for r in r15["comparison"] if "Relaxed FE-Sparse (|S|=30" in r["model"])
    ref_ms30 = next(r for r in r15["comparison"] if "Multiset <=3, |S|=30" in r["model"])
    ref_fer_old = next(r for r in r15["comparison"] if "A3: FE-Ridge" in r["model"])

    # Gather deduped rows from both taus for |S|=30 & FE-Ridge
    compare_t1 = [
        ("Step 1.5: Relaxed FE-Sparse (410d, |S|=30, all_task)", ref_rel30_old),
        ("Step 1.5: Relaxed FE-Sparse (Multiset <=3, |S|=30)", ref_ms30),
        ("Step 1.5: FE-Ridge (410d, all_task)", ref_fer_old),
    ]
    for tau_str in ["0.85", "0.8"]:
        if tau_str not in r18["test1_tau_results"]:
            continue
        for row in r18["test1_tau_results"][tau_str]["rows"]:
            if "|S|=30" in row["model"] or "FE-Ridge" in row["model"]:
                compare_t1.append((row["model"], row))

    lines.append("| 模型 | `TM` | `TH` | `TM_len` | `TH_len` | " + " | ".join(f"`{b}` (TM/TH)" for b in bench_order) + " |")
    lines.append("|---|---:|---:|---:|---:|" + "|".join(["---:"] * len(bench_order)) + "|")
    for lbl, r in compare_t1:
        cells = [f"{fmt(r['per_bench']['TM'][b]['concordance'], 3)}/{fmt(r['per_bench']['TH'][b]['concordance'], 3)}" for b in bench_order]
        lines.append(f"| {lbl} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | " + " | ".join(cells) + " |")
    lines.append("")

    # Show top absorbed clusters + 30 features of best tau Relaxed FE-Sparse (|S|=30, all_task)
    lines.append(f"**典型 Jaccard 聚类合并示例（`tau = {r18['best_tau']:.2f}`）**：")
    for cl in best_tr["dedup_info"]["top_merged_clusters"][:8]:
        lines.append(f"- 代表 `{cl['rep']}`（簇大小 {cl['size']}），吸收克隆变体：`{', '.join(cl['absorbed_sample'])}`")
    lines.append("")

    lines.append(f"**去冗余后 `Relaxed FE-Sparse (tau={r18['best_tau']:.2f}, all_task, |S|=30)` 学出的全部 30 个非零特征**：")
    lines.append("")
    lines.append("| 排名 | 特征名 | 权重 $w_j$ | 方向 |")
    lines.append("|---:|---|---:|---|")
    for item in best_tr["rel30_weights"]["all_task"]:
        lines.append(f"| {item['rank']} | `{item['feature']}` | **{item['weight']:+.4f}** | {item['direction']} |")
    lines.append("")

    # =========================================================================
    # TEST 2
    # =========================================================================
    lines.append("## 2. 检验 2：模型无关插件 `FE-XGBRanker`（3 轮 `base_margin` 交替去混杂）")
    lines.append("")
    lines.append("### 2.1 `seed 4101` 分布内 `TM / TH / TM_len / TH_len` 与 6 大基准分项对照")
    lines.append("")
    lines.append("| 模型 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` | " + " | ".join(f"`{b}` (TM/TH)" for b in bench_order) + " |")
    lines.append("|---|---:|---:|---:|---:|---:|" + "|".join(["---:"] * len(bench_order)) + "|")
    for r in r18["test2_fexgb_indist"]:
        cells = [f"{fmt(r['per_bench']['TM'][b]['concordance'], 3)}/{fmt(r['per_bench']['TH'][b]['concordance'], 3)}" for b in bench_order]
        lines.append(f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | {r['nnz']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("**3 轮块坐标下降（BCD）收敛轨迹（`FE-XGBRanker 410d, all_task`）**：")
    lines.append("")
    lines.append("| 轮次 | `std(eta)` | `max(|eta|)` | `std(f_tree)` | 使用特征数 `nnz` |")
    lines.append("|---:|---:|---:|---:|---:|")
    for t in r18["test2_fexgb_info"]["full_all"]["round_trace"]:
        lines.append(f"| Round {t['round']} | {t['eta_std']:.4f} | {t['eta_max_abs']:.4f} | {t['f_std']:.4f} | {t['nnz_feats']} |")
    lines.append("")

    lines.append("### 2.2 半合成强混杂探针（10 次重复：原生 `XGBRanker` vs `FE-XGBRanker`）")
    lines.append("")
    ss = pd.DataFrame(r18["test2_semisynthetic"])
    m_order = ["native_xgb_ranker", "fe_xgb_ranker", "fe_ridge", "oracle_context_reference"]
    m_lbl = {
        "native_xgb_ranker": "Native `Task-Grouped XGBRanker`",
        "fe_xgb_ranker": "**`FE-XGBRanker` (3-round `base_margin` BCD)**",
        "fe_ridge": "`FE-Ridge` (参考)",
        "oracle_context_reference": "Oracle Reference",
    }
    lines.append("| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for reg, st in [("task", 3.0), ("joint", 1.5), ("joint", 3.0)]:
        sub = ss[(ss.regime == reg) & (ss.strength == st)].set_index("method")
        for m in m_order:
            if m not in sub.index:
                continue
            row = sub.loc[m]
            lines.append(
                f"| `{reg}` | {st:.1f} | {m_lbl[m]} | **{fmt(row['precision_at4'], 3)}** | "
                f"{fmt(row['false_context_at4'], 3)} | {fmt(row['direct_correct_sign_at4'], 3)} | {fmt(row['heldout_direction'], 3)} |"
            )
    lines.append("")

    lines.append("### 2.3 OOD 冷迁移验证（LOHO 跨框架 & LOMO 跨模型）")
    lines.append("")
    loho_18 = pd.DataFrame(r18["loho_rows"])
    lomo_18 = pd.DataFrame(r18["lomo_rows"])
    # Include Step 1.5 Pooled LogReg & un-deduped FE-Ridge as reference rows
    loho_15 = pd.DataFrame(r15["loho_rows"])
    lomo_15 = pd.DataFrame(r15["lomo_rows"])
    loho_all = pd.concat([
        loho_15[loho_15.model.isin(["A2: Pooled LogReg (v2)", "A3: FE-Ridge (v2)", "Relaxed FE-Sparse (nnz=30)"])].assign(
            model=lambda d: "Ref(1.5): " + d.model
        ),
        loho_18,
    ], ignore_index=True)
    lomo_all = pd.concat([
        lomo_15[lomo_15.model.isin(["A2: Pooled LogReg (v2)", "A3: FE-Ridge (v2)"])].assign(
            model=lambda d: "Ref(1.5): " + d.model
        ),
        lomo_18,
    ], ignore_index=True)

    harnesses = ["claude_code", "openai_solo", "smolagents_code", "tool_calling"]
    lines.append("**（a）LOHO 跨框架冷迁移（`TH / TH_len`）**：")
    lines.append("")
    lines.append("| 模型 | " + " | ".join(f"`{h}`" for h in harnesses) + " | **Mean TH** | **Mean TH_len** |")
    lines.append("|---|" + "|".join(["---:"] * len(harnesses)) + "|---:|---:|")
    for m in loho_all["model"].drop_duplicates():
        sub = loho_all[loho_all.model == m].set_index("heldout")
        cells = [f"{fmt(sub.loc[h, 'main_conc'], 3)}/{fmt(sub.loc[h, 'len_conc'], 3)}" for h in harnesses]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **{fmt(sub['main_conc'].mean())}** | **{fmt(sub['len_conc'].mean())}** |")
    lines.append("")

    models = sorted(lomo_all["heldout"].unique().tolist())
    lines.append("**（b）LOMO 跨模型冷迁移（`TM / TM_len`）**：")
    lines.append("")
    lines.append("| 模型 | " + " | ".join(f"`{md}`" for md in models) + " | **Mean TM** | **Mean TM_len** |")
    lines.append("|---|" + "|".join(["---:"] * len(models)) + "|---:|---:|")
    for m in lomo_all["model"].drop_duplicates():
        sub = lomo_all[lomo_all.model == m].set_index("heldout")
        cells = [f"{fmt(sub.loc[md, 'main_conc'], 3)}/{fmt(sub.loc[md, 'len_conc'], 3)}" for md in models]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **{fmt(sub['main_conc'].mean())}** | **{fmt(sub['len_conc'].mean())}** |")
    lines.append("")

    out_md = OUT / "step1_8_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
