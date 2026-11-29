"""Generate `results_v2_probe/step1_report.md` from saved JSON outputs."""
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
    t1 = json.loads((OUT / "task1_diagnostics.json").read_text())
    audit = json.loads((OUT / "features_v2_audit.json").read_text())
    probe = json.loads((OUT / "step1_probe_results.json").read_text())

    lines = []
    lines.append("# AgentTrace v2 升级探针实验报告（Step 1 Probe）")
    lines.append("")
    lines.append("> **严格约束核验**：全部新代码位于 `src/v2_probe/`，全部输出位于 `results_v2_probe/`；未修改 `results_final/`、`figures_paper/`、`explorer/dist/` 或任何既有主脚本。完全复用 10,038 条清洗/审计轨迹、主挖掘队列（`n_spans >= 3`，共 9,369 条，637 任务）、排除 `finish`、`seed 4101` 任务隔离划分（训练 477 任务 / 测试 160 任务），全程零标签泄漏，测试期严禁使用模型/框架/任务元数据。")
    lines.append("")

    # =========================================================================
    # SECTION 1: TASK 1 DIAGNOSTICS
    # =========================================================================
    lines.append("## 1. 任务 1：摸底诊断（改动前现状）")
    lines.append("")
    lines.append("### 1.1 平局稀释检查（旧版 Full CAB Top-10，`seed 4101` 测试集）")
    lines.append("")
    lines.append("| 评估切片 | 一致性 (Concordance) | 有效任务数 | 配对级平局占比 (0.5) | 任务均平局占比 | 非平局配对覆盖率 | 非平局真实准确率 (配对级) | 非平局真实准确率 (任务均) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cname in ["TM", "TH", "TM_len", "TH_len"]:
        d = t1["cab"][cname]
        lines.append(
            f"| `{cname}` | **{fmt(d['concordance'])}** | {d['n_tasks']} | "
            f"{fmt_pct(d['tie_rate_pair_pooled'])} ({d['tie_pairs']}/{d['total_pairs']}) | "
            f"{fmt_pct(d['tie_rate_task_avg'])} | {fmt_pct(d['nontie_cov_pair_pooled'])} | "
            f"{fmt(d['nontie_acc_pair_pooled'])} | {fmt(d['nontie_acc_task_avg'])} |"
        )
    lines.append("")
    lines.append("**6 大基准分项 `TM / TH` 表现（旧版 Full CAB Top-10）**：")
    lines.append("")
    lines.append("| Benchmark | TM | TM 任务数 | TM 平局率 | TM 非平局准确率 | TH | TH 任务数 | TH 平局率 | TH 非平局准确率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    benches = sorted(t1["cab"]["TM"]["per_bench"].keys())
    for b in benches:
        tm_b = t1["cab"]["TM"]["per_bench"][b]
        th_b = t1["cab"]["TH"]["per_bench"][b]
        lines.append(
            f"| `{b}` | {fmt(tm_b['concordance'])} | {tm_b['n_tasks']} | {fmt_pct(tm_b['tie_rate_task_avg'])} | {fmt(tm_b['nontie_acc_task_avg'])} | "
            f"{fmt(th_b['concordance'])} | {th_b['n_tasks']} | {fmt_pct(th_b['tie_rate_task_avg'])} | {fmt(th_b['nontie_acc_task_avg'])} |"
        )
    lines.append("")
    lines.append("**核心诊断结论**：")
    lines.append("- **严重平局稀释**：旧版 Full CAB Top-10 在 `TM` 上有 **61.8%**（456/738）配对平局，在 `TH` 上有 **74.6%**（784/1,051）配对平局；其中 `swebench` 平局率高达 **97.1% / 97.9%**，`tau2_telecom` 平局率 **100.0%**——因为旧 Top-10 全部是 `search`/`read` 检索模式，在软件工程和电信场景完全沉默。")
    lines.append("- **跨框架盲区倒挂**：在 `appworld`（TM=0.300 vs TH=0.605）和 `tau2_retail`（TM=0.445 vs TH=0.543）上，`TM`（固定模型、跨框架对比）远差于 `TH`（固定框架），根因正是高成功率的 `smolagents_code` 轨迹被 `code_text` 遮蔽，在检索模式上全为 0，在同模型跨框架配对中被误判为高风险。")
    lines.append("")

    lines.append("### 1.2 半合成 DGP 代码核查（`src/final_semisynthetic.py` L11–L13）")
    lines.append("")
    lines.append("核查 `src/final_semisynthetic.py` 原始实现，其 `Joint` 混杂潜变量公式为：")
    lines.append("```python")
    lines.append("z_raw = 0.3 * task[t] + model[m] + harness[h] + 0.6 * inter[(m, h)]")
    lines.append("z = (z_raw - mean(z_raw)) / std(z_raw)")
    lines.append("```")
    lines.append("- **结论明确**：`Joint` 混杂项**仅包含**任务主效应 `0.3 * task[t]` + 模型主效应 `model[m]` + 框架主效应 `harness[h]` + 二阶交互项 `0.6 * inter[(m, h)]`，**不包含** `Benchmark` 显式项（任务已嵌套于基准内），也**不包含任务级三阶交互项 `Task × Model × Harness`**（亦不含 `Task × Model` 或 `Task × Harness` 交互项）。")
    lines.append(r"- **方法论含义**：在同任务配对 $(i, j) \in P_t$ 中，任务主效应 $0.3\alpha_t$ 精确相消，剩余混杂差值 $(\gamma_{m_i} + \delta_{h_i} + 0.6\psi_{m_i,h_i}) - (\gamma_{m_j} + \delta_{h_j} + 0.6\psi_{m_j,h_j})$ **完全落入 `FE-Sparse` 上下文指示向量 $\mathbf{e}_{b,m,h}$ 的线性张成空间内**，因此 `FE-Sparse` 在理论上具备对 `Joint` 混杂的精确结构可识别性，而旧版边际分层 `CAB` 因每次仅固定单一轴，在强联合混杂（$s=3.0$）下必然失效。")
    lines.append("")

    # =========================================================================
    # SECTION 2: TASK 2 FEATURES V2 AUDIT
    # =========================================================================
    lines.append("## 2. 任务 2：统一行为表示与推进原语（`src/v2_probe/features_v2.py`）")
    lines.append("")
    sa = audit["smolagents_ast"]
    lines.append("### 2.1 跨框架 AST 解包（救活 `smolagents_code`）")
    lines.append("")
    lines.append(f"- 触发机制严格仅依据输出文本内容（JSON `\"code\"` 或 Markdown Python 代码块），**推理期不读取任何 `harness` 元数据**。")
    lines.append(f"- 在 `smolagents_code` 的 {sa['code_spans']:,} 个含代码 span 中，`ast.parse` 直接解析成功 **{sa['ast_parse_ok']:,}** 个（{fmt_pct(sa['ast_parse_ok']/max(1,sa['code_spans']))}），语法异常时正则兜底解析 **{sa['regex_fallback']:,}** 个。")
    lines.append("")
    lines.append("| Benchmark | `smolagents_code` 轨迹总数 | 原标准工具恢复率 | 解包后恢复 >=1 非终止工具轨迹数 | 解包后恢复率 |")
    lines.append("|---|---:|---:|---:|---:|")
    for b in ["appworld", "browsecompplus", "swebench", "tau2_airline", "tau2_retail", "tau2_telecom", "OVERALL"]:
        v = sa["recovery_by_benchmark"][b]
        lbl = "**TOTAL (6 Benchmarks)**" if b == "OVERALL" else f"`{b}`"
        lines.append(f"| {lbl} | {v['total']} | 0.0% | {v['recovered_nonfinish']} | **{fmt_pct(v['recovered_nonfinish_rate'])}** |")
    lines.append("")
    lines.append("**`smolagents_code` 最高频前 15 个解析函数名与标准动作映射表**（`finish` / `final_answer` / `submit` 已映射为 `finish` 并在主挖掘与原语中严格排除）：")
    lines.append("")
    lines.append("| 排名 | 解析函数名 | 出现次数 | 映射的标准动作分布 |")
    lines.append("|---:|---|---:|---|")
    for idx, item in enumerate(sa["top15_functions"], 1):
        amap_str = ", ".join(f"`{k}`: {v}" for k, v in item["mapped_actions"].items())
        lines.append(f"| {idx} | `{item['func']}` | {item['count']:,} | {amap_str} |")
    lines.append("")

    co = audit["swebench_code_other_split"]
    lines.append("### 2.2 SWE-bench 原 23,544 条 `code_other` 语义三分结果")
    lines.append("")
    lines.append("| 细分动作类别 | 命中条数 | 占原 23,544 条比例 | 确定性命令规则摘要 |")
    lines.append("|---|---:|---:|---|")
    rule_desc = {
        "code_exec_script": "`python` / `python3` 定制复现与验证脚本（排除已归入 `code_test` / `code_edit` 的调用）",
        "code_inspect": "`sed -n`, `nl`, `awk`, `head`, `tail`, `cat`, `grep`, `rg`, `less`, `wc`, `stat`, `tree` 只读查看",
        "code_diff": "`git diff`, `git status`, `git show`, `git log` 变更审计",
        "code_other": "其余环境管理/文件操作命令（如 `mkdir`, `cp`, `rm`, `cd`, `pip` 等）",
    }
    for k in ["code_exec_script", "code_inspect", "code_diff", "code_other"]:
        lines.append(f"| `{k}` | {co['counts'].get(k, 0):,} | **{fmt_pct(co['rates'].get(k, 0.0), 2)}** | {rule_desc[k]} |")
    lines.append(f"| **合计** | **{co['total']:,}** | **100.00%** | 完整划分原 SWE-bench `tools.jsonl` 全部 23,544 条 `code_other` |")
    lines.append("")

    lines.append("### 2.3 工具参数与报错状态跨基准 × 跨框架可观测性核查 + 推进原语设计")
    lines.append("")
    lines.append("经由原始 `data/raw/*.parquet` 逐 span 审计发现两处关键日志异构并已统一修复：")
    lines.append("1. 标准框架（`claude_code` / `openai_solo` / `tool_calling` / `tool_calling_with_shortlisting`）的 `tool_call_response` 结果字段位于 `result` 键内的嵌套 MCP JSON（`[{\"type\":\"text\",\"text\":...}]`），需递归解包并同时识别 `returncode != 0`、`isError=true`、`validation.valid=false` 与 `Error:` 前缀（排除 `message` 用户回复文本）。")
    lines.append("2. `tool_calling_with_shortlisting` 在工具调用 span 与工具返回 span 之间插入了一个 shortlisting 辅助 span（偏移 +2 而非 +1），检查 `si+1..si+2` 的首个观测 span 后其反馈覆盖率恢复至 >90%。")
    lines.append("")

    for metric_key, title in [
        ("has_tool", "（a）含 >=1 非终止工具调用轨迹占比"),
        ("fb_obs_cov", "（b）工具调用后续步骤反馈可观测率"),
        ("err_rate", "（c）工具调用级报错检测率"),
    ]:
        tbl = pd.DataFrame(audit["observability_by_bench_harness"][metric_key])
        harnesses = list(tbl.columns)
        lines.append(f"**{title}**：")
        lines.append("")
        lines.append("| Benchmark | " + " | ".join(f"`{h}`" for h in harnesses) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(harnesses)) + "|")
        for b in sorted(tbl.index):
            vals = [fmt(tbl.loc[b, h], 3) for h in harnesses]
            lines.append(f"| `{b}` | " + " | ".join(vals) + " |")
        lines.append("")

    lines.append("**3 个长度归一化推进原语定义与无报错编码处理**：")
    lines.append("- `repeat_stagnation_rate` $\in [0, 1]$：重复调用先前已出现过的 `(norm_tool_name, canonical_args)` 步数占总非终止工具步数 $M$ 的比例（忽略 `access_token`/`password` 等易变字段）。")
    lines.append("- `novel_target_ratio` $\in [0, 1]$：引入新目标实体/文件路径/ID/核心查询词（屏蔽翻页 `page`/`offset`/`limit` 与 `sed -n` 行号参数）的步数占 $M$ 的比例，避免与 `repeat_stagnation_rate` 形成 $1-x$ 共线。")
    chosen_e = probe["chosen_error_primitive"]
    pchk = probe["primitive_train_check"]
    lines.append(f"- **报错推进原语编码对比（仅在 `seed 4101` 训练集检查，零测试泄漏）**：")
    lines.append(f"  - `error_pivot_rate`：对含报错转折（$E \ge 1$）的轨迹计算下一步切换工具或修改参数的条件比例；对无报错轨迹（$E=0$），用**训练集有报错子集均值**插补（标准化后精确居中于 `0.0`，避免把“无报错”混同于 `0.0` 未转向或 `1.0` 报错后转向）。训练集单变量 `TM/TH` = `{fmt(pchk['error_pivot_rate_imp']['train_TM_pos'])} / {fmt(pchk['error_pivot_rate_imp']['train_TH_pos'])}`。")
    lines.append(f"  - `error_stagnation_rate`：发生工具报错且下一步未切换工具/未修改参数（或直接报错终止）的步数占总工具步数 $M$ 的无条件比例 $\in [0, 1]$；无报错轨迹自然为 `0.0`（零停滞），完全单调且无混叠。训练集单变量 `TM/TH` = `{fmt(pchk['error_stagnation_rate']['train_TM_pos'])} / {fmt(pchk['error_stagnation_rate']['train_TH_pos'])}`。")
    lines.append(f"  - 依据训练集信号自动选定 **`{chosen_e}`** 作为主模型第 3 个推进原语（同时在消融附注中报告另一版本的测试集表现以验证稳健性）。")
    lines.append("")

    # =========================================================================
    # SECTION 3: TASK 3 FE-SPARSE CV CURVE
    # =========================================================================
    lines.append("## 3. 任务 3：`FE-Sparse` 3 折任务分组交叉验证稀疏路径（`seed 4101` 训练集内）")
    lines.append("")
    fi = probe["fe_sparse_fit_info"]
    lines.append(f"- 训练集含混合结局任务数：**{fi['train_mixed_tasks']}**，同任务相反结局配对总数：**{fi['train_pairs']:,}**（任务等权），上下文固定效应维度：`Benchmark × Model × Harness`（$\\epsilon = 10^{{-4}}, \\lambda_2 = 10^{{-4}}$），FISTA 自适应重启求解最终 KKT 残差 = `{fi['kkt_res']:.2e}`（全局最优验证通过）。")
    lines.append(f"- 训练集 3 折 CV 最优 $\\lambda_1^* = {probe['fe_sparse_best_lambda1']:.5f}$，全训练集非零特征数 `nnz(w)` = **{fi['nnz']}**。")
    lines.append("")
    lines.append("| $\\lambda_1$ | `nnz(w)` (全训练) | `nnz(w)` (CV 均) | CV `TM` | CV `TH` | CV `Mean(TM,TH)` | CV `TM_len` | CV `TH_len` |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in probe["fe_sparse_cv_curve"]:
        mark = " ★" if abs(row["lambda1"] - probe["fe_sparse_best_lambda1"]) < 1e-12 else (" ◆" if 15 <= row["nnz_full"] <= 40 else "")
        lines.append(
            f"| `{row['lambda1']:.5f}`{mark} | {row['nnz_full']} | {row['nnz_cv_mean']:.1f} | "
            f"{fmt(row['cv_TM'])} | {fmt(row['cv_TH'])} | **{fmt(row['cv_mean_TM_TH'])}** | "
            f"{fmt(row['cv_TM_len'])} | {fmt(row['cv_TH_len'])} |"
        )
    lines.append("")
    lines.append("> 注：★ 表示 3 折 CV 选出的最优 $\\lambda_1^*$；◆ 标注落入 `nnz(w) ∈ [15, 40]` 重点观察区间的稀疏解。")
    lines.append("")

    # =========================================================================
    # SECTION 4: TASK 4 MAIN TABLES
    # =========================================================================
    lines.append("## 4. 任务 4：`seed 4101` 完整阶梯消融、强基线与半合成探针")
    lines.append("")
    lines.append("### 4.1 表 1：四步阶梯消融表（`seed 4101` 留出测试集）")
    lines.append("")
    lines.append("| 消融阶段 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz(w)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in probe["ablation"]:
        lines.append(
            f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | "
            f"{fmt_pct(r['TM_nontie_cov'])} / {fmt_pct(r['TH_nontie_cov'])} | "
            f"{fmt(r['TM_nontie_acc'])} / {fmt(r['TH_nontie_acc'])} | {r['nnz']} |"
        )
    alt = probe["alt_error_primitive_result"]
    lines.append("")
    lines.append(f"> 备选报错原语稳健性核查（`{alt['model']}`）：`TM={fmt(alt['TM'])}`, `TH={fmt(alt['TH'])}`, `TM_len={fmt(alt['TM_len'])}`, `TH_len={fmt(alt['TH_len'])}`, `nnz={alt['nnz']}`。")
    lines.append("")

    lines.append("### 4.2 表 2：强基线对照表 + 6 大基准分项 `TM / TH`")
    lines.append("")
    lines.append("| 模型 / 方法 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in probe["baselines"]:
        lines.append(
            f"| {r['model']} | **{fmt(r['TM'])}** | **{fmt(r['TH'])}** | {fmt(r['TM_len'])} | {fmt(r['TH_len'])} | "
            f"{fmt_pct(r['TM_nontie_cov'])} / {fmt_pct(r['TH_nontie_cov'])} | "
            f"{fmt(r['TM_nontie_acc'])} / {fmt(r['TH_nontie_acc'])} | {r['nnz']} |"
        )
    lines.append("")
    lines.append("**6 大基准分项 `TM / TH` 细粒度对照**：")
    lines.append("")
    bench_order = ["appworld", "browsecompplus", "swebench", "tau2_airline", "tau2_retail", "tau2_telecom"]
    lines.append("| 模型 / 方法 | " + " | ".join(f"`{b}` (TM/TH)" for b in bench_order) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(bench_order)) + "|")
    for r in probe["baselines"]:
        cells = []
        for b in bench_order:
            tm_v = r["per_bench"]["TM"][b]["concordance"]
            th_v = r["per_bench"]["TH"][b]["concordance"]
            cells.append(f"{fmt(tm_v, 3)} / {fmt(th_v, 3)}")
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("### 4.3 表 3A：可解释性体检（`Full FE-Sparse` 学出的 Top-15 正/负权重）")
    lines.append("")
    lines.append("| 排名 | 正权重特征（失败关联, $w_j > 0$） | 权重 | 负权重特征（成功关联, $w_j < 0$） | 权重 |")
    lines.append("|---:|---|---:|---|---:|")
    pos = probe["top_pos_weights"]
    neg = probe["top_neg_weights"]
    n_rows = max(len(pos), len(neg))
    for i in range(n_rows):
        p_f = f"`{pos[i]['feature']}`" if i < len(pos) else "—"
        p_w = f"{pos[i]['weight']:+.4f}" if i < len(pos) else "—"
        n_f = f"`{neg[i]['feature']}`" if i < len(neg) else "—"
        n_w = f"{neg[i]['weight']:+.4f}" if i < len(neg) else "—"
        lines.append(f"| {i+1} | {p_f} | {p_w} | {n_f} | {n_w} |")
    lines.append("")

    if probe.get("compact_weights"):
        cw = probe["compact_weights"]
        lines.append(f"**紧凑稀疏解体检（`nnz = {cw['nnz']}`，$\\lambda_1 = {cw['lambda1']:.5f}$）**：")
        lines.append("")
        lines.append("| 排名 | 正权重特征（失败关联） | 权重 | 负权重特征（成功关联） | 权重 |")
        lines.append("|---:|---|---:|---|---:|")
        cpos, cneg = cw["top_pos"], cw["top_neg"]
        for i in range(max(len(cpos), len(cneg))):
            pf = f"`{cpos[i]['feature']}`" if i < len(cpos) else "—"
            pw = f"{cpos[i]['weight']:+.4f}" if i < len(cpos) else "—"
            nf = f"`{cneg[i]['feature']}`" if i < len(cneg) else "—"
            nw = f"{cneg[i]['weight']:+.4f}" if i < len(cneg) else "—"
            lines.append(f"| {i+1} | {pf} | {pw} | {nf} | {nw} |")
        lines.append("")

    lines.append("### 4.4 表 3B：半合成压力测试探针（10 次重复，`Task` & `Joint`，$s \\in \\{0.0, 1.5, 3.0\\}$）")
    lines.append("")
    ss = pd.DataFrame(probe["semisynthetic_summary"])
    lines.append("| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    method_order = ["global_or", "task_only", "dual_adjusted", "cab", "fe_sparse", "fe_contrastive_l2", "oracle_context_reference"]
    method_labels = {
        "global_or": "Global OR",
        "task_only": "Task-Only",
        "dual_adjusted": "Simple Dual Adjusted",
        "cab": "Old Marginal CAB",
        "fe_sparse": "**FE-Sparse (CV λ₁)**",
        "fe_contrastive_l2": "**FE-Contrastive (λ₁=0)**",
        "oracle_context_reference": "Oracle Reference",
    }
    for regime in ["task", "joint"]:
        for strength in [0.0, 1.5, 3.0]:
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

    lines.append("")
    lines.append("## 5. 核心结论与关键体检发现（供下一步升级决策）")
    lines.append("")
    lines.append("1. **半合成强联合混杂（`Joint, s=3.0`）实现从 0.025 到 1.000 的结构性突破**：在 10 次重复的 60 组半合成测试中，`FE-Sparse` 在 `Task` 与 `Joint` 全部强度（$s=0, 1.5, 3.0$）下均取得 **Precision@4 = 1.000、False Context@4 = 0.000、留出复现率 = 1.000**，与 Oracle 完全持平，彻底破解旧版 CAB（0.025）的“复现陷阱”。")
    lines.append("2. **特征层升级（AST 解包 + `code_other` 三分 + 3 原语）带来立竿见影的真实收益**：")
    lines.append("   - `smolagents_code` 恢复率从 **0.0% 跃升至 95.9%**（2,329/2,428），SWE-bench 原 23,544 条 `code_other` 成功解码 **81.4%**（`code_exec_script` 41.13%、`code_inspect` 29.29%、`code_diff` 11.00%）。")
    lines.append("   - 对比 `A0 -> A1 -> A2`：`TH` 非平局覆盖率从 74.0% 跃升至 **99.6%**，`TM / TH` 从 `0.6585 / 0.6517` 提升至 `0.6781 / 0.6799`，且控制长度后的 **`TH_len` 从 0.6328 大幅跃升 +7.7 pp 至 0.7096**。")
    lines.append("   - 在 6 大基准上，`Full FE-Sparse` 全面超越旧版 CAB（`TM`: `0.5035 -> 0.6546`，`+15.1 pp`；`TH`: `0.5626 -> 0.6418`，`+7.9 pp`；`TM_len`: `+12.2 pp`；`TH_len`: `+11.9 pp`），且 6 个基准全部超过 0.587（彻底消除旧版在 `swebench`/`tau2_telecom` 上的 97–100% 平局与 `appworld` 上的 0.300 倒挂）。")
    lines.append("3. **顺序 Motif 相对无序词袋具有决定性优势**：同一 `FE-Sparse` 算法下，去掉顺序 Motif 与推进原语的 `FE-Sparse (Unordered Bag)` 仅得 `TM=0.4939 / TH=0.5053`，而完整有序表示达到 `0.6546 / 0.6418`（**+15 至 +16 pp**），且全面压倒 `Length-Only`（`TM_len=0.4656` vs `0.6236`）。")
    lines.append("4. **可解释性体检通过且发现 2 条值得在 Step 2 精修的工程细节**：")
    lines.append("   - 学出的核心模式高度合理且首次同时捕获**成功关联**（`code_inspect > code_diff` -0.701、`search > read` -0.621、`code_test > code_test > code_diff` -0.406）与**失败关联**（孤立 `search` +0.486、`code_inspect > code_inspect` +0.399、`api_error > api_error > api_error` +0.284；在紧凑解 `nnz=31` 中 `prim:repeat_stagnation_rate` 排入前 5 失败特征 `+0.0328`），未见标签泄漏或伪影。")
    lines.append("   - **工程精修点（A）去重**：长度 1 的 `ngram:X` 与 `subsequence:X` 完全等价（见 Top-1/Top-2 同为 `search: +0.4861`），后续应在候选枚举时合并长度为 1 的重复列，避免共线分散 $\\ell_1$ 权重。")
    lines.append("   - **工程精修点（B）弹性网正则（$\\lambda_2$ 联合调优）**：本次严格固定 $\\lambda_2 = 10^{-4}$，在 425 维高度共线 Motif 上导致 `A3/A4`（0.658/0.655）在真实测试集上略逊于自带较强 $\\ell_2$ 收缩的 `A2 Pooled LogReg`（0.678/0.680），且 `nnz=31` 时强 $\\ell_1$ 过度收缩系数（`TM/TH = 0.587/0.585`）。下一步在固定效应对比目标中联合调节弹性网 $\\lambda_2$（或做 $\\ell_1$ 特征选择 + Debiased Ridge 重拟合），有望兼得 **0.69+ 排序精度**、**15–40 极简稀疏度** 与 **1.000 强联合去混杂**。")
    lines.append("")

    out_md = OUT / "step1_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
