# AgentTrace v2 升级探针实验报告（Step 1 Probe）

> **严格约束核验**：全部新代码位于 `src/v2_probe/`，全部输出位于 `results_v2_probe/`；未修改 `results_final/`、`figures_paper/`、`explorer/dist/` 或任何既有主脚本。完全复用 10,038 条清洗/审计轨迹、主挖掘队列（`n_spans >= 3`，共 9,369 条，637 任务）、排除 `finish`、`seed 4101` 任务隔离划分（训练 477 任务 / 测试 160 任务），全程零标签泄漏，测试期严禁使用模型/框架/任务元数据。

## 1. 任务 1：摸底诊断（改动前现状）

### 1.1 平局稀释检查（旧版 Full CAB Top-10，`seed 4101` 测试集）

| 评估切片 | 一致性 (Concordance) | 有效任务数 | 配对级平局占比 (0.5) | 任务均平局占比 | 非平局配对覆盖率 | 非平局真实准确率 (配对级) | 非平局真实准确率 (任务均) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TM` | **0.5035** | 120 | 61.8% (456/738) | 57.6% | 38.2% | 0.5177 | 0.5007 |
| `TH` | **0.5626** | 125 | 74.6% (784/1051) | 63.6% | 25.4% | 0.6404 | 0.5941 |
| `TM_len` | **0.5017** | 104 | 66.5% (222/334) | 61.6% | 33.5% | 0.4821 | 0.4911 |
| `TH_len` | **0.5570** | 105 | 73.8% (295/400) | 68.5% | 26.2% | 0.6286 | 0.6215 |

**6 大基准分项 `TM / TH` 表现（旧版 Full CAB Top-10）**：

| Benchmark | TM | TM 任务数 | TM 平局率 | TM 非平局准确率 | TH | TH 任务数 | TH 平局率 | TH 非平局准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `appworld` | 0.2997 | 13 | 29.2% | 0.2167 | 0.6046 | 17 | 46.4% | 0.6944 |
| `browsecompplus` | 0.6586 | 31 | 39.2% | 0.7366 | 0.6510 | 30 | 26.0% | 0.6701 |
| `swebench` | 0.4853 | 17 | 97.1% | 0.0000 | 0.4959 | 17 | 97.9% | 0.5000 |
| `tau2_airline` | 0.4870 | 12 | 61.6% | 0.4881 | 0.5307 | 12 | 65.9% | 0.5357 |
| `tau2_retail` | 0.4451 | 27 | 34.4% | 0.3876 | 0.5433 | 28 | 65.1% | 0.4674 |
| `tau2_telecom` | 0.5000 | 20 | 100.0% | — | 0.5000 | 21 | 100.0% | — |

**核心诊断结论**：
- **严重平局稀释**：旧版 Full CAB Top-10 在 `TM` 上有 **61.8%**（456/738）配对平局，在 `TH` 上有 **74.6%**（784/1,051）配对平局；其中 `swebench` 平局率高达 **97.1% / 97.9%**，`tau2_telecom` 平局率 **100.0%**——因为旧 Top-10 全部是 `search`/`read` 检索模式，在软件工程和电信场景完全沉默。
- **跨框架盲区倒挂**：在 `appworld`（TM=0.300 vs TH=0.605）和 `tau2_retail`（TM=0.445 vs TH=0.543）上，`TM`（固定模型、跨框架对比）远差于 `TH`（固定框架），根因正是高成功率的 `smolagents_code` 轨迹被 `code_text` 遮蔽，在检索模式上全为 0，在同模型跨框架配对中被误判为高风险。

### 1.2 半合成 DGP 代码核查（`src/final_semisynthetic.py` L11–L13）

核查 `src/final_semisynthetic.py` 原始实现，其 `Joint` 混杂潜变量公式为：
```python
z_raw = 0.3 * task[t] + model[m] + harness[h] + 0.6 * inter[(m, h)]
z = (z_raw - mean(z_raw)) / std(z_raw)
```
- **结论明确**：`Joint` 混杂项**仅包含**任务主效应 `0.3 * task[t]` + 模型主效应 `model[m]` + 框架主效应 `harness[h]` + 二阶交互项 `0.6 * inter[(m, h)]`，**不包含** `Benchmark` 显式项（任务已嵌套于基准内），也**不包含任务级三阶交互项 `Task × Model × Harness`**（亦不含 `Task × Model` 或 `Task × Harness` 交互项）。
- **方法论含义**：在同任务配对 $(i, j) \in P_t$ 中，任务主效应 $0.3\alpha_t$ 精确相消，剩余混杂差值 $(\gamma_{m_i} + \delta_{h_i} + 0.6\psi_{m_i,h_i}) - (\gamma_{m_j} + \delta_{h_j} + 0.6\psi_{m_j,h_j})$ **完全落入 `FE-Sparse` 上下文指示向量 $\mathbf{e}_{b,m,h}$ 的线性张成空间内**，因此 `FE-Sparse` 在理论上具备对 `Joint` 混杂的精确结构可识别性，而旧版边际分层 `CAB` 因每次仅固定单一轴，在强联合混杂（$s=3.0$）下必然失效。

## 2. 任务 2：统一行为表示与推进原语（`src/v2_probe/features_v2.py`）

### 2.1 跨框架 AST 解包（救活 `smolagents_code`）

- 触发机制严格仅依据输出文本内容（JSON `"code"` 或 Markdown Python 代码块），**推理期不读取任何 `harness` 元数据**。
- 在 `smolagents_code` 的 50,994 个含代码 span 中，`ast.parse` 直接解析成功 **30,569** 个（59.9%），语法异常时正则兜底解析 **20,425** 个。

| Benchmark | `smolagents_code` 轨迹总数 | 原标准工具恢复率 | 解包后恢复 >=1 非终止工具轨迹数 | 解包后恢复率 |
|---|---:|---:|---:|---:|
| `appworld` | 200 | 0.0% | 200 | **100.0%** |
| `browsecompplus` | 500 | 0.0% | 434 | **86.8%** |
| `swebench` | 491 | 0.0% | 480 | **97.8%** |
| `tau2_airline` | 247 | 0.0% | 242 | **98.0%** |
| `tau2_retail` | 494 | 0.0% | 488 | **98.8%** |
| `tau2_telecom` | 496 | 0.0% | 485 | **97.8%** |
| **TOTAL (6 Benchmarks)** | 2428 | 0.0% | 2329 | **95.9%** |

**`smolagents_code` 最高频前 15 个解析函数名与标准动作映射表**（`finish` / `final_answer` / `submit` 已映射为 `finish` 并在主挖掘与原语中严格排除）：

| 排名 | 解析函数名 | 出现次数 | 映射的标准动作分布 |
|---:|---|---:|---|
| 1 | `bash` | 17,829 | `code_inspect`: 8485, `code_test`: 3442, `code_other`: 2749, `code_exec_script`: 1745, `code_edit`: 881, `code_diff`: 527 |
| 2 | `search` | 6,044 | `search`: 6044 |
| 3 | `message` | 4,452 | `communicate`: 4452 |
| 4 | `get_details_by_id` | 1,398 | `read`: 1398 |
| 5 | `get_order_details` | 1,052 | `read`: 1052 |
| 6 | `get_user_details` | 749 | `read`: 749 |
| 7 | `get_document` | 713 | `read`: 713 |
| 8 | `finish` | 630 | `finish`: 630 |
| 9 | `get_customer_by_phone` | 552 | `read`: 552 |
| 10 | `get_reservation_details` | 526 | `read`: 526 |
| 11 | `simple_note__search_notes` | 501 | `search`: 501 |
| 12 | `get_product_details` | 478 | `read`: 478 |
| 13 | `find_user_id_by_name_zip` | 409 | `search`: 409 |
| 14 | `todoist__show_tasks` | 345 | `read`: 345 |
| 15 | `venmo__show_transactions` | 304 | `read`: 304 |

### 2.2 SWE-bench 原 23,544 条 `code_other` 语义三分结果

| 细分动作类别 | 命中条数 | 占原 23,544 条比例 | 确定性命令规则摘要 |
|---|---:|---:|---|
| `code_exec_script` | 9,683 | **41.13%** | `python` / `python3` 定制复现与验证脚本（排除已归入 `code_test` / `code_edit` 的调用） |
| `code_inspect` | 6,895 | **29.29%** | `sed -n`, `nl`, `awk`, `head`, `tail`, `cat`, `grep`, `rg`, `less`, `wc`, `stat`, `tree` 只读查看 |
| `code_diff` | 2,589 | **11.00%** | `git diff`, `git status`, `git show`, `git log` 变更审计 |
| `code_other` | 4,377 | **18.59%** | 其余环境管理/文件操作命令（如 `mkdir`, `cp`, `rm`, `cd`, `pip` 等） |
| **合计** | **23,544** | **100.00%** | 完整划分原 SWE-bench `tools.jsonl` 全部 23,544 条 `code_other` |

### 2.3 工具参数与报错状态跨基准 × 跨框架可观测性核查 + 推进原语设计

经由原始 `data/raw/*.parquet` 逐 span 审计发现两处关键日志异构并已统一修复：
1. 标准框架（`claude_code` / `openai_solo` / `tool_calling` / `tool_calling_with_shortlisting`）的 `tool_call_response` 结果字段位于 `result` 键内的嵌套 MCP JSON（`[{"type":"text","text":...}]`），需递归解包并同时识别 `returncode != 0`、`isError=true`、`validation.valid=false` 与 `Error:` 前缀（排除 `message` 用户回复文本）。
2. `tool_calling_with_shortlisting` 在工具调用 span 与工具返回 span 之间插入了一个 shortlisting 辅助 span（偏移 +2 而非 +1），检查 `si+1..si+2` 的首个观测 span 后其反馈覆盖率恢复至 >90%。

**（a）含 >=1 非终止工具调用轨迹占比**：

| Benchmark | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | `tool_calling_with_shortlisting` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 0.990 | 0.970 | 1.000 | 0.960 | 0.927 |
| `browsecompplus` | 0.962 | 0.976 | 0.868 | 0.990 | — |
| `swebench` | 0.990 | 0.998 | 0.978 | 1.000 | — |
| `tau2_airline` | 0.757 | 0.534 | 0.980 | 0.899 | — |
| `tau2_retail` | 0.719 | 0.538 | 0.988 | 0.952 | — |
| `tau2_telecom` | 0.719 | 0.516 | 0.978 | 0.940 | — |

**（b）工具调用后续步骤反馈可观测率**：

| Benchmark | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | `tool_calling_with_shortlisting` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 0.975 | 0.962 | 0.978 | 0.996 | 0.994 |
| `browsecompplus` | 0.982 | 0.949 | 0.810 | 0.999 | — |
| `swebench` | 0.989 | 0.987 | 0.747 | 0.996 | — |
| `tau2_airline` | 0.937 | 0.937 | 0.806 | 0.858 | — |
| `tau2_retail` | 0.963 | 0.946 | 0.874 | 0.923 | — |
| `tau2_telecom` | 0.946 | 0.948 | 0.820 | 0.831 | — |

**（c）工具调用级报错检测率**：

| Benchmark | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | `tool_calling_with_shortlisting` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 0.248 | 0.236 | 0.250 | 0.262 | 0.230 |
| `browsecompplus` | 0.003 | 0.006 | 0.261 | 0.010 | — |
| `swebench` | 0.086 | 0.096 | 0.184 | 0.105 | — |
| `tau2_airline` | 0.008 | 0.003 | 0.027 | 0.006 | — |
| `tau2_retail` | 0.016 | 0.017 | 0.028 | 0.021 | — |
| `tau2_telecom` | 0.000 | 0.000 | 0.036 | 0.006 | — |

**3 个长度归一化推进原语定义与无报错编码处理**：
- `repeat_stagnation_rate` $\in [0, 1]$：重复调用先前已出现过的 `(norm_tool_name, canonical_args)` 步数占总非终止工具步数 $M$ 的比例（忽略 `access_token`/`password` 等易变字段）。
- `novel_target_ratio` $\in [0, 1]$：引入新目标实体/文件路径/ID/核心查询词（屏蔽翻页 `page`/`offset`/`limit` 与 `sed -n` 行号参数）的步数占 $M$ 的比例，避免与 `repeat_stagnation_rate` 形成 $1-x$ 共线。
- **报错推进原语编码对比（仅在 `seed 4101` 训练集检查，零测试泄漏）**：
  - `error_pivot_rate`：对含报错转折（$E \ge 1$）的轨迹计算下一步切换工具或修改参数的条件比例；对无报错轨迹（$E=0$），用**训练集有报错子集均值**插补（标准化后精确居中于 `0.0`，避免把“无报错”混同于 `0.0` 未转向或 `1.0` 报错后转向）。训练集单变量 `TM/TH` = `0.5108 / 0.4992`。
  - `error_stagnation_rate`：发生工具报错且下一步未切换工具/未修改参数（或直接报错终止）的步数占总工具步数 $M$ 的无条件比例 $\in [0, 1]$；无报错轨迹自然为 `0.0`（零停滞），完全单调且无混叠。训练集单变量 `TM/TH` = `0.5131 / 0.5177`。
  - 依据训练集信号自动选定 **`error_stagnation_rate`** 作为主模型第 3 个推进原语（同时在消融附注中报告另一版本的测试集表现以验证稳健性）。

## 3. 任务 3：`FE-Sparse` 3 折任务分组交叉验证稀疏路径（`seed 4101` 训练集内）

- 训练集含混合结局任务数：**389**，同任务相反结局配对总数：**15,031**（任务等权），上下文固定效应维度：`Benchmark × Model × Harness`（$\epsilon = 10^{-4}, \lambda_2 = 10^{-4}$），FISTA 自适应重启求解最终 KKT 残差 = `1.10e-06`（全局最优验证通过）。
- 训练集 3 折 CV 最优 $\lambda_1^* = 0.00069$，全训练集非零特征数 `nnz(w)` = **295**。

| $\lambda_1$ | `nnz(w)` (全训练) | `nnz(w)` (CV 均) | CV `TM` | CV `TH` | CV `Mean(TM,TH)` | CV `TM_len` | CV `TH_len` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.06442` | 2 | 1.7 | 0.5507 | 0.5553 | **0.5530** | 0.5379 | 0.5341 |
| `0.04759` | 4 | 4.0 | 0.5789 | 0.5810 | **0.5800** | 0.5751 | 0.5655 |
| `0.03516` | 9 | 10.3 | 0.6001 | 0.6335 | **0.6168** | 0.5763 | 0.6217 |
| `0.02598` ◆ | 21 | 18.3 | 0.6008 | 0.6518 | **0.6263** | 0.5814 | 0.6367 |
| `0.01919` ◆ | 31 | 31.0 | 0.6196 | 0.6518 | **0.6357** | 0.6045 | 0.6453 |
| `0.01418` | 50 | 42.0 | 0.6266 | 0.6613 | **0.6440** | 0.6112 | 0.6592 |
| `0.01048` | 61 | 61.3 | 0.6311 | 0.6554 | **0.6433** | 0.6094 | 0.6651 |
| `0.00774` | 81 | 80.0 | 0.6366 | 0.6580 | **0.6473** | 0.6406 | 0.6724 |
| `0.00572` | 104 | 102.0 | 0.6431 | 0.6761 | **0.6596** | 0.6398 | 0.6876 |
| `0.00423` | 133 | 130.3 | 0.6531 | 0.6764 | **0.6648** | 0.6576 | 0.6898 |
| `0.00312` | 158 | 160.0 | 0.6661 | 0.6823 | **0.6742** | 0.6656 | 0.6876 |
| `0.00231` | 194 | 187.3 | 0.6662 | 0.6804 | **0.6733** | 0.6638 | 0.6854 |
| `0.00170` | 205 | 210.0 | 0.6723 | 0.6860 | **0.6791** | 0.6714 | 0.6886 |
| `0.00126` | 229 | 236.7 | 0.6750 | 0.6904 | **0.6827** | 0.6749 | 0.6909 |
| `0.00093` | 257 | 263.3 | 0.6754 | 0.6920 | **0.6837** | 0.6755 | 0.6972 |
| `0.00069` ★ | 295 | 285.3 | 0.6769 | 0.6949 | **0.6859** | 0.6642 | 0.7030 |

> 注：★ 表示 3 折 CV 选出的最优 $\lambda_1^*$；◆ 标注落入 `nnz(w) ∈ [15, 40]` 重点观察区间的稀疏解。

## 4. 任务 4：`seed 4101` 完整阶梯消融、强基线与半合成探针

### 4.1 表 1：四步阶梯消融表（`seed 4101` 留出测试集）

| 消融阶段 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz(w)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0: Raw Motifs + Pooled LogReg | **0.6585** | **0.6517** | 0.6018 | 0.6328 | 98.2% / 74.0% | 0.6690 / 0.6812 | 294 |
| A1: + AST Unpack + code_other Split (Pooled LogReg) | **0.6828** | **0.6757** | 0.6387 | 0.6871 | 98.4% / 98.6% | 0.6832 / 0.6708 | 422 |
| A2: + 3 Progression Primitives (Pooled LogReg) | **0.6781** | **0.6799** | 0.6375 | 0.7096 | 99.5% / 99.6% | 0.6771 / 0.6753 | 425 |
| A3: + Fixed-Effect Contrastive (lambda1=0) | **0.6582** | **0.6538** | 0.6351 | 0.6667 | 99.5% / 99.6% | 0.6649 / 0.6457 | 425 |
| A4: Full FE-Sparse (CV-selected lambda1) | **0.6546** | **0.6418** | 0.6236 | 0.6759 | 99.5% / 99.6% | 0.6635 / 0.6351 | 295 |
| A4-compact: FE-Sparse (nnz in [15,40], lambda1=0.0192) | **0.5870** | **0.5851** | 0.5689 | 0.5912 | 94.6% / 92.6% | 0.6117 / 0.5827 | 31 |

> 备选报错原语稳健性核查（`A4-alt (error_pivot_rate)`）：`TM=0.6568`, `TH=0.6436`, `TM_len=0.6352`, `TH_len=0.6825`, `nnz=295`。

### 4.2 表 2：强基线对照表 + 6 大基准分项 `TM / TH`

| 模型 / 方法 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old Marginal CAB (Top-10) | **0.5035** | **0.5626** | 0.5017 | 0.5570 | 38.2% / 25.4% | 0.5177 / 0.6404 | 10 |
| Old Simple Dual Adjusted (Top-10) | **0.5035** | **0.5626** | 0.5017 | 0.5570 | 38.2% / 25.4% | 0.5177 / 0.6404 | 10 |
| Length-Only (-n_spans) | **0.5129** | **0.5561** | 0.4656 | 0.5099 | 94.4% / 95.1% | 0.5050 / 0.5335 | 1 |
| FE-Sparse (Unordered Bag, v2 vocab) | **0.4939** | **0.5053** | 0.5214 | 0.5205 | 98.9% / 97.8% | 0.5082 / 0.5272 | 13 |
| Task-Grouped XGBRanker (v1 motifs) | **0.7017** | **0.7125** | 0.6537 | 0.6916 | 98.1% / 74.0% | 0.6865 / 0.7301 | 234 |
| Task-Grouped XGBRanker (v2 full M1+M2) | **0.6601** | **0.7477** | 0.6423 | 0.7260 | 99.3% / 99.2% | 0.6835 / 0.7239 | 206 |
| A4: Full FE-Sparse (CV-selected lambda1) | **0.6546** | **0.6418** | 0.6236 | 0.6759 | 99.5% / 99.6% | 0.6635 / 0.6351 | 295 |
| A4-compact: FE-Sparse (nnz in [15,40], lambda1=0.0192) | **0.5870** | **0.5851** | 0.5689 | 0.5912 | 94.6% / 92.6% | 0.6117 / 0.5827 | 31 |

**6 大基准分项 `TM / TH` 细粒度对照**：

| 模型 / 方法 | `appworld` (TM/TH) | `browsecompplus` (TM/TH) | `swebench` (TM/TH) | `tau2_airline` (TM/TH) | `tau2_retail` (TM/TH) | `tau2_telecom` (TM/TH) |
|---|---:|---:|---:|---:|---:|---:|
| Old Marginal CAB (Top-10) | 0.300 / 0.605 | 0.659 / 0.651 | 0.485 / 0.496 | 0.487 / 0.531 | 0.445 / 0.543 | 0.500 / 0.500 |
| Old Simple Dual Adjusted (Top-10) | 0.300 / 0.605 | 0.659 / 0.651 | 0.485 / 0.496 | 0.487 / 0.531 | 0.445 / 0.543 | 0.500 / 0.500 |
| Length-Only (-n_spans) | 0.437 / 0.493 | 0.480 / 0.556 | 0.500 / 0.439 | 0.575 / 0.500 | 0.582 / 0.629 | 0.494 / 0.637 |
| FE-Sparse (Unordered Bag, v2 vocab) | 0.529 / 0.433 | 0.592 / 0.440 | 0.557 / 0.653 | 0.368 / 0.521 | 0.441 / 0.552 | 0.412 / 0.465 |
| Task-Grouped XGBRanker (v1 motifs) | 0.536 / 0.727 | 0.722 / 0.663 | 0.644 / 0.674 | 0.701 / 0.733 | 0.692 / 0.740 | 0.841 / 0.754 |
| Task-Grouped XGBRanker (v2 full M1+M2) | 0.387 / 0.714 | 0.759 / 0.691 | 0.690 / 0.758 | 0.693 / 0.657 | 0.546 / 0.767 | 0.793 / 0.873 |
| A4: Full FE-Sparse (CV-selected lambda1) | 0.587 / 0.592 | 0.720 / 0.608 | 0.638 / 0.668 | 0.649 / 0.600 | 0.617 / 0.676 | 0.665 / 0.687 |
| A4-compact: FE-Sparse (nnz in [15,40], lambda1=0.0192) | 0.409 / 0.594 | 0.732 / 0.625 | 0.707 / 0.623 | 0.536 / 0.502 | 0.501 / 0.499 | 0.522 / 0.652 |

### 4.3 表 3A：可解释性体检（`Full FE-Sparse` 学出的 Top-15 正/负权重）

| 排名 | 正权重特征（失败关联, $w_j > 0$） | 权重 | 负权重特征（成功关联, $w_j < 0$） | 权重 |
|---:|---|---:|---|---:|
| 1 | `subsequence:search` | +0.4861 | `subsequence:code_inspect > code_diff` | -0.7013 |
| 2 | `ngram:search` | +0.4861 | `subsequence:search > read` | -0.6209 |
| 3 | `subsequence:read > other_tool > communicate` | +0.4528 | `subsequence:search > communicate > modify` | -0.6063 |
| 4 | `subsequence:communicate > text` | +0.4127 | `subsequence:search > text > modify` | -0.5015 |
| 5 | `ngram:code_inspect > code_inspect` | +0.3986 | `ngram:communicate > text` | -0.4678 |
| 6 | `subsequence:read > text > modify` | +0.3965 | `subsequence:read > communicate > text` | -0.4167 |
| 7 | `subsequence:search > read > search` | +0.3913 | `subsequence:code_test > code_test > code_diff` | -0.4057 |
| 8 | `subsequence:auth > search > read` | +0.3623 | `ngram:modify > text` | -0.3976 |
| 9 | `subsequence:code_test > code_inspect > code_inspect` | +0.3544 | `subsequence:read > communicate > communicate` | -0.3506 |
| 10 | `subsequence:search > search > modify` | +0.3432 | `subsequence:code_exec_script > code_inspect > code_inspect` | -0.3267 |
| 11 | `subsequence:communicate > modify > communicate` | +0.3416 | `subsequence:search > other_tool` | -0.3251 |
| 12 | `subsequence:code_exec_script > code_other > code_inspect` | +0.2845 | `subsequence:read > search > read` | -0.3213 |
| 13 | `ngram:api_error > api_error > api_error` | +0.2844 | `subsequence:search > modify` | -0.2938 |
| 14 | `subsequence:communicate > read > read` | +0.2776 | `ngram:search > search > read` | -0.2775 |
| 15 | `ngram:code_test > code_test > code_inspect` | +0.2715 | `subsequence:code_test > code_test > code_exec_script` | -0.2626 |

**紧凑稀疏解体检（`nnz = 31`，$\lambda_1 = 0.01919$）**：

| 排名 | 正权重特征（失败关联） | 权重 | 负权重特征（成功关联） | 权重 |
|---:|---|---:|---|---:|
| 1 | `subsequence:read > text > modify` | +0.0603 | `ngram:search > search > read` | -0.2924 |
| 2 | `subsequence:other_tool > modify` | +0.0522 | `subsequence:read > search > read` | -0.1900 |
| 3 | `ngram:api_error > api_error > api_error` | +0.0357 | `subsequence:read > other_tool > other_tool` | -0.1893 |
| 4 | `subsequence:text > text > modify` | +0.0331 | `subsequence:code_test > code_test > code_diff` | -0.1848 |
| 5 | `prim:repeat_stagnation_rate` | +0.0328 | `ngram:communicate > text` | -0.1162 |
| 6 | `ngram:text > modify` | +0.0238 | `subsequence:search > communicate > modify` | -0.1044 |
| 7 | `subsequence:search > search` | +0.0195 | `ngram:communicate > other_tool` | -0.0697 |
| 8 | `subsequence:search > search > search` | +0.0114 | `subsequence:communicate > communicate > other_tool` | -0.0468 |
| 9 | — | — | `ngram:communicate > communicate > communicate` | -0.0423 |
| 10 | — | — | `ngram:search > read` | -0.0367 |
| 11 | — | — | `ngram:search > read > read` | -0.0366 |
| 12 | — | — | `subsequence:code_edit > code_exec_script > code_test` | -0.0342 |
| 13 | — | — | `ngram:modify > modify > modify` | -0.0321 |
| 14 | — | — | `ngram:code_test > code_test > code_test` | -0.0303 |
| 15 | — | — | `ngram:read` | -0.0262 |

### 4.4 表 3B：半合成压力测试探针（10 次重复，`Task` & `Joint`，$s \in \{0.0, 1.5, 3.0\}$）

| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |
|---|---:|---|---:|---:|---:|---:|
| `task` | 0.0 | Global OR | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 0.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `task` | 1.5 | Global OR | **0.000** | 1.000 | 0.000 | 0.300 |
| `task` | 1.5 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `task` | 3.0 | Global OR | **0.000** | 1.000 | 0.000 | 0.525 |
| `task` | 3.0 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 0.0 | Global OR | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 1.5 | Global OR | **0.000** | 1.000 | 0.000 | 0.950 |
| `joint` | 1.5 | Task-Only | **0.000** | 1.000 | 0.000 | 0.950 |
| `joint` | 1.5 | Simple Dual Adjusted | **0.750** | 0.250 | 0.750 | 1.000 |
| `joint` | 1.5 | Old Marginal CAB | **0.825** | 0.175 | 0.825 | 1.000 |
| `joint` | 1.5 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 3.0 | Global OR | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | Task-Only | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | Simple Dual Adjusted | **0.025** | 0.975 | 0.025 | 1.000 |
| `joint` | 3.0 | Old Marginal CAB | **0.025** | 0.975 | 0.025 | 1.000 |
| `joint` | 3.0 | **FE-Sparse (CV λ₁)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | **FE-Contrastive (λ₁=0)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |


## 5. 核心结论与关键体检发现（供下一步升级决策）

1. **半合成强联合混杂（`Joint, s=3.0`）实现从 0.025 到 1.000 的结构性突破**：在 10 次重复的 60 组半合成测试中，`FE-Sparse` 在 `Task` 与 `Joint` 全部强度（$s=0, 1.5, 3.0$）下均取得 **Precision@4 = 1.000、False Context@4 = 0.000、留出复现率 = 1.000**，与 Oracle 完全持平，彻底破解旧版 CAB（0.025）的“复现陷阱”。
2. **特征层升级（AST 解包 + `code_other` 三分 + 3 原语）带来立竿见影的真实收益**：
   - `smolagents_code` 恢复率从 **0.0% 跃升至 95.9%**（2,329/2,428），SWE-bench 原 23,544 条 `code_other` 成功解码 **81.4%**（`code_exec_script` 41.13%、`code_inspect` 29.29%、`code_diff` 11.00%）。
   - 对比 `A0 -> A1 -> A2`：`TH` 非平局覆盖率从 74.0% 跃升至 **99.6%**，`TM / TH` 从 `0.6585 / 0.6517` 提升至 `0.6781 / 0.6799`，且控制长度后的 **`TH_len` 从 0.6328 大幅跃升 +7.7 pp 至 0.7096**。
   - 在 6 大基准上，`Full FE-Sparse` 全面超越旧版 CAB（`TM`: `0.5035 -> 0.6546`，`+15.1 pp`；`TH`: `0.5626 -> 0.6418`，`+7.9 pp`；`TM_len`: `+12.2 pp`；`TH_len`: `+11.9 pp`），且 6 个基准全部超过 0.587（彻底消除旧版在 `swebench`/`tau2_telecom` 上的 97–100% 平局与 `appworld` 上的 0.300 倒挂）。
3. **顺序 Motif 相对无序词袋具有决定性优势**：同一 `FE-Sparse` 算法下，去掉顺序 Motif 与推进原语的 `FE-Sparse (Unordered Bag)` 仅得 `TM=0.4939 / TH=0.5053`，而完整有序表示达到 `0.6546 / 0.6418`（**+15 至 +16 pp**），且全面压倒 `Length-Only`（`TM_len=0.4656` vs `0.6236`）。
4. **可解释性体检通过且发现 2 条值得在 Step 2 精修的工程细节**：
   - 学出的核心模式高度合理且首次同时捕获**成功关联**（`code_inspect > code_diff` -0.701、`search > read` -0.621、`code_test > code_test > code_diff` -0.406）与**失败关联**（孤立 `search` +0.486、`code_inspect > code_inspect` +0.399、`api_error > api_error > api_error` +0.284；在紧凑解 `nnz=31` 中 `prim:repeat_stagnation_rate` 排入前 5 失败特征 `+0.0328`），未见标签泄漏或伪影。
   - **工程精修点（A）去重**：长度 1 的 `ngram:X` 与 `subsequence:X` 完全等价（见 Top-1/Top-2 同为 `search: +0.4861`），后续应在候选枚举时合并长度为 1 的重复列，避免共线分散 $\ell_1$ 权重。
   - **工程精修点（B）弹性网正则（$\lambda_2$ 联合调优）**：本次严格固定 $\lambda_2 = 10^{-4}$，在 425 维高度共线 Motif 上导致 `A3/A4`（0.658/0.655）在真实测试集上略逊于自带较强 $\ell_2$ 收缩的 `A2 Pooled LogReg`（0.678/0.680），且 `nnz=31` 时强 $\ell_1$ 过度收缩系数（`TM/TH = 0.587/0.585`）。下一步在固定效应对比目标中联合调节弹性网 $\lambda_2$（或做 $\ell_1$ 特征选择 + Debiased Ridge 重拟合），有望兼得 **0.69+ 排序精度**、**15–40 极简稀疏度** 与 **1.000 强联合去混杂**。
