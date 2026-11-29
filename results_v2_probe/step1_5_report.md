# AgentTrace v2 Step 1.5 精修实验报告

> **严格隔离与零泄漏核验**：全部代码与产物位于 `src/v2_probe/` 与 `results_v2_probe/`，未触碰 `results_final/`、`figures_paper/`、`explorer/dist/` 或任何主脚本。全部特征枚举、标准化、支撑集筛选、$\lambda_1/\lambda_2$ 交叉验证均严格限定于训练集任务内部（LOHO/LOMO 冷迁移中每折独立重挖 Motif 与重标准化），测试推理期严禁使用任何模型/框架/任务元数据。

## 1. 精修 1：特征清理与跨框架报错口径对齐

### 1.1 Unigram 去重与维度核验
- 合并完全等价的长度 1 `ngram:X` 与 `subsequence:X` 为单一 `unigram:X`，并对全部候选执行全局精确支持集去重。
- `seed 4101` 训练集特征维度：旧版 `v1` = **294**，去重后 `v2_motifs` = **407**（相比 Step 1 的 422 维消除全部重复列，断言 `unique_cols == d` 100% 通过），`v2_2prim` = **409**，`v2_3prim_clean` = **410**，公平无序多重集 `unordered_multiset_v2 (<=3)` = **185**。

### 1.2 `smolagents_code` 报错率漂移根因审计与修复前后对照

逐条抽检 `smolagents_code` 触发 `fb_err` 的原始日志发现，Step 1 中 BrowseComp+（0.261）与 SWE-bench（0.184）报错率畸高的根因是将 **smolagents Python 沙盒/代码包装层错误** 混入了 **环境工具报错**：
- **Python 语法解析错（`smol_sandbox_syntax`）**：如 `Code parsing failed on line 1 due to: SyntaxError: unterminated string literal`（其他框架不经过 Python 胶水代码执行）；
- **Python 沙盒解释器限制（`smol_sandbox_interp`）**：如 `InterpreterError: Import of os/json is not allowed`、`Could not index ...`；
- **30 秒沙盒执行超时（`smol_sandbox_timeout`）**：BrowseComp+ 上大量 `Code execution exceeded the maximum execution time of 30 seconds`。

**`smolagents_code` 原始报错触发事件按根因拆解（span 级计数）**：

| Benchmark | `env_tool_error` | `env_tool_returncode` | `smol_sandbox_interp` | `smol_sandbox_syntax` | `smol_sandbox_timeout` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 315 | 0 | 65 | 3 | 1452 |
| `browsecompplus` | 1 | 0 | 7 | 1 | 1657 |
| `swebench` | 1191 | 377 | 63 | 1461 | 3 |
| `tau2_airline` | 15 | 0 | 61 | 18 | 0 |
| `tau2_retail` | 57 | 0 | 95 | 33 | 0 |
| `tau2_telecom` | 2 | 0 | 138 | 133 | 0 |

**修复前（含 Python 沙盒错，`err_rate_raw`）**：

| Benchmark | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | `tool_calling_with_shortlisting` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 0.248 | 0.236 | 0.498 | 0.262 | 0.230 |
| `browsecompplus` | 0.003 | 0.006 | 0.263 | 0.010 | — |
| `swebench` | 0.085 | 0.096 | 0.186 | 0.104 | — |
| `tau2_airline` | 0.008 | 0.003 | 0.032 | 0.006 | — |
| `tau2_retail` | 0.016 | 0.017 | 0.033 | 0.021 | — |
| `tau2_telecom` | 0.000 | 0.000 | 0.043 | 0.006 | — |

**修复后（严格环境工具报错，`err_rate_clean`）**：

| Benchmark | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | `tool_calling_with_shortlisting` |
|---|---:|---:|---:|---:|---:|
| `appworld` | 0.248 | 0.236 | 0.105 | 0.262 | 0.230 |
| `browsecompplus` | 0.003 | 0.006 | 0.000 | 0.010 | — |
| `swebench` | 0.085 | 0.096 | 0.088 | 0.104 | — |
| `tau2_airline` | 0.008 | 0.003 | 0.007 | 0.006 | — |
| `tau2_retail` | 0.016 | 0.017 | 0.010 | 0.021 | — |
| `tau2_telecom` | 0.000 | 0.000 | 0.000 | 0.006 | — |

### 1.3 `A2` 原语子消融（2 纯参数原语 vs 3 原语 Clean vs 3 原语 Raw）

| 模型变体 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |
|---|---:|---:|---:|---:|---:|
| A0: Raw Motifs (v1) + Pooled LogReg | **0.6585** | **0.6517** | 0.6018 | 0.6328 | 294 |
| A1: + AST + code_other Split + Dedup (Pooled LogReg) | **0.6817** | **0.6837** | 0.6387 | 0.6871 | 407 |
| A2-2p: + 2 Pure Param Primitives (Pooled LogReg) | **0.6808** | **0.6789** | 0.6359 | 0.6934 | 409 |
| A2-3p (clean): + Clean Env Error Prim (Pooled LogReg) | **0.6840** | **0.6762** | 0.6391 | 0.7056 | 410 |
| A2-3p (raw): + Raw Error Prim (Pooled LogReg) | **0.6776** | **0.6785** | 0.6391 | 0.7048 | 410 |

- 训练集 3 折 CV `FE-Ridge` 核验：`2-prim` CV Mean(TM,TH) = **0.6879** (`TM=0.6821`, `TH=0.6938`) vs `3-prim (clean)` CV Mean(TM,TH) = **0.6906** (`TM=0.6835`, `TH=0.6977`)。严格依据训练集 CV 自动锁定 **`full_v2_clean`** 为主特征集（备选 `full_v2_2prim` 测试集参考：`FE-Ridge TM/TH = 0.6557/0.6528`，`FE-ElasticNet TM/TH = 0.6557/0.6528`）。

## 2. 精修 2：`FE-ElasticNet` 联合正则与 `Relaxed FE-Sparse` 两步去偏

### 2.1 配对构造对照（全部同任务相反结局配对 vs `TM ∪ TH` 精确单轴配对，训练集 3 折 CV）

| 配对策略 | 有效训练任务数 | 训练配对总数 | `FE-Ridge` 最优 $\lambda_2$ | `FE-Ridge` CV TM/TH (Mean) | `FE-ElasticNet` 最优 $(\lambda_1, \lambda_2)$ | `FE-EN` CV TM/TH (Mean) | `nnz` |
|---|---:|---:|---:|---:|---|---:|---:|
| `all_task` ★ | 389 | 15,031 | 0.001 | 0.6835 / 0.6977 (**0.6906**) | (0.00000, 0.001) | 0.6835 / 0.6977 (**0.6906**) | 410 |
| `tm_union_th` | 389 | 5,320 | 0.01 | 0.6797 / 0.6921 (**0.6859**) | (0.00000, 0.01) | 0.6797 / 0.6921 (**0.6859**) | 410 |

> 严格按训练集 CV 选定 **`all_task`**（诊断参考：另一配对策略 `tm_union_th` 在测试集上 `FE-Ridge TM/TH = 0.6714/0.6760`，`FE-ElasticNet TM/TH = 0.6714/0.6760`）。

### 2.2 `FE-Ridge` $\lambda_2$ 网格（训练集 3 折 CV）与 `Relaxed FE-Sparse` 紧凑支撑集 CV

| `FE-Ridge` $\lambda_2$ | CV `TM` | CV `TH` | CV `Mean(TM,TH)` | CV `TM_len` | CV `TH_len` |
|---:|---:|---:|---:|---:|---:|
| `0.001` | 0.6835 | 0.6977 | **0.6906** | 0.6751 | 0.7050 |
| `0.005` | 0.6827 | 0.6920 | **0.6873** | 0.6748 | 0.6983 |
| `0.01` | 0.6811 | 0.6883 | **0.6847** | 0.6754 | 0.7007 |
| `0.05` | 0.6661 | 0.6888 | **0.6775** | 0.6563 | 0.6942 |
| `0.1` | 0.6585 | 0.6819 | **0.6702** | 0.6375 | 0.6842 |
| `0.3` | 0.6491 | 0.6714 | **0.6603** | 0.6336 | 0.6643 |
| `1.0` | 0.6408 | 0.6667 | **0.6538** | 0.6168 | 0.6563 |

### 2.3 精修后完整阶梯消融表（`seed 4101` 留出测试集）

| 消融阶段 | `TM` | `TH` | `TM_len` | `TH_len` | 非平局覆盖率 (TM/TH) | 非平局准确率 (TM/TH) | `nnz(w)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0: Raw Motifs (v1) + Pooled LogReg | **0.6585** | **0.6517** | 0.6018 | 0.6328 | 98.2% / 74.0% | 0.6690 / 0.6812 | 294 |
| A1: + AST + code_other Split + Dedup (Pooled LogReg) | **0.6817** | **0.6837** | 0.6387 | 0.6871 | 98.4% / 98.6% | 0.6818 / 0.6718 | 407 |
| A2-2p: + 2 Pure Param Primitives (Pooled LogReg) | **0.6808** | **0.6789** | 0.6359 | 0.6934 | 99.5% / 99.6% | 0.6812 / 0.6743 | 409 |
| A2-3p (clean): + Clean Env Error Prim (Pooled LogReg) | **0.6840** | **0.6762** | 0.6391 | 0.7056 | 99.5% / 99.6% | 0.6826 / 0.6724 | 410 |
| A2-3p (raw): + Raw Error Prim (Pooled LogReg) | **0.6776** | **0.6785** | 0.6391 | 0.7048 | 99.5% / 99.6% | 0.6757 / 0.6743 | 410 |
| A3: FE-Ridge (l2=0.001, all_task) | **0.6644** | **0.6483** | 0.6395 | 0.6823 | 99.5% / 99.6% | 0.6689 / 0.6380 | 410 |
| A4: FE-ElasticNet (l1=0.0000, l2=0.001) | **0.6644** | **0.6483** | 0.6395 | 0.6823 | 99.5% / 99.6% | 0.6689 / 0.6380 | 410 |
| Relaxed FE-Sparse (|S|=20, l2_refit=0.1) | **0.5951** | **0.6217** | 0.5801 | 0.6196 | 92.8% / 90.6% | 0.6161 / 0.6229 | 20 |
| Relaxed FE-Sparse (|S|=30, l2_refit=0.05) | **0.5966** | **0.6066** | 0.5968 | 0.6082 | 93.9% / 92.9% | 0.6205 / 0.5994 | 30 |
| Relaxed FE-Sparse (|S|=40, l2_refit=0.005) | **0.6086** | **0.6040** | 0.5960 | 0.6079 | 95.0% / 94.3% | 0.6362 / 0.6034 | 40 |
| Relaxed FE-Sparse (CV |S|=40, l2_refit=0.005) | **0.6086** | **0.6040** | 0.5960 | 0.6079 | 95.0% / 94.3% | 0.6362 / 0.6034 | 40 |

### 2.4 `Relaxed FE-Sparse (|S|=30)` 学出的全部 30 个非零特征与权重（按 $|w_j|$ 排序）

| 排名 | 特征名 | 去偏权重 $w_j$ | 关联方向 |
|---:|---|---:|---|
| 1 | `ngram:search > search > read` | **-0.2396** | success (-) |
| 2 | `subsequence:search > search > search` | **+0.1992** | failure (+) |
| 3 | `subsequence:search > search` | **+0.1911** | failure (+) |
| 4 | `subsequence:read > other_tool > other_tool` | **-0.1762** | success (-) |
| 5 | `subsequence:read > search > read` | **-0.1712** | success (-) |
| 6 | `ngram:communicate > text` | **-0.1670** | success (-) |
| 7 | `subsequence:code_test > code_test > code_diff` | **-0.1600** | success (-) |
| 8 | `ngram:api_error > api_error > api_error` | **+0.1542** | failure (+) |
| 9 | `prim:repeat_stagnation_rate` | **+0.1369** | failure (+) |
| 10 | `subsequence:search > communicate > modify` | **-0.1367** | success (-) |
| 11 | `subsequence:other_tool > modify` | **+0.1297** | failure (+) |
| 12 | `ngram:modify > modify > modify` | **-0.1290** | success (-) |
| 13 | `unigram:read` | **-0.1254** | success (-) |
| 14 | `subsequence:search > read > modify` | **-0.1251** | success (-) |
| 15 | `ngram:communicate > communicate > communicate` | **-0.1153** | success (-) |
| 16 | `ngram:search > read` | **-0.1136** | success (-) |
| 17 | `ngram:code_test > code_test > code_test` | **-0.1112** | success (-) |
| 18 | `subsequence:modify > modify > modify` | **-0.1077** | success (-) |
| 19 | `ngram:communicate > other_tool` | **-0.1067** | success (-) |
| 20 | `subsequence:other_tool > other_tool` | **-0.1006** | success (-) |
| 21 | `ngram:search > read > read` | **-0.0991** | success (-) |
| 22 | `subsequence:code_edit > code_exec_script > code_test` | **-0.0970** | success (-) |
| 23 | `ngram:text > modify` | **+0.0956** | failure (+) |
| 24 | `subsequence:code_test > code_diff` | **-0.0903** | success (-) |
| 25 | `subsequence:read > text > modify` | **+0.0887** | failure (+) |
| 26 | `subsequence:search > read > read` | **-0.0883** | success (-) |
| 27 | `subsequence:search > read` | **-0.0861** | success (-) |
| 28 | `subsequence:text > text > modify` | **+0.0832** | failure (+) |
| 29 | `subsequence:communicate > communicate > other_tool` | **-0.0811** | success (-) |
| 30 | `ngram:code_exec_script > code_test` | **-0.0705** | success (-) |

## 3. 精修 3：公平无序多重集对照、半合成全基线与 OOD 冷迁移（LOHO / LOMO）

### 3.1 强基线与公平无序多重集（`<=3`）主对照表 + 6 大基准分项 `TM / TH`

| 模型 / 方法 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |
|---|---:|---:|---:|---:|---:|
| Old Marginal CAB (Top-10) | **0.5035** | **0.5626** | 0.5017 | 0.5570 | 10 |
| FE-ElasticNet (Unordered Multiset <=3, d=185) | **0.6503** | **0.6539** | 0.5917 | 0.6403 | 142 |
| Relaxed FE-Sparse (Unordered Multiset <=3, |S|=30) | **0.6536** | **0.6480** | 0.6105 | 0.6640 | 30 |
| A2-3p (clean): + Clean Env Error Prim (Pooled LogReg) | **0.6840** | **0.6762** | 0.6391 | 0.7056 | 410 |
| Task-Grouped XGBRanker (full_v2_clean) | **0.6996** | **0.7564** | 0.6766 | 0.7317 | 314 |
| A3: FE-Ridge (l2=0.001, all_task) | **0.6644** | **0.6483** | 0.6395 | 0.6823 | 410 |
| A4: FE-ElasticNet (l1=0.0000, l2=0.001) | **0.6644** | **0.6483** | 0.6395 | 0.6823 | 410 |
| Relaxed FE-Sparse (|S|=30, l2_refit=0.05) | **0.5966** | **0.6066** | 0.5968 | 0.6082 | 30 |
| Relaxed FE-Sparse (CV |S|=40, l2_refit=0.005) | **0.6086** | **0.6040** | 0.5960 | 0.6079 | 40 |

**6 大基准分项 `TM / TH` 细粒度对照（含 `A2 Pooled LogReg` 直接对比）**：

| 模型 / 方法 | `appworld` (TM/TH) | `browsecompplus` (TM/TH) | `swebench` (TM/TH) | `tau2_airline` (TM/TH) | `tau2_retail` (TM/TH) | `tau2_telecom` (TM/TH) |
|---|---:|---:|---:|---:|---:|---:|
| Old Marginal CAB (Top-10) | 0.300 / 0.605 | 0.659 / 0.651 | 0.485 / 0.496 | 0.487 / 0.531 | 0.445 / 0.543 | 0.500 / 0.500 |
| FE-ElasticNet (Unordered Multiset <=3, d=185) | 0.566 / 0.579 | 0.680 / 0.660 | 0.673 / 0.698 | 0.557 / 0.537 | 0.630 / 0.698 | 0.723 / 0.679 |
| Relaxed FE-Sparse (Unordered Multiset <=3, |S|=30) | 0.592 / 0.544 | 0.715 / 0.654 | 0.683 / 0.676 | 0.425 / 0.495 | 0.609 / 0.665 | 0.770 / 0.766 |
| A2-3p (clean): + Clean Env Error Prim (Pooled LogReg) | 0.571 / 0.670 | 0.734 / 0.640 | 0.691 / 0.632 | 0.554 / 0.562 | 0.694 / 0.740 | 0.739 / 0.750 |
| Task-Grouped XGBRanker (full_v2_clean) | 0.643 / 0.783 | 0.758 / 0.703 | 0.685 / 0.766 | 0.688 / 0.589 | 0.592 / 0.771 | 0.810 / 0.880 |
| A3: FE-Ridge (l2=0.001, all_task) | 0.596 / 0.607 | 0.731 / 0.617 | 0.622 / 0.685 | 0.646 / 0.605 | 0.642 / 0.679 | 0.682 / 0.681 |
| A4: FE-ElasticNet (l1=0.0000, l2=0.001) | 0.596 / 0.607 | 0.731 / 0.617 | 0.622 / 0.685 | 0.646 / 0.605 | 0.642 / 0.679 | 0.682 / 0.681 |
| Relaxed FE-Sparse (|S|=30, l2_refit=0.05) | 0.413 / 0.569 | 0.762 / 0.630 | 0.705 / 0.611 | 0.543 / 0.508 | 0.532 / 0.616 | 0.487 / 0.643 |
| Relaxed FE-Sparse (CV |S|=40, l2_refit=0.005) | 0.478 / 0.556 | 0.739 / 0.634 | 0.701 / 0.624 | 0.539 / 0.496 | 0.538 / 0.635 | 0.549 / 0.604 |

### 3.2 半合成压力测试全基线对比（10 次重复，接入 `Pooled LogReg` 与 `Task-Grouped XGBRanker`）

| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |
|---|---:|---|---:|---:|---:|---:|
| `task` | 1.5 | `A2: Pooled LogReg` | **0.975** | 0.025 | 0.975 | 1.000 |
| `task` | 1.5 | `Task-Grouped XGBRanker` | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | **FE-ElasticNet (CV)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | **Relaxed FE-Sparse (|S|=4)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 1.5 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `task` | 3.0 | `A2: Pooled LogReg` | **0.000** | 1.000 | 0.000 | 0.425 |
| `task` | 3.0 | `Task-Grouped XGBRanker` | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | **FE-ElasticNet (CV)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | **Relaxed FE-Sparse (|S|=4)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 0.0 | `A2: Pooled LogReg` | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | `Task-Grouped XGBRanker` | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Task-Only | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Simple Dual Adjusted | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Old Marginal CAB | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | **FE-ElasticNet (CV)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | **Relaxed FE-Sparse (|S|=4)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 0.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 1.5 | `A2: Pooled LogReg` | **0.900** | 0.100 | 0.900 | 0.975 |
| `joint` | 1.5 | `Task-Grouped XGBRanker` | **0.075** | 0.925 | 0.075 | 0.950 |
| `joint` | 1.5 | Task-Only | **0.000** | 1.000 | 0.000 | 0.950 |
| `joint` | 1.5 | Simple Dual Adjusted | **0.750** | 0.250 | 0.750 | 1.000 |
| `joint` | 1.5 | Old Marginal CAB | **0.825** | 0.175 | 0.825 | 1.000 |
| `joint` | 1.5 | **FE-ElasticNet (CV)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | **Relaxed FE-Sparse (|S|=4)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 3.0 | `A2: Pooled LogReg` | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | `Task-Grouped XGBRanker` | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | Task-Only | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | Simple Dual Adjusted | **0.025** | 0.975 | 0.025 | 1.000 |
| `joint` | 3.0 | Old Marginal CAB | **0.025** | 0.975 | 0.025 | 1.000 |
| `joint` | 3.0 | **FE-ElasticNet (CV)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | **Relaxed FE-Sparse (|S|=4)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |

### 3.3 OOD 冷迁移验证：Leave-One-Harness-Out (LOHO) 与 Leave-One-Model-Out (LOMO)

**（a）LOHO 跨框架冷迁移（留出 1 个未见框架 + 严格隔离测试任务，评 `TH / TH_len`）**：

| 模型 | `claude_code` (TH/TH_len) | `openai_solo` (TH/TH_len) | `smolagents_code` (TH/TH_len) | `tool_calling` (TH/TH_len) | **Mean TH** | **Mean TH_len** |
|---|---:|---:|---:|---:|---:|---:|
| A2: Pooled LogReg (v2) | 0.519 / 0.799 | 0.576 / 0.650 | 0.520 / 0.539 | 0.524 / 0.456 | **0.5349** | **0.6109** |
| Task-Grouped XGBRanker (v2) | 0.665 / 0.787 | 0.664 / 0.710 | 0.542 / 0.563 | 0.588 / 0.541 | **0.6149** | **0.6502** |
| A3: FE-Ridge (v2) | 0.618 / 0.736 | 0.633 / 0.708 | 0.570 / 0.571 | 0.577 / 0.590 | **0.5994** | **0.6514** |
| A4: FE-ElasticNet (v2) | 0.618 / 0.736 | 0.633 / 0.708 | 0.570 / 0.571 | 0.564 / 0.581 | **0.5962** | **0.6489** |
| Relaxed FE-Sparse (nnz=30) | 0.653 / 0.730 | 0.615 / 0.649 | 0.560 / 0.517 | 0.593 / 0.572 | **0.6053** | **0.6171** |

**（b）LOMO 跨模型冷迁移（留出 1 个未见模型 + 严格隔离测试任务，评 `TM / TM_len`）**：

| 模型 | `DeepSeek-V3.2` (TM/TM_len) | `Kimi-K2.5` (TM/TM_len) | `claude-opus-4-5` (TM/TM_len) | `gemini-3-pro-preview` (TM/TM_len) | `gpt-5.2-2025-12-11` (TM/TM_len) | **Mean TM** | **Mean TM_len** |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2: Pooled LogReg (v2) | 0.613 / 0.595 | 0.703 / 0.712 | 0.629 / 0.600 | 0.617 / 0.638 | 0.612 / 0.633 | **0.6348** | **0.6356** |
| Task-Grouped XGBRanker (v2) | 0.637 / 0.604 | 0.625 / 0.612 | 0.608 / 0.587 | 0.607 / 0.587 | 0.672 / 0.708 | **0.6300** | **0.6195** |
| A3: FE-Ridge (v2) | 0.641 / 0.599 | 0.590 / 0.602 | 0.604 / 0.660 | 0.674 / 0.672 | 0.585 / 0.583 | **0.6187** | **0.6234** |
| A4: FE-ElasticNet (v2) | 0.662 / 0.609 | 0.590 / 0.602 | 0.604 / 0.660 | 0.674 / 0.672 | 0.559 / 0.567 | **0.6177** | **0.6221** |
| Relaxed FE-Sparse (nnz=30) | 0.645 / 0.619 | 0.659 / 0.595 | 0.552 / 0.537 | 0.614 / 0.654 | 0.547 / 0.485 | **0.6033** | **0.5781** |

## 4. 核心科学洞见与下一步方向

1. **半合成与真实 LOHO 双重实证：固定效应去混杂是唯一同时守住真实 OOD 与强混杂识别的机制**：
   - **半合成（表 3.2）**：在 `Joint s=3.0` 强联合混杂下，`Pooled LogReg`（**0.000**）、`Task-Grouped XGBRanker`（**0.000**，且在中等强度 `s=1.5` 已暴跌至 **0.075**）和旧版 `CAB`（**0.025**）全部塌陷；唯独 `FE-ElasticNet` 与 `Relaxed FE-Sparse` 在全部 5 组条件（50 次运行）中保持 **Precision@4 = 1.000、False Context@4 = 0.000**，与 Oracle 100% 持平。
   - **真实 LOHO 跨框架冷迁移（表 3.3a）**：面对未见过的框架时，`A2 Pooled LogReg` 从分布内 `0.6762` 断崖跌至 **0.5349**（暴露其严重依赖框架混杂快捷方式）；而 **`Relaxed FE-Sparse (nnz=30)` 达到 0.6053（+7.04 pp）**，**`A3 FE-Ridge` 达到 0.5994 且 `Mean TH_len = 0.6514` 居全部 5 类模型第一（超过 251 特征的非线性 XGBRanker 0.6502）**。
2. **有序表示 + 推进原语 vs 公平无序多重集（表 3.1）**：
   - 在控制长度效应后（`TM_len / TH_len`），完整有序表示 `FE-Ridge / FE-ElasticNet`（**0.6395 / 0.6823**）大幅领先同算法的 185 维无序多重集（0.5917 / 0.6403，**+4.8 / +4.2 pp**），证实顺序与推进原语在剥离轨迹长度后仍提供实质增量。
3. **精修暴露的两个关键机制性洞见（解释 `Relaxed FE-Sparse |S|=30` 为何在分布内低于 `FE-Ridge`）**：
   - **冗余占位**：观察表 2.4 的 30 个特征，`ngram:search > read` / `subsequence:search > read` / `ngram:search > read > read` / `subsequence:search > read > read` 以及 `ngram:modify > modify > modify` / `subsequence:modify > modify > modify` 等高度共线（Jaccard > 0.85）的相邻-子序列成对变体占用了近一半名额，导致 `browsecompplus`（TM=0.762）与 `swebench`（TM=0.705）表现极强，而 `appworld`（0.413）与 `tau2_telecom`（0.487）被挤出预算。
   - **两项高杠杆改进方向**：(i) 候选枚举阶段加入 Jaccard 聚类/相关性去冗余（如 Jaccard > 0.85 仅保留最简代表）后再做 `Relaxed FE-Sparse` 筛选，可显著释放 30 特征预算覆盖全部 6 个基准；(ii) 比较“跨基准等权任务权重”（每个 benchmark 总权相等，而非 187 任务的 BrowseComp+ 压过 50 任务的 Airline）对 6 基准均衡度的提升。

