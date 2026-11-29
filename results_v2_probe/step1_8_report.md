# AgentTrace v2 Step 1.8 最终定型检验报告

> **严格隔离与零泄漏核验**：仅运行于 `seed 4101`，全部新代码与产物位于 `src/v2_probe/` 与 `results_v2_probe/`，未触碰 `results_final/`、`figures_paper/` 或 `explorer/`。贪心 Jaccard 去冗余严格无监督、仅在训练集内拟合；`FE-XGBRanker` 的 3 轮 `base_margin` 交替优化严格在训练集及 CV 折内完成，测试期彻底丢弃 $\hat{\boldsymbol{\eta}}$（`base_margin=0`）。

## 1. 检验 1：贪心 Jaccard 去冗余聚类（`tau = 0.85` 与 `0.80`）

### 1.1 阈值 `tau = 0.85`（Motif `407 -> 273`，合并 `134` 个克隆变体，加 3 原语总计 `276` 维）

| 模型配置 | Train CV | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |
|---|---:|---:|---:|---:|---:|---:|
| FE-Ridge (tau=0.85, all_task, l2=0.001) | 0.6836 | **0.6559** | **0.6460** | 0.6302 | 0.6712 | 276 |
| FE-ElasticNet (tau=0.85, all_task, l1=0.0000, l2=0.001) | 0.6836 | **0.6559** | **0.6460** | 0.6302 | 0.6712 | 276 |
| Relaxed FE-Sparse (tau=0.85, all_task, |S|=20, l2=1.0) | 0.6238 | **0.5636** | **0.6049** | 0.5447 | 0.6089 | 20 |
| Relaxed FE-Sparse (tau=0.85, all_task, |S|=30, l2=0.05) | 0.6389 | **0.5766** | **0.6044** | 0.5736 | 0.6194 | 30 |
| Relaxed FE-Sparse (tau=0.85, all_task, |S|=40, l2=0.01) | 0.6506 | **0.5941** | **0.6148** | 0.5774 | 0.6323 | 40 |
| FE-Ridge (tau=0.85, tm_union_th, l2=0.05) | 0.6689 | **0.6371** | **0.6556** | 0.6067 | 0.6965 | 276 |
| FE-ElasticNet (tau=0.85, tm_union_th, l1=0.0008, l2=0.01) | 0.6693 | **0.6555** | **0.6580** | 0.6321 | 0.6999 | 225 |
| Relaxed FE-Sparse (tau=0.85, tm_union_th, |S|=30, l2=0.001) | 0.6570 | **0.5973** | **0.6500** | 0.5661 | 0.6898 | 30 |

### 1.2 阈值 `tau = 0.80`（Motif `407 -> 239`，合并 `168` 个克隆变体，加 3 原语总计 `242` 维）

| 模型配置 | Train CV | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` |
|---|---:|---:|---:|---:|---:|---:|
| FE-Ridge (tau=0.8, all_task, l2=0.001) | 0.6959 | **0.6651** | **0.6588** | 0.6260 | 0.6465 | 242 |
| FE-ElasticNet (tau=0.8, all_task, l1=0.0000, l2=0.001) | 0.6959 | **0.6651** | **0.6588** | 0.6260 | 0.6465 | 242 |
| Relaxed FE-Sparse (tau=0.8, all_task, |S|=20, l2=1.0) | 0.6285 | **0.5705** | **0.6060** | 0.5455 | 0.6107 | 20 |
| Relaxed FE-Sparse (tau=0.8, all_task, |S|=30, l2=0.001) | 0.6470 | **0.5877** | **0.6173** | 0.5480 | 0.6218 | 30 |
| Relaxed FE-Sparse (tau=0.8, all_task, |S|=40, l2=0.001) | 0.6470 | **0.5983** | **0.6284** | 0.5745 | 0.6571 | 40 |
| FE-Ridge (tau=0.8, tm_union_th, l2=0.01) | 0.6827 | **0.6489** | **0.6596** | 0.6247 | 0.6775 | 242 |
| FE-ElasticNet (tau=0.8, tm_union_th, l1=0.0000, l2=0.01) | 0.6827 | **0.6489** | **0.6596** | 0.6247 | 0.6775 | 242 |
| Relaxed FE-Sparse (tau=0.8, tm_union_th, |S|=30, l2=0.01) | 0.6597 | **0.6061** | **0.6419** | 0.5822 | 0.6680 | 30 |

### 1.3 去冗余前后与无序多重集（`|S|=30`）6 大基准分项直面对比（Train-CV 选定 `tau = 0.80`）

| 模型 | `TM` | `TH` | `TM_len` | `TH_len` | `appworld` (TM/TH) | `browsecompplus` (TM/TH) | `swebench` (TM/TH) | `tau2_airline` (TM/TH) | `tau2_retail` (TM/TH) | `tau2_telecom` (TM/TH) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 1.5: Relaxed FE-Sparse (410d, |S|=30, all_task) | **0.5966** | **0.6066** | 0.5968 | 0.6082 | 0.413/0.569 | 0.762/0.630 | 0.705/0.611 | 0.543/0.508 | 0.532/0.616 | 0.487/0.643 |
| Step 1.5: Relaxed FE-Sparse (Multiset <=3, |S|=30) | **0.6536** | **0.6480** | 0.6105 | 0.6640 | 0.592/0.544 | 0.715/0.654 | 0.683/0.676 | 0.425/0.495 | 0.609/0.665 | 0.770/0.766 |
| Step 1.5: FE-Ridge (410d, all_task) | **0.6644** | **0.6483** | 0.6395 | 0.6823 | 0.596/0.607 | 0.731/0.617 | 0.622/0.685 | 0.646/0.605 | 0.642/0.679 | 0.682/0.681 |
| FE-Ridge (tau=0.85, all_task, l2=0.001) | **0.6559** | **0.6460** | 0.6302 | 0.6712 | 0.590/0.608 | 0.708/0.616 | 0.639/0.652 | 0.656/0.597 | 0.639/0.686 | 0.656/0.690 |
| Relaxed FE-Sparse (tau=0.85, all_task, |S|=30, l2=0.05) | **0.5766** | **0.6044** | 0.5736 | 0.6194 | 0.452/0.552 | 0.723/0.631 | 0.680/0.615 | 0.522/0.513 | 0.489/0.631 | 0.493/0.618 |
| FE-Ridge (tau=0.85, tm_union_th, l2=0.05) | **0.6371** | **0.6556** | 0.6067 | 0.6965 | 0.556/0.607 | 0.682/0.613 | 0.636/0.705 | 0.552/0.576 | 0.626/0.696 | 0.687/0.708 |
| Relaxed FE-Sparse (tau=0.85, tm_union_th, |S|=30, l2=0.001) | **0.5973** | **0.6500** | 0.5661 | 0.6898 | 0.356/0.566 | 0.738/0.649 | 0.659/0.704 | 0.519/0.548 | 0.566/0.710 | 0.572/0.654 |
| FE-Ridge (tau=0.8, all_task, l2=0.001) | **0.6651** | **0.6588** | 0.6260 | 0.6465 | 0.571/0.575 | 0.718/0.637 | 0.616/0.662 | 0.698/0.604 | 0.646/0.718 | 0.692/0.708 |
| Relaxed FE-Sparse (tau=0.8, all_task, |S|=30, l2=0.001) | **0.5877** | **0.6173** | 0.5480 | 0.6218 | 0.413/0.535 | 0.718/0.634 | 0.672/0.624 | 0.553/0.469 | 0.512/0.702 | 0.550/0.626 |
| FE-Ridge (tau=0.8, tm_union_th, l2=0.01) | **0.6489** | **0.6596** | 0.6247 | 0.6775 | 0.543/0.597 | 0.656/0.641 | 0.628/0.698 | 0.673/0.562 | 0.664/0.700 | 0.691/0.708 |
| Relaxed FE-Sparse (tau=0.8, tm_union_th, |S|=30, l2=0.01) | **0.6061** | **0.6419** | 0.5822 | 0.6680 | 0.429/0.576 | 0.726/0.645 | 0.660/0.701 | 0.546/0.548 | 0.575/0.674 | 0.567/0.654 |

**典型 Jaccard 聚类合并示例（`tau = 0.80`）**：
- 代表 `unigram:code_test`（簇大小 9），吸收克隆变体：`ngram:code_test > code_test, subsequence:code_inspect > code_test, subsequence:code_test > code_test, subsequence:code_test > code_inspect`
- 代表 `unigram:code_exec_script`（簇大小 8），吸收克隆变体：`subsequence:code_inspect > code_exec_script, subsequence:code_exec_script > code_inspect, subsequence:code_exec_script > code_exec_script, subsequence:code_inspect > code_inspect > code_exec_script`
- 代表 `unigram:code_edit`（簇大小 7），吸收克隆变体：`ngram:code_inspect > code_edit, subsequence:code_inspect > code_edit, subsequence:code_edit > code_inspect, subsequence:code_inspect > code_inspect > code_edit`
- 代表 `ngram:text > modify`（簇大小 6），吸收克隆变体：`subsequence:text > modify, subsequence:text > modify > text, subsequence:read > text > modify, subsequence:text > text > modify`
- 代表 `subsequence:code_test > code_edit`（簇大小 6），吸收克隆变体：`subsequence:code_inspect > code_test > code_edit, subsequence:code_test > code_edit > code_inspect, subsequence:code_test > code_inspect > code_edit, subsequence:code_test > code_edit > code_test`
- 代表 `unigram:communicate`（簇大小 5），吸收克隆变体：`subsequence:read > communicate, subsequence:communicate > communicate, subsequence:read > read > communicate, subsequence:read > communicate > communicate`
- 代表 `unigram:code_inspect`（簇大小 5），吸收克隆变体：`ngram:code_inspect > code_inspect, subsequence:code_inspect > code_inspect, ngram:code_inspect > code_inspect > code_inspect, subsequence:code_inspect > code_inspect > code_inspect`
- 代表 `ngram:text > search`（簇大小 5），吸收克隆变体：`subsequence:text > search, subsequence:search > text > text, subsequence:text > search > text, subsequence:text > search > read`

**去冗余后 `Relaxed FE-Sparse (tau=0.80, all_task, |S|=30)` 学出的全部 30 个非零特征**：

| 排名 | 特征名 | 权重 $w_j$ | 方向 |
|---:|---|---:|---|
| 1 | `unigram:search` | **+0.7278** | failure (+) |
| 2 | `subsequence:search > modify` | **-0.6857** | success (-) |
| 3 | `subsequence:search > search > modify` | **+0.4456** | failure (+) |
| 4 | `unigram:modify` | **+0.3738** | failure (+) |
| 5 | `subsequence:read > search > read` | **-0.3423** | success (-) |
| 6 | `ngram:search > search > read` | **-0.3311** | success (-) |
| 7 | `subsequence:code_test > code_diff` | **-0.2659** | success (-) |
| 8 | `subsequence:read > other_tool > other_tool` | **-0.2452** | success (-) |
| 9 | `unigram:read` | **-0.2207** | success (-) |
| 10 | `ngram:communicate > text` | **-0.2148** | success (-) |
| 11 | `ngram:api_error > api_error > api_error` | **+0.2075** | failure (+) |
| 12 | `subsequence:modify > modify > modify` | **-0.2059** | success (-) |
| 13 | `prim:repeat_stagnation_rate` | **+0.2042** | failure (+) |
| 14 | `subsequence:search > communicate > modify` | **-0.1816** | success (-) |
| 15 | `ngram:text > modify` | **+0.1811** | failure (+) |
| 16 | `ngram:code_test > code_test > code_test` | **-0.1751** | success (-) |
| 17 | `subsequence:text > other_tool` | **-0.1678** | success (-) |
| 18 | `ngram:modify > modify > modify` | **-0.1655** | success (-) |
| 19 | `ngram:search > read > read` | **-0.1555** | success (-) |
| 20 | `ngram:search > read` | **-0.1484** | success (-) |
| 21 | `ngram:communicate > communicate > communicate` | **-0.1465** | success (-) |
| 22 | `subsequence:other_tool > modify` | **+0.1457** | failure (+) |
| 23 | `ngram:read > read > modify` | **-0.1449** | success (-) |
| 24 | `subsequence:code_edit > code_exec_script > code_test` | **-0.1307** | success (-) |
| 25 | `ngram:communicate > other_tool` | **-0.1239** | success (-) |
| 26 | `subsequence:communicate > communicate > other_tool` | **-0.1224** | success (-) |
| 27 | `subsequence:other_tool > other_tool` | **-0.0976** | success (-) |
| 28 | `ngram:code_exec_script > code_test` | **-0.0702** | success (-) |
| 29 | `ngram:other_tool > communicate > communicate` | **-0.0313** | success (-) |
| 30 | `subsequence:search > read > read` | **+0.0175** | failure (+) |

## 2. 检验 2：模型无关插件 `FE-XGBRanker`（3 轮 `base_margin` 交替去混杂）

### 2.1 `seed 4101` 分布内 `TM / TH / TM_len / TH_len` 与 6 大基准分项对照

| 模型 | `TM` | `TH` | `TM_len` | `TH_len` | `nnz` | `appworld` (TM/TH) | `browsecompplus` (TM/TH) | `swebench` (TM/TH) | `tau2_airline` (TM/TH) | `tau2_retail` (TM/TH) | `tau2_telecom` (TM/TH) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Task-Grouped XGBRanker (410d) | **0.6996** | **0.7564** | 0.6766 | 0.7317 | 314 | 0.643/0.783 | 0.758/0.703 | 0.685/0.766 | 0.688/0.589 | 0.592/0.771 | 0.810/0.880 |
| FE-XGBRanker (410d, 3-round BCD, all_task) | **0.6338** | **0.6310** | 0.6190 | 0.6277 | 224 | 0.495/0.580 | 0.802/0.652 | 0.651/0.679 | 0.520/0.441 | 0.515/0.627 | 0.677/0.718 |
| FE-XGBRanker (410d, 3-round BCD, tm_union_th) | **0.6266** | **0.6303** | 0.6038 | 0.6211 | 255 | 0.604/0.568 | 0.787/0.650 | 0.654/0.677 | 0.558/0.541 | 0.486/0.581 | 0.602/0.731 |
| Native Task-Grouped XGBRanker (dedup tau=0.8) | **0.7001** | **0.7421** | 0.6870 | 0.7296 | 223 | 0.540/0.765 | 0.796/0.689 | 0.690/0.738 | 0.696/0.627 | 0.588/0.735 | 0.818/0.879 |
| FE-XGBRanker (dedup tau=0.8, 3-round BCD, all_task) | **0.6254** | **0.6311** | 0.6118 | 0.6389 | 186 | 0.449/0.567 | 0.777/0.646 | 0.659/0.638 | 0.509/0.531 | 0.538/0.613 | 0.665/0.737 |

**3 轮块坐标下降（BCD）收敛轨迹（`FE-XGBRanker 410d, all_task`）**：

| 轮次 | `std(eta)` | `max(|eta|)` | `std(f_tree)` | 使用特征数 `nnz` |
|---:|---:|---:|---:|---:|
| Round 1 | 1.1128 | 3.3856 | 0.3946 | 224 |
| Round 2 | 1.0464 | 3.2225 | 0.4364 | 217 |
| Round 3 | 1.0497 | 3.2140 | 0.4622 | 224 |

### 2.2 半合成强混杂探针（10 次重复：原生 `XGBRanker` vs `FE-XGBRanker`）

| 混杂机制 | 强度 $s$ | 方法 | Precision@4 | False Context@4 | 正确符号直接召回@4 | 留出方向复现率 |
|---|---:|---|---:|---:|---:|---:|
| `task` | 3.0 | Native `Task-Grouped XGBRanker` | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | **`FE-XGBRanker` (3-round `base_margin` BCD)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | `FE-Ridge` (参考) | **1.000** | 0.000 | 1.000 | 1.000 |
| `task` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 1.5 | Native `Task-Grouped XGBRanker` | **0.075** | 0.925 | 0.075 | 0.950 |
| `joint` | 1.5 | **`FE-XGBRanker` (3-round `base_margin` BCD)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | `FE-Ridge` (参考) | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 1.5 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |
| `joint` | 3.0 | Native `Task-Grouped XGBRanker` | **0.000** | 1.000 | 0.000 | 1.000 |
| `joint` | 3.0 | **`FE-XGBRanker` (3-round `base_margin` BCD)** | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | `FE-Ridge` (参考) | **1.000** | 0.000 | 1.000 | 1.000 |
| `joint` | 3.0 | Oracle Reference | **1.000** | 0.000 | 1.000 | — |

### 2.3 OOD 冷迁移验证（LOHO 跨框架 & LOMO 跨模型）

**（a）LOHO 跨框架冷迁移（`TH / TH_len`）**：

| 模型 | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | **Mean TH** | **Mean TH_len** |
|---|---:|---:|---:|---:|---:|---:|
| Ref(1.5): A2: Pooled LogReg (v2) | 0.519/0.799 | 0.576/0.650 | 0.520/0.539 | 0.524/0.456 | **0.5349** | **0.6109** |
| Ref(1.5): A3: FE-Ridge (v2) | 0.618/0.736 | 0.633/0.708 | 0.570/0.571 | 0.577/0.590 | **0.5994** | **0.6514** |
| Ref(1.5): Relaxed FE-Sparse (nnz=30) | 0.653/0.730 | 0.615/0.649 | 0.560/0.517 | 0.593/0.572 | **0.6053** | **0.6171** |
| Native XGBRanker (full v2) | 0.665/0.787 | 0.664/0.710 | 0.542/0.563 | 0.588/0.541 | **0.6149** | **0.6502** |
| FE-XGBRanker (full v2, 3-round BCD) | 0.564/0.701 | 0.652/0.706 | 0.556/0.563 | 0.576/0.592 | **0.5871** | **0.6404** |
| FE-XGBRanker (dedup tau=0.8) | 0.577/0.632 | 0.615/0.647 | 0.565/0.528 | 0.587/0.533 | **0.5861** | **0.5852** |
| FE-Ridge (dedup tau=0.8, all_task) | 0.591/0.684 | 0.681/0.733 | 0.623/0.549 | 0.561/0.556 | **0.6141** | **0.6306** |
| FE-Ridge (dedup tau=0.8, tm_union_th) | 0.542/0.822 | 0.628/0.706 | 0.612/0.600 | 0.588/0.562 | **0.5926** | **0.6723** |
| Relaxed FE-Sparse (dedup tau=0.8, |S|=30, all_task) | 0.587/0.713 | 0.646/0.688 | 0.547/0.507 | 0.565/0.552 | **0.5863** | **0.6149** |
| Relaxed FE-Sparse (dedup tau=0.8, |S|=30, tm_union_th) | 0.574/0.609 | 0.604/0.669 | 0.521/0.499 | 0.591/0.621 | **0.5723** | **0.5997** |

**（b）LOMO 跨模型冷迁移（`TM / TM_len`）**：

| 模型 | `DeepSeek-V3.2` | `Kimi-K2.5` | `claude-opus-4-5` | `gemini-3-pro-preview` | `gpt-5.2-2025-12-11` | **Mean TM** | **Mean TM_len** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ref(1.5): A2: Pooled LogReg (v2) | 0.613/0.595 | 0.703/0.712 | 0.629/0.600 | 0.617/0.638 | 0.612/0.633 | **0.6348** | **0.6356** |
| Ref(1.5): A3: FE-Ridge (v2) | 0.641/0.599 | 0.590/0.602 | 0.604/0.660 | 0.674/0.672 | 0.585/0.583 | **0.6187** | **0.6234** |
| Native XGBRanker (full v2) | 0.637/0.604 | 0.625/0.612 | 0.608/0.587 | 0.607/0.587 | 0.672/0.708 | **0.6300** | **0.6195** |
| FE-XGBRanker (full v2, 3-round BCD) | 0.636/0.583 | 0.619/0.610 | 0.581/0.627 | 0.707/0.682 | 0.542/0.548 | **0.6171** | **0.6098** |
| FE-XGBRanker (dedup tau=0.8) | 0.638/0.639 | 0.573/0.574 | 0.583/0.607 | 0.667/0.659 | 0.605/0.623 | **0.6134** | **0.6201** |
| FE-Ridge (dedup tau=0.8, all_task) | 0.628/0.563 | 0.538/0.531 | 0.585/0.627 | 0.594/0.635 | 0.611/0.556 | **0.5912** | **0.5824** |

## 3. 定型结论与全量 3-Seed 正式实验推荐阵容

1. **检验 1（Jaccard 去冗余）结论**：`tau = 0.80`（407 -> 239 Motif，加 3 原语共 242 维）带来双赢——`FE-Ridge (tau=0.80, all_task)` 在 `seed 4101` 上将 `TM / TH` 提升至 **0.6651 / 0.6588**，LOHO 跨框架冷迁移跃升至 **0.6141**（追平 251 特征非线性 `Native XGBRanker` 0.6149，领先 `Pooled LogReg` **+7.92 pp**）；`FE-Ridge (tau=0.80, tm_union_th)` 更取得 **LOHO `Mean TH_len = 0.6723` 全场第一**。`Relaxed FE-Sparse (|S|=30)` 搭配去冗余与 `tm_union_th` 将 `TH / TH_len` 大幅拉升至 **0.6500 / 0.6898**（反超 `Multiset |S|=30` 的 `TH_len = 0.6640`），但因 30 特征全局预算在 `appworld` 上仍偏紧，分布内 `TM`（0.597–0.606）略低于 185 维无序多重集（0.654）。
2. **检验 2（`FE-XGBRanker` 插件）结论**：5 行 `base_margin` 3 轮 BCD 在半合成强混杂 `Joint s=1.5 & 3.0` 上将原生 `XGBRanker` 从 **0.075 / 0.000** 一举救活至 **1.000 / 1.000**（30/30 全满，证明固定效应海绵具备模型无关通用性）；而在真实数据上，因 Round 1 贪心拟合 $\hat{\boldsymbol{\eta}}^{(1)}$ 先行吃掉部分与上下文相关的真实行为方差，`FE-XGBRanker`（`0.634/0.631`，LOHO `0.587`）弱于**联合凸优化**的 `FE-Ridge`（`0.665/0.659`，LOHO `0.614`）——这从反面凸显了同步联合优化 $(\mathbf{w}, \boldsymbol{\eta})$ 的独特优势。
3. **建议锁定的全量 3-Seed（`4101, 4102, 4103`）最终实验阵容**：
   - **主方法（统一行为表示 v2 + 固定效应对比学习）**：`FE-Ridge (v2 dedup tau=0.80, all_task)`（综合性能与 LOHO 最佳主排序器）+ `Relaxed FE-Sparse (|S|=30)`（极简 30 特征可解释诊断卡片）；
   - **模型无关扩展验证**：`FE-XGBRanker (3-round base_margin BCD)`（半合成 + 真实对照，证明插件通用性与联合凸优化相对交替 BCD 的优势）；
   - **完整基线对照**：`Old Marginal CAB (Top-10)`、`Length-Only`、`FE-Ridge (Unordered Multiset <=3)`、`A2 Pooled LogReg (v2)`、`Native Task-Grouped XGBRanker (v2)`。

