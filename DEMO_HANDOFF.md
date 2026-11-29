# OrthoTrace 交互式 Demo 交接与精美化改造指南

> **给负责 Demo 的队友**：算法、实验、3-Seed 定稿数据、4 张 A1 Poster 图和一版可运行的 5 视图交互式 Demo 底座都已经准备就绪并打包进本仓库。你的核心任务是**接手 `explorer/dist/`，在保持全部真实数据准确的前提下，把现场展示的视觉质感、交互体验和演示动线打磨到“答辩惊艳级别”**。

---

## 一、3 分钟对齐：我们到底做了什么？（开会可直接按此过一遍）

### 1. 研究背景与痛点（为什么旧方法不行？）
我们在真实多框架 Agent 轨迹语料（**10,038 条轨迹、637 个原始任务、6 大基准、5 个前沿模型、5 个执行框架**）上做失败诊断，发现了 3 个致命陷阱：
1. **标签与框架盲区**：
   - 上游 SWE-bench 的原始 `raw_success` 把部分得分轨迹算成成功（92.0%），经严格审计 `score == 1` 后真实成功率为 **61.1%**（修正 609 条 SWE-bench / 共 622 条伪成功，以及 482 条根模型归属错误）。
   - `smolagents_code` 框架把所有工具调用写在 Python 代码块里，旧版流水线全部折叠成 `code_text` 黑盒，工具恢复率为 **0%**；SWE-bench 上 23,544 条 shell 命令被笼统归为 `code_other`。
2. **上下文强混杂（Simpson 悖论）**：
   - 模型强弱、框架特性、基准难度差异极大；传统方法（`Pooled LogReg`、`Old CAB` 甚至非线性 `Native XGBRanker`）会把“框架/模型专属习惯”误学成“行为导致成败”。
   - 在受控半合成强联合混杂（`Joint s=3.0`）下，`Pooled LogReg` 和 `Native XGBRanker` 的真模式召回 **Precision@4 直接崩塌至 `0.000`**，`Old CAB` 仅 **`0.025`**。
3. **跨框架冷迁移退化**：换到一个训练时没见过的新执行框架（LOHO），未去混杂模型 `A2 LogReg` 的排序一致性骤降至 `0.575`。

### 2. 我们的 OrthoTrace v2 方案（极简、可解释、去混杂）
- **升级 1：零泄漏跨框架行为对齐（`features_v2.py`）**
  - **AST 解包**：纯内容触发 `ast.parse`（带正则兜底），把 `smolagents_code` 工具恢复率从 **0% 救活至 95.9%**（2,329 / 2,428 轨迹）。
  - **SWE-bench 语义三分**：把 23,544 条 `code_other` 拆解为 `code_exec_script`（41.1%）、`code_inspect`（29.3%）、`code_diff`（11.0%），**81.4% 语义解码**。
  - **3 个长度归一化推进原语**：`repeat_stagnation_rate`（重复参数停滞率）、`novel_target_ratio`（新目标探索率）、跨框架口径对齐后的 `error_stagnation_rate`（剔除 smolagents Python 沙盒报错漂移）。
- **升级 2：固定效应对比排序（`FE-Ridge` / `Relaxed FE-Sparse` / `FE-XGBRanker`）**
  - 在同任务相反结局配对上，引入仅在训练期使用的上下文固定效应“海绵” $\eta_{b,m,h}$ 吸收全部 `Benchmark × Model × Harness` 混杂；**测试推理期彻底丢弃 $\hat{\eta}$**，实现零元数据纯行为打分。
  - 同一去混杂机制还可作为 5 行代码插件（`base_margin` 交替块坐标下降）无缝赋能 `XGBRanker`（`FE-XGBRanker`）。

### 3. 四组必背的核心战果数字（答辩展示锚点）
| 维度 | 传统基线 | **OrthoTrace v2（我们）** | 亮点话术 |
|---|---|---|---|
| **AST 盲区救活** | 旧版 `smolagents_code` **0.0%** | **95.9%**（2,329 / 2,428） | 零框架标签，纯内容 AST 解包 |
| **强联合混杂 Precision@4** | `LogReg` **0.000** / `Native XGB` **0.000** / `Old CAB` **0.025** | **`FE-Ridge` & `FE-XGB` 全程 1.000** | 零误报，数学级结构可辨识 |
| **3-Seed LOHO 跨框架冷迁移** | `A2 LogReg` `TH=0.575 / TH_len=0.603` | **`FE-Ridge` `TH=0.630` (#1)**，**`FE-XGB` `TH_len=0.662` (#1)** | 面对全新未知框架大幅领先 +5.5~6.0 pp |
| **3-Seed 稳定可解释规则** | 旧版 Top-10 平局率 62%~75% | **`Relaxed FE-Sparse (\|S\|=30)` 27 条零符号冲突规则** | `3/3` 种子 10 条 + `2/3` 种子 17 条，0 冲突 |

---

## 二、10 秒本地启动与校验（开箱即用，无需下载 1.2 GB 原始数据）

仓库已经自带完整可运行的静态数据（`explorer/dist/data/`，共 ~17 MB），**不需要 `npm install`，不需要外部 CDN，不需要 `pyarrow`**：

```bash
# 1. 克隆仓库
git clone https://github.com/fengjubo/OrthoTrace.git
cd OrthoTrace

# 2. 一键启动本地 Demo 服务（默认端口 8767）
./scripts/start_demo.sh
# 或者直接：python3 -m http.server 8767 --bind 127.0.0.1 --directory explorer/dist
```

打开浏览器访问：
- **v2 核心视图**：`http://127.0.0.1:8767/#view=v2`
- **原有 4 个视图**：`#view=map`（行为图谱）、`#view=patterns`（v1 上下文模式库）、`#view=compare`（同任务反例对照）、`#view=evidence`（原始 Span 证据）

> **每次改完前端代码，务必跑一遍语法与 DOM 校验（1 秒出结果）**：
> ```bash
> node --check explorer/dist/app.js && node explorer/check-ui.cjs
> ```

---

## 三、现有 Demo 文件地图与数据结构（改代码前先看这里）

整个前端位于 **`explorer/dist/`**，纯原生 HTML + CSS + Vanilla JS，修改保存后刷新浏览器即生效：

| 文件 | 大小 | 职责说明 | 你需要改吗？ |
|---|---:|---|---|
| `explorer/dist/index.html` | 5.8 KB | 侧栏导航、顶部栏、全局 Scope 筛选条、Lightbox 弹窗骨架 | **需要**：统一品牌名为 OrthoTrace、调整导航顺序/文案、加演示引导条 |
| `explorer/dist/styles.css` | 37 KB | 全站样式（深海军蓝/青色/砖红设计系统，末尾追加了 `.v2-*` 样式） | **重点打磨**：视觉高级感、动效、卡片层次、中文排版、代码高亮配色 |
| `explorer/dist/app.js` | 78 KB | 全部 5 个视图渲染逻辑。**重点看 `renderV2Lab(root, ts)`（约第 1140 行起）** | **重点打磨**：v2 规则可视化、AST 对照联动、Poster 图集成、交互式体验 |
| `explorer/dist/data/v2_demo.json` | 109 KB | **v2 核心数据包**：27 条零冲突稳定规则 + 关联案例 + 5 个 `smolagents_code` AST 样本 | 只读消费（如需扩展字段，见 `src/v2_probe/build_explorer_v2_data.py`） |
| `explorer/dist/data/traces.json` | 9.9 MB | 全部 10,038 条真实轨迹摘要（供图谱、对比、检索） | 只读 |
| `explorer/dist/data/patterns.json` | 1.0 MB | 303 条历史模式统计 | 只读 |
| `explorer/dist/data/evidence/*.json` | 3.0 MB | 27 条离线可用的脱敏原始 Span 快照 | 只读（可按需补充 5 条 AST 样本的快照） |
| `figures_poster/*.png` | 3.3 MB | 4 张 300 DPI A1 Poster 高清定稿图（可直接复制到 `explorer/dist/assets/figures/` 展示） | **推荐复用**进 Demo 总览/弹窗 |
| `results_v2_final/summary.json` | 174 KB | 3-Seed 全量主表、LOHO、Prefix-K 早判、27 条规则完整 JSON | 如需在 Demo 画交互式折线/柱图，直接从这里取数 |

### `explorer/dist/data/v2_demo.json` 结构速览
```json
{
  "meta": {
    "n_stable_rules": 27,
    "n_3of3": 10,
    "n_2of3": 17,
    "n_sign_conflicts": 0,
    "ast_overall_recovery": 0.9592,
    "fe_ridge_tm": 0.657,
    "fe_ridge_th": 0.6642,
    "fe_ridge_loho_th": 0.6295,
    "fe_ridge_loho_th_len": 0.6549
  },
  "stable_rules": [
    {
      "rank": 1,
      "feature": "ngram:search > search > read",
      "family": "ngram",            // "unigram" | "ngram" | "subsequence" | "prim"
      "pattern": "search > search > read",
      "tokens": ["search", "search", "read"],
      "n_seeds": 3,                 // 3 或 2
      "sign": -1,                   // -1 = 成功促进, +1 = 失败风险
      "mean_weight_selected": -0.2307,
      "weights_by_seed": {"4101": -0.2396, "4102": -0.3200, "4103": -0.1326},
      "gloss": "连续检索后及时阅读查证（避免停留在摘要层）",
      "examples": [
        {
          "session_id": "...",
          "benchmark": "browsecompplus",
          "model": "gpt-5.2-2025-12-11",
          "harness": "openai_solo",
          "task_group": "...",
          "success": true,
          "hit_steps": [3, 4, 5],
          "has_snapshot": true,
          "contrast_session": "..."  // 可选：同任务同框架相反结局对照 session_id
        }
      ]
    }
  ],
  "ast_samples": [
    {
      "session_id": "...",
      "benchmark": "swebench",
      "model": "...",
      "task_group": "...",
      "success": true,
      "v1_tool_count": 0,
      "v2_tool_count": 18,
      "v1_sequence": ["code_text", "code_text", "..."],
      "v2_sequence": ["code_inspect", "code_edit", "code_test", "code_diff", "..."],
      "steps": [
        {
          "step": 1,
          "v1_action": "code_text",
          "parse_mode": "ast.parse",
          "raw_code": "bash(command='git status && ...')",
          "v2_calls": [
            {"func": "bash", "action": "code_diff", "args_preview": "command='git status...'"}
          ]
        }
      ]
    }
  ]
}
```

---

## 四、把 Demo 做“精美”的优先级改造清单（P0 / P1 / P2）

> 当前 `explorer/dist/` 的功能链路已经全通，但界面还是早期工程风（偏英文化、v1 和 v2 视觉割裂、缺少动效和答辩动线）。建议严格按下面优先级改造：

### P0（必做：决定现场答辩第一印象）

1. **统一品牌与主视觉为 `OrthoTrace`（消除 v1/v2 割裂感）**
   - 把 `index.html` 左上角 Brand 从 `AgentTrace` 升级为 **`OrthoTrace`**（副标题 `DECONFOUNDED AGENT ANALYTICS`），把默认首页改为 **`#view=v2`**（或新增一个极简高颜值 **Overview / Dashboard 首页**，把 01~05 清晰串联）。
   - 同步更新左侧栏 `VERIFIED CORPUS` 统计块，改为展示 v2 核心指标：`10,038` 真实轨迹、`95.9%` AST 恢复、`27` 零冲突规则、`1.000` 强混杂 P@4。
   - 中英双语风格统一：现在前 4 个 Tab 偏英文、第 5 个 Tab 偏中文，建议统一成**“中文主标题 + 精准英文学术副标”**，面向课程答辩评委最友好。

2. **把 v2 视图升级为“高质感交互式数据叙事”（重点打磨 `renderV2Lab`）**
   - **27 条稳定规则 → 交互式红蓝对称条形图**：目前左侧是纯文字卡片，建议在每条规则卡片内（或上方加一张可点击的 SVG 红蓝对称图，风格对齐 `figures_poster/poster_fig4_stable_rules.png`）用直观的**红蓝双向长度条**编码权重大小，`3/3` 用深海蓝实心徽章突出，`prim:` 和 `code_diff` / `code_exec_script` 打上 **`v2 NEW`** 闪烁/高亮角标。
   - **AST 解包对照区 → 代码语法高亮 + 调用映射视觉强化**：
     - 左侧 Python 代码块目前是纯白底黑字 `<pre>`，建议升级为**深色 IDE 风格代码主题（如 Slate-900 `#0f172a` 底色 + 关键字/函数名/字符串正则着色，零依赖 ~30 行 JS 即可）**，把被 AST 抽出来的工具函数名（如 `bash`、`search`、`get_order_details`、`message`）在代码里高亮标出！
     - 中间加一个精致的过渡箭头 `AST Parse →`，右侧每个解析出的标准动作卡片按语义色带展示，并做 hover 联动。
   - **集成 4 张 A1 Poster 高清战果图**：把 `figures_poster/poster_fig1~4.png` 复制到 `explorer/dist/assets/figures/`，在 v2 视图顶部或折叠画廊中展示 4 张大缩略图，复用现有的 `openLightbox()` 支持答辩时**一键全屏放大**讲解（尤其是 Fig 2 的 `1.000 vs 0.000` 和 LOHO 第一名！）。

3. **加入“答辩 2 分钟一键引导动线（Demo Tour Strip）”**
   - 在页面顶部放一条极简胶囊条，预设 4 个答辩讲解按钮，点击直接切视图+选中最佳案例：
     1. **`① AST 救活盲区`** → 选中 SWE-bench `smolagents_code` 样本，展示 `code_text × N` 如何被还原成 `code_inspect → code_edit → code_test → code_diff`；
     2. **`② 27 条去混杂规则`** → 高亮 `subsequence:code_test > code_test > code_diff`（3/3，`-0.180`）或 `prim:repeat_stagnation_rate`（2/3，`+0.179`）；
     3. **`③ 同任务反例对照`** → 跳转 `#view=compare` 打开 BrowseComp+ / SWE-bench 经典同任务成功 vs 失败双栏对比；
     4. **`④ 溯源原始 Span`** → 跳转 `#view=evidence` 展示 `django-15315` `exit 0` 却 `AssertionError` 的原始 OpenTelemetry 日志。

### P1（加分项：让评委眼前一亮的交互亮点）

1. **交互式“早判/风险打分模拟器”面板（纯前端即可实现！）**
   - 从 `v2_demo.json` 的 27 条稳定规则权重出发，在界面上做一个“实时轨迹诊断”小组件：任选一条真实轨迹（或拖动步数滑块 $K = 5 \to 10 \to 20 \to \text{Full}$），实时显示当前前缀下命中了哪些**红色风险规则**与**蓝色成功规则**，并画出一条实时跳动的风险仪表盘/曲线。
   - 这能把论文里的 **Prefix-K 早判** 和 **Relaxed FE-Sparse 可解释性** 瞬间变成可交互的产品级体验！
2. **视觉细节精修（设计感来源）**
   - 配色严格对齐 Poster 视觉规范：深海蓝 `#162B3A`（主文字/导航）、学术蓝 `#1D5B8C`（成功/主模型）、翡翠绿 `#0F766E`（正向验证/AST 恢复）、砖红 `#B83A2D`（失败风险/混杂警报）、柔灰底 `#F5F7FA` + 极细描边 `1px solid #E2E8F0`。
   - 中文字体栈优先 `"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, sans-serif`，数字指标全部加上 `font-variant-numeric: tabular-nums;` 对齐。
   - 给 Tab 切换、卡片选中、条形图展开加上克制的 `150ms–220ms cubic-bezier(0.2, 0.8, 0.2, 1)` 过渡微动效。
3. **补齐 5 个 AST 样本的离线 Span 快照（可选）**
   - 目前 27 个静态快照都在 `explorer/dist/data/evidence/` 中；如果在纯静态模式（无本地 `data/raw`）下点击某些非快照轨迹的“跳转原始 Span”，会提示切换到本地 `serve.py` 模式。现场答辩若直接用带 `data/` 的电脑起 `./scripts/run_explorer.sh` 则 10,038 条全量可查；若要部署到 GitHub Pages 纯静态演示，可只把高亮推荐案例都绑定到 `has_snapshot: true` 的样本（`v2_demo.json` 里已经优先排在最前面！）。

### P2（上线部署与答辩兜底）

- **GitHub Pages 一键公网预览**：在仓库 Settings → Pages 中，可以把静态产物部署成公网链接，方便手机/平板/评委扫码体验（注意检查 `traces.json` 9.9 MB 的加载提示，加一个优雅的 Loading 进度文案）。
- **双分辨率联调**：答辩投影仪常见 `1920×1080` 和 `1440×900`（缩放 125%），请务必在这两个视口下逐一点击全部 5 个 Tab，打开 DevTools Console 确认 **0 Error、0 404、无横向滚动条溢出**。

---

## 五、红线与防踩坑清单（必读）

1. **数据真实性红线**：所有数字、规则权重、AST 抽取结果、轨迹案例必须严格来自 `results_v2_final/summary.json`、`explorer/dist/data/v2_demo.json` 和 `traces.json`，**绝不手改或捏造任何实验数值**。
2. **零外部 CDN 依赖**：答辩现场经常断网或代理抽风，**禁止引入外部 Google Fonts / CDN JS/CSS**；保持 100% 本地静态资源可离线运行。
3. **不要破坏 `check-ui.cjs` 钩子**：`explorer/dist/app.js` 文件末尾必须保留 `boot();\n})();` 这一精确两行，并且保留 `renderMap`、`renderPatterns`、`renderCompare`、`paintEvidence` 等函数名，否则自动化校验脚本会报错。
4. **不要把大文件推到 GitHub**：`.gitignore` 已经屏蔽了 `data/raw/` 等 1.2 GB 原始文件；如果你本地拷贝了原始数据，提交前务必用 `git status` 检查，确保没有把大文件 `git add` 进来。
5. **保持核心算法目录干净**：尽量只在 `explorer/dist/`（以及 `figures_poster/` 的展示拷贝）内改动，不要改动 `src/v2_probe/` 里的模型训练脚本和 `results_v2_final/` 定稿结果。

---

## 六、Git 协作建议

```bash
# 拉取最新代码并切出你的 Demo 精修分支
git pull origin main
git checkout -b feat/demo-polish

# 每次修改完做快速自检
node --check explorer/dist/app.js && node explorer/check-ui.cjs

# 提交并推送
git add explorer/dist/
git commit -m "feat(demo): polish OrthoTrace v2 UI, AST highlight, and guided tour"
git push -u origin feat/demo-polish
```

有任何关于算法口径、特征定义或数据字段的问题，直接查 [`results_v2_final/summary.md`](results_v2_final/summary.md) 或群里同步，祝周二 Demo 惊艳全场！
