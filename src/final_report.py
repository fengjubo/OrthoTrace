import json,pathlib
import pandas as pd,numpy as np
R=pathlib.Path(__file__).resolve().parents[1];O=R/'results_final'
def table(d):
 def fmt(x):return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))
def main():
 core=json.loads((O/'core_summary.json').read_text());mining=json.loads((O/'mining_summary.json').read_text());ks=json.loads((O/'knowledge_summary.json').read_text());ex=json.loads((O/'explorer_export.json').read_text());meta=pd.read_csv(O/'trajectory_metadata.csv');early=pd.read_csv(O/'early_metrics.csv');early=early[(early.representation=='fine')&(~early.shuffle)].groupby(['k','feature'])[['auroc','auprc','f1','coverage']].mean().reset_index();m=pd.read_csv(O/'mining_metrics.csv');summary=m[(m.representation=='ordered')&(m.k==10)].groupby('method')[['replication','strong_replication','task_model','task_harness']].mean().reset_index();un=m[(m.representation=='unordered')&(m.k==10)].groupby('method')[['replication','task_model','task_harness']].mean().reset_index();sim=pd.read_csv(O/'semisynthetic.csv');sm=sim.groupby(['regime','strength','method'])[['precision_at4','false_context_at4','yield_rate','heldout_direction']].mean().reset_index();sm=sm[sm.method.isin(['global_or','task_only','dual_adjusted','cab','oracle_context_reference'])];ci=pd.read_csv(O/'mining_paired_bootstrap.csv');ci=ci[(ci.k==10)&(ci.method=='cab')&(ci.baseline=='dual_adjusted')&(ci.context.isin(['task_model','task_harness']))];lib=json.loads((O/'pattern_knowledge.json').read_text());pat=pd.DataFrame([{k:p[k] for k in ['family','pattern','global_or','tm_delta','th_delta','effective_tasks','replicated_splits','selected_splits']} for p in lib if p['status']=='internally replicated']).head(8);changes=pd.read_csv(O/'phase1_correction_effect.csv').groupby('feature').auroc_change.agg(['min','mean','max']).reset_index();bench=pd.read_csv(O/'benchmark_summary.csv');cold=pd.read_csv(O/'cold_transfer.csv');cases=json.loads((R/'results_phase2/evidence_cases.json').read_text());c=cases[0]
 text=f'''# AgentTrace — Final Research Notes

更新日期：2026-11-25。核心研究已收敛；本文定义最终实验口径，历史第一、二阶段数据与结果均保留。本阶段没有新增分类器家族、付费 API、GPU 或 Agent 重运行。计算与抽样均使用固定随机种子，负面结果照实记录。

## 1. 最终研究主线与贡献定位

**建议题目：AgentTrace: Context-Aware Mining and Auditing of Agent Behavioral Patterns。**

核心问题从“能否找到与失败相关的序列”收敛为：**哪些关联在可比较条件下仍能复现，哪些只是混杂，证据足以支持什么程度的解释？**

最终贡献组合：

1. **可信数据口径与可追溯性。** 修正模型身份、核实结局语义、按原任务隔离，并将行为及知识库案例精确链接至原始记录。
2. **透明的上下文调整模式评价。** 候选仍用成熟 N-gram/PrefixSpan；在相同候选、方向校准和划分下比较全局、简单分层、双轴调整与完整 CAB，不把强基线拿掉。
3. **受控证据说明适用边界。** 半合成试验证明任务混杂可被分层排除，也揭示强联合混杂下 CAB 仍会选中可复现的虚假线索。复现不等于无混杂，更不是因果证明。
4. **真实数据 Explorer。** 行为图谱、上下文模式库、可比较轨迹检索与原始证据定位构成连贯展示；系统不混入半合成样本，不虚构根因金标。

不声称新的序列枚举算法、通用因果故障定位器、稳定击败所有基线的 SOTA，或已经通过独立外部数据确认。复杂机制的增量是有限、依设置变化的，不应成为唯一卖点。

## 2. 最终统一数据口径

### 2.1 数据、标签和行为表示

输入沿用固定版本 Exgentic chat-v2 和 full-v2，commit、文件 SHA256 见 data/manifest.json、manifest_full.json。聊天版原始有 10,056 条；18 条缺少可验证 task_id，排除后 **{core['rows']:,} 条、{core['tasks']} 个原始任务**。

最终主口径为：

- 行为与 LLM 步号：**原标准化 chat-v2 序列**，保留第一阶段可解释规则、API 错误/缺失输出和映射；本轮没有为了成绩而重标动作。
- 模型：full corpus 根 invoke_agent 的模型身份，配置路径交叉核查。更正 **{core['model_corrections']} 条**。这描述根配置声明的模型，并非独立认证服务商真实权重。
- 成功：**score==1**；部分完成计失败。原 success 保留作审计。SWE-bench 原 success 表示 harness 无错误，不能替代 resolved score。
- 分组：benchmark+原始 task_id；同题不同模型/框架全部进同一划分。

第一阶段保留的后期结果已经修正 score 标签，本阶段再次逐行核查；相较该修正版，主要新增修正为模型身份。标准化行为序列保持不变，所以不含模型身份的分类特征重跑应完全一致——实际确实如此。模型身份修正不是让所有数字都变好的借口。

完整来源审计将全部241,273个主队列span ID连接到full corpus：216,718个有assistant输出，21,378个为无assistant输出的源错误，3,177个输出不可用/重建记录；没有未匹配span ID，也未发现明确标注为judge/user_simulator或非assistant角色的已选输出。这检查显式来源，不代替语义归因。

总体完整成功率 {core['success_rate']:.2%}。原 success 与最终标签在主队列中有 {int(sum(meta.raw_success!=meta.success))} 条不一致；这是字段语义不同，不是随意翻转标签。

{table(bench)}

### 2.2 与第二阶段的关系

第二阶段 full-assistant-only 表示另有观测筛选、文本/工具规范化差异。第三阶段统一回到标准化聊天序列，避免把表征切换当作方法进步。第二阶段更高的某些分数继续保留为历史/不同表示结果，**不与最终口径混选最优值**。full 仍提供身份、工具反馈与原始案例证据。

更正根模型后 Task×Model×Harness 键无重复，严格完全匹配结局效应不可由同键重复直接估计。使用 Task×Model 和 Task×Harness 两种部分比较，但不声称二者合起来等于无假设的联合控制。部分联合调整仍可能依赖额外模型假设；半合成反例不是“所有联合控制方法都不可能成功”的证明。

## 3. 第一阶段核心实验已实际重跑

新增 final_core.py，输出 results_final/，旧结果不覆盖。重跑内容包含：修正后的模型/任务/框架统计、成功—失败行为转移、全部原 318 候选的上下文检验、跨模型/领域模式关联、3 种任务划分下的固定轻量早期预测与消融、冷任务+冷模型/领域迁移。

没有新调参：Logistic Regression C=1；原统计、动作频率、N-gram、模式、融合、身份基线沿用。所有前缀发现/向量化/拟合只用训练数据；K=3/5/10/20 只使用当时已经观测的调用。官方上游已移除部分重试，因此不是完整系统 API 可靠性分析。

本轮 AUROC 相对第一阶段修正版的变化：

{table(changes)}

可见行为特征完全重现；meta/meta_grams 随身份修正改变，符合预期。所有预测均重新拟合运行，不是复制旧预测文件。

早期预测 K=5 的三种任务划分均值：

{table(early[early.k==5])}

身份先验通常比单纯动作强；更多步数伴随存活队列变化，K=20 覆盖率显著下降。结果不是已经实现提前终止节约 Token 的证据。冷任务+冷模型的 N-gram AUROC 范围为 {cold[(cold.axis=='model')&(cold.feature=='grams')].auroc.min():.3f}–{cold[(cold.axis=='model')&(cold.feature=='grams')].auroc.max():.3f}，跨领域仍受分布漂移限制。图 02 负责展示这些边界，分类不是最终唯一目标。

原 318 模式的最终控制结果见 patterns_context_controls.csv。Fisher/BH 的行级统计保留为探索性描述；任务内相关会破坏独立性，不据此包装大批“独立显著发现”。

## 4. 最终 CAB 主实验：把公平性条件固定

### 4.1 共享设置

主模式队列要求至少 3 个观察调用：**{mining['rows']:,} 条、{mining['tasks']} 个任务**。原始任务 75/25 留出，seed=4101/4102/4103。支持度≥5%、最少10条、最大模式长度3；保留 N-gram（相邻）与 PrefixSpan 单项序列（允许间隔）。主分析排除所有含 finish 的候选；seed4101另跑含 finish 对照。

各排序方法在每个划分内使用**完全相同候选集、训练支持度、方向校准、K=5/10/20 和 Jaccard>0.9 冗余抑制**。方向一律为训练 Task×Model 的效应方向，避免把“校准方向”收益误归因于“排序”收益。测试不补选、不排序、不调参数。

评价：

- Top-K 方向复现：选定训练方向在两种测试分层中均同向，各至少5个有效任务；除以请求 K，拒绝/不可估计不抬高比例。
- strong_replication：额外要求两种测试效应都超过各自 1.96 SE；只是描述性更严格复现标准，不是挖掘后 FDR 保证。
- 诊断 concordance：同任务同模型、或同任务同框架内，风险排序把失败放在成功之上的比例，ties=0.5。先组内，再原始任务等权。它不是普通独立行分类 AUROC。
- 方法差异用1,000次配对任务 bootstrap；三个划分重叠，不能当作三份独立语料。图中三划分范围不是 CI。

这还是在已多次观察的同一语料上的内部留出重分析，不是外部预注册确认集。

### 4.2 方法与简化决策

- global_or：绝对全局 log OR 排序，仍使用统一分层方向。
- task_only：简单任务内差异幅度排序。
- dual_adjusted：Task×Model 和 Task×Harness 两种任务等权差异，同向时取最小绝对值。
- cab_lite：dual_adjusted 加两轴各≥20个有效任务的门槛；在本数据部分设置与 dual_adjusted 选出相同模式，不能当成额外创新。
- no_consistency：保留支持门槛和不确定性下界，不加跨上下文一致性权重。
- cab：两轴同向、最小有效任务数、任务聚类标准误下界及上下文方向一致性加权，定义沿用 references/phase2/PROTOCOL.md。

**最终保留简单双轴调整作为主要透明基线/可用默认选项，完整 CAB 作为不确定性和一致性加权选项。** 不堆更多分类器，不以复杂命名冒充稳定增益；Explorer 同时提供两种排序，供审查差异。

### 4.3 真实数据结果

top-10，三个新任务划分均值：

{table(summary)}

完整 CAB 的区分能力相对全局 OR 有优势，方向复现率高；相对简单双轴调整，平均提升较小。逐划分配对区间：

{table(ci[['seed','context','delta','ci_low','ci_high','tasks']])}

其中一个划分选出的库相同、差为0，另两个划分有正向增量。它支持“有条件的小幅改进”，不能据此声称所有 K、上下文或表征都普遍领先。全部 K 和未通过区间的设置都保留。

### 4.4 真正重新学习的无序计数强基线

第二阶段只对固定序列库去掉顺序限制，尚不足以比较最优无序模式。本阶段**重新从训练集生成动作 multiset 候选**（次数要求总数≤3）、采用同样支持度与去冗余，再重排，在同一测试任务上评价：

{table(un)}

无序计数模式具有竞争力，有的设置优于有序模式。不能把观察到的全部收益解释成时序信息。图 04 及 ordered_vs_refit_unordered.csv 给出配对任务区间；该比较没有使用测试集选择最佳无序算法或阈值。

长度分箱对照仍保留（Task×Model×log2长度、Task×Harness×log2长度），但这是回顾性执行后变量控制，可能引入选择偏差，不作因果调整保证。

## 5. 受控半合成：有价值的正面验证与必要反例

### 5.1 公平的数据生成机制

保留真实 10,038 条的 Task–Model–Harness 组合图及动作背景前12项；**不使用真实成功/失败标签生成新结局**。注入12个相同复杂度的独立二符号序列，类别身份随机置换：4个直接进入合成结局 logit、4个只依赖混杂上下文、4个独立噪声。直接效应β=±1.1，所有模式边际支持目标均为0.3；上下文模式的截距校准到同一边际频率，避免靠支持度差异制造胜负。

两种机制：任务混杂；任务+模型+框架+模型×框架的联合混杂。强度0/1.5/3，各10个随机重复，先2重复 pilot 后扩展。全部方法共享同一12个已知候选定义、同一任务划分和方向校准。**这检验候选评价/识别，不是端到端发现规模 benchmark。** 真实背景、注入序列与 membership 实际生成并一致性验证，保存 DGP、seed、序列哈希及带 synthetic=true 的示例。

oracle_context_reference 使用生成器已知的真实上下文概率与曝光概率残差，只作不可实现的参考上界，绝不宣称是可直接用于真实数据的算法或公平可得信息。它能说明强联合混杂下仍有直接信号，不能把部分控制方法的失败说成“任何方法都不可能”。

Precision@4 的分母为请求4；拒绝不抬高分数，另报 yield。已知类别只用于评价，不进入训练排序器。

### 5.2 全部核心结果

{table(sm)}

关键解释：

- 无混杂时，全局 OR 和上下文方法都能找到真实直接模式，说明设置不是只让 CAB 赢。
- 任务混杂较强时，全局 OR 选择 context-only 模式，而简单 task_only、双轴调整和 CAB 都能排除它们。主要价值来自适当分层，不是复杂评分独占。
- 强联合混杂（3）下，完整 CAB Precision@4 为 **{sim[(sim.regime=='joint')&(sim.strength==3)&(sim.method=='cab')].precision_at4.mean():.3f}**，与简单双轴调整一起失败；同时虚假线索仍可在新任务中稳定同向复现。**“可复现”不是“混杂已消除”。**

该反例是最终研究主线的重要组成，不删除、不降低混杂强度来制造好成绩，也不追加无依据调参。没有将半合成标签、序列或指标混入真实数据图谱、知识库或 Explorer。

## 6. 最终真实行为模式知识库

保存 pattern_knowledge.json/.csv，共 **{ks['patterns']} 个**训练候选并集，其中 **{ks['internally_replicated']} 个**标为 internally replicated。知识库是整合后的探索性资源，不是新的外部确认结果。

每条包含：稳定 ID、family、精确定义/是否允许间隔、全局 OR 与差异、任务/模型及任务/框架控制后的差异与标准误、有效任务支持、上下文一致性、适用领域、三个任务划分的方向和入选/复现记录、真实案例、模式命中位置、原始行和 span 定位。

库中还提供基于动作类别的确定性解释模板，明确标为待审阅假设；它不是独立人工语义金标，也不把“检索交替”自动判为策略成功。

这里的全局/调整统计为全部 10,038 条的事后描述；主方法实验队列为9,369条，界面明确区分。筛选内部复现条目使用已分析的划分结果，不能再次把这些条目当作未选择的独立确认样本。

部分可解释条目：

{table(pat)}

read–search–read 类序列描述信息检索/扩展行为，与较低失败支持度相关；它们彼此相关，不是许多独立根因。规则类别仍需独立人工核验，尤其 bash 命令意图、重建 span 缺失和同一响应内多调用的序列化。没有把“查询后修改”“exit0”直接赋予语义验证成功标签。

真实证据反例仍保留：`{c['success']['task_group']}` 同一框架、不同模型的对照；成功轨迹先遇到缺失 repro_app 的设置错误，改写复现脚本后 returncode=0，但输出仍为 `Assertion failed: f is not in d`。恢复了执行/复现能力不等于缺陷已修复，也不能断言这就是另一条轨迹的失败根因。

## 7. AgentTrace Explorer 已实现的功能与范围

代码：explorer/dist/index.html、styles.css、app.js；无外部前端依赖或 CDN。数据由 final_export.py 生成，**真实10,038条、303模式，合成样本为0；方法图库中的半合成验证图单独标记**。

1. **全局行为图谱**：按 benchmark/model/harness/outcome 筛选，动作节点、logged direct-follow 转移及实际轨迹列表联动。图是日志邻接，不是因果工作流。
2. **上下文模式库**：搜索、family、完整 CAB/简单调整排序；全局与部分调整效应、不确定性、内部复现、覆盖领域及实际命中案例。筛选只限制示例，不假装重新拟合已发表效应；子群统计单独标注。
3. **可比较轨迹检索**：严格同任务+同模型（框架可变）或同任务+同框架（模型可变），选择相反结局；动作时间线、模式命中和 LLM 步号可定位。绝不虚构完全固定三因素重复。
4. **原始证据定位**：本地 API 可读取全部原始 chat/span 和工具记录；工具→规范化调用步仅通过 span ID 映射，不靠时间猜测。展示快照有明确截断/脱敏标记、匹配置信度及来源行信息。

本地完整服务：

```bash
cd AgentTrace
PYTHON=../final/.venv/bin/python ./scripts/run_explorer.sh
# http://127.0.0.1:8767
```

静态展示包包含 **{ex['snapshot_sessions']} 个**选定会话的有界脱敏快照，不含原始输入历史，最多120个工具记录/会话；正文与参数有截断，非SWE反馈正文不打包。完整原始证据通过本地服务获取，不能声称静态版对所有轨迹都提供原始全文。

研究数据和实际证据索引已核验；Node语法/真实数据DOM构建、两种比较约束、空状态、库中全部303条详情、gapped subsequence 命中、本地原始 chat/tool API、span-ID步号映射、快照有效性和非法会话拒绝均完成检查。**浏览器访问宿主不可用，未完成真实浏览器渲染、点击或移动端截图验收。** 源码路径测试不冒充浏览器端到端测试。

私有 Site 项目已创建，但自动审批拒绝了将派生研究数据/快照推送到远程仓库：未得到该导出目的地的明确授权。没有绕过拒绝，**在线版未发布、没有上传此研究包**；保留 .openai/hosting.json 以便获得明确授权后复用同一个项目，而不是重复创建。这个外部发布限制不影响本地系统和研究产物。

## 8. 最有价值的最终科研图与展示建议

图均保存矢量PDF、300DPI PNG和完整代码 final_figures.py：

- 01_unified_data_audit：标签语义与模型身份修正，为全部研究建立可信起点。
- 02_corrected_early_and_transfer：重跑早期基线、覆盖率和冷模型迁移，说明身份与分布的重要性。
- **03_common_direction_ranking**：相同候选/方向下的排名主结果，展示全部预定K和强简单基线。
- 04_incremental_value_and_count_control：完整CAB的有限增量、重新学习的无序强基线，防止夸大复杂/时序机制。
- **05_semisynthetic_identification_boundary**：受控混杂中何时有效、何时失效；“虚假线索也能复现”是最值得解释的科学结论。
- 06_pattern_scope_atlas：模式适用领域与无法估计区域，支持知识库浏览。
- **07_source_evidence_semantic_boundary**：真实日志反例，连接统计关联与可追溯诊断。

建议PPT主线：问题与全局相关陷阱 → 数据修正 → 简洁上下文方法/公平基线 → 真实留出结果 → 半合成边界反例 → 知识库与Explorer现场定位。Poster宜以图03、05和一条可点击真实案例为中心；不要堆算法列表，也不要只放最佳分类AUROC。

## 9. 局限、停止决定与最终方法口径

- 同一公开语料被反复探索，尚无外部封存确认集；当前所有“复现”均明确限定为内部任务留出。
- 637个任务不是10,038个独立样本；模型/框架/领域组合不平衡。三种子重叠、相关模式和多项描述性比较都限制显著性解读。
- 根模型修正基于源配置/根span一致性；动作仍为可解释规则抽象，不是独立人工语义金标。
- 两轴部分控制不能保证去掉模型与框架的联合混杂；完整CAB的标准误/一致性不是混杂检测器，半合成反例直接展示其失败。
- 真正重新学习的计数模式有竞争力；不再将全部收益归因于时序，也不为追求原创性扩大算法/调参。
- 第二阶段细反馈没有稳定增量；本阶段保留该负面证据，不重开大规模分类器/特征搜索。后续只有同一工作负载的语义验证金标或新的严格重复数据，才值得进一步投入。
- Explorer是证据分析系统，不输出自动根因判定、失败因果责任或已验证干预建议。视觉浏览器验收与在线发布分别受工具可用性和导出授权限制，不能标为已完成。

**最终口径：可解释的上下文调整模式挖掘 + 明确的统计/混杂边界 + 可定位真实证据。** 复杂评分保持为可对比选项，简单任务/双轴分层是不可缺少且常常足够强的基础。下一步以独立标注/外部确认及最终课程叙事为主，不再漫无目的扩大实验范围。

## 10. 复现入口与执行证据

```bash
cd AgentTrace
PYTHON=../final/.venv/bin/python ./scripts/run_final.sh
```

沿用现有 requirements.txt；本轮不需下载新数据或安装新实验依赖。核心重跑墙钟 {core['seconds']:.1f} 秒，最终排名 {mining['seconds']:.1f} 秒；半合成全部60个DGP组合/重复见 semisynthetic_dgp.json。各模块日志、全部预测、逐任务分数、bootstrap、候选库、数据谱系及派生快照均保留。

verify_final.py 验证统一标签与模型身份、原序列不变、真实任务隔离、共同方向训练期选择重现、前缀未来/测试标签扰动、合成结局不读取原标签、知识库每个命中、Explorer仅含真实数据及源文件哈希；check_explorer_api.py 和 explorer/check-ui.cjs 记录API及源码构建检查。原第一、二阶段成果没有覆盖。实验和系统目前已达到可审查、可离线复现的核心收敛状态。
'''
 (R/'FINAL_RESEARCH_NOTES.md').write_text(text);summary.to_csv(O/'final_method_summary.csv',index=False);sm.to_csv(O/'semisynthetic_summary.csv',index=False);early.to_csv(O/'early_summary.csv',index=False)
if __name__=='__main__':main()
