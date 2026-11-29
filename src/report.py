from analyze import *
def table(df):
 def f(v):return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
def main():
 summary=json.loads((OUT/'run_summary.json').read_text());audit=json.loads((OUT/'span_field_audit.json').read_text());labels=pd.read_csv(OUT/'label_audit.csv');e=pd.read_csv(OUT/'early_metrics.csv');d=pd.read_csv(OUT/'patterns_discovery.csv');v=pd.read_csv(OUT/'patterns_holdout.csv');c=pd.read_csv(OUT/'patterns_controls.csv');ci=pd.read_csv(OUT/'ablation_cluster_ci.csv');trans=pd.read_csv(OUT/'cold_transfer.csv');supp=pd.read_csv(OUT/'support_sensitivity.csv')
 avg=e[(e.representation=='fine')&(~e.shuffle)].groupby(['k','feature'])[['auroc','auprc','f1','coverage','failure_prevalence']].mean().reset_index();au=avg[avg.k.isin([5,10])].copy();k10=ci[(ci.k==10)&(ci.contrast=='ordered_vs_shuffled')].iloc[0]
 auth=c[(c.pattern=='auth')&(c.family=='subsequence')].iloc[0];pat=d[(d.pattern=='auth > search > search')&(d.family=='subsequence')].iloc[0];ph=v[(v.pattern=='auth > search > search')&(v.family=='subsequence')].iloc[0]
 domain=trans[(trans.axis=='benchmark')&(trans.feature=='grams')];model=trans[(trans.axis=='model')&(trans.feature=='grams')]
 bench=pd.read_csv(OUT/'benchmark_summary.csv');models=pd.read_csv(OUT/'model_summary.csv');meta=pd.read_csv(OUT/'trajectory_metadata.csv');a=pd.read_csv(OUT/'action_counts.csv');cases=json.loads((OUT/'case_studies.json').read_text())
 text=f'''# AgentTrace — 第一阶段研究记录

日期：2026-11-24。所有数字来自实际执行；原始 CSV、预测、代码和源数据均保留。本阶段目标是可靠实证发现，不以调参后的最高分包装结果。

## 1. 实际数据与质量

下载 Exgentic chat-only v2 的全部 9 个分片，以及 full v2 的全部 9 个分片，分别约 232 MB 和 479 MB（十进制）。固定 commit 和每文件 SHA256 见两个 manifest。聊天版实际包含 **10,056 sessions、241,473 chat spans**；数据卡的 span 总数是 241,674，不能直接照抄。完整语料有 10,573 sessions，10,555 条有可恢复任务 ID。最终推断队列 **{summary['rows']:,} sessions、{summary['tasks']} 个原始任务、{summary['spans']:,} spans**，成功率 {summary['success_rate']:.2%}。另 18 条聊天轨迹缺少原始 task_id（各 τ² 领域 6 条），保留原始记录，排除出推断。

**最重要的审计发现：`success` 并不跨 benchmark 统一表示任务完成。** SWE-bench 源码把 harness 无报错定义为 success，而 resolved 决定 score；1,959 条中有 611 条 raw_success 与 score==1 不一致。Retail 还有 11 条不一致。主结果统一使用 score==1；AppWorld 部分完成计失败。这是可解释的“完全成功”目标，不能与原始字段混用。标签对照：

{table(labels)}

字段质量：input.messages 缺失 {audit.get('gen_ai.input.messages_null',0)} 个，output.messages 缺失 {audit.get('gen_ai.output.messages_null',0):,} 个（约 {audit.get('gen_ai.output.messages_null',0)/audit['spans']:.1%}），API error.type 非空 {audit['spans']-audit.get('error.type_null',0):,} 个。输入、输出未发现非法 JSON（缺失单独计数）。原始顶层 session_id、score、success、models 均无空值。非 API 错误 span 的缺失输出明确编码为 `missing_output`，不当作文本推理。聊天版会删除部分失败重试，因此 API 错误率不是完整系统可靠性。

任务统计（主实验队列，按原始 task_id 重算）：

{table(bench)}

模型统计：

{table(models)}

任务数量明显不等于轨迹数量；同题多模型/多 harness 运行高度相关。数据不是随机抽取现实世界 Agent 工作，而是有限 benchmark 与配置组合。

## 2. 已核实的研究依据与实现取舍

详见 [文献核实](references/LITERATURE.md)。MAST 原文支持从真实日志进行失败分类及案例审查，但其语义根因标签需要人工/LLM 判断，本项目没有把工具规则伪称为 MAST 自动复现。Talavera 的 Early Failure Detection 是 **2026 年硕士论文**，已核实机构页面和摘要；借鉴固定 K 前缀、可解释模式和跨领域验证，未声称完整复现其 BIDE+ 方法。

采用相邻 N-gram 与基于前缀投影的 singleton PrefixSpan（允许任意间隔），长度 1–3；按训练轨迹支持度 5%、最少 10 条筛选。通过训练支持集合完全一致去冗余；这是有长度上界的支持集合压缩，**不是 BIDE+ 或全局闭序列挖掘**。保留成熟、廉价、可核验的方法，不跑无依据的算法大扫荡。直接相邻转移矩阵借鉴 process-mining 事件日志视角，不声称因果工作流恢复。

## 3. 行为表征和可追溯性

结构化 tool name + arguments 决定读查询、搜索、认证、修改、结束、沟通、代码检查/修改/测试等细分类；粗分类合并 retrieval、code 等。规则不读取标签。保留其他工具、缺失输出和文本代码，以免把不同 harness 的可见性差异误认作行为差异。`code_text` 只表示输出含代码标记，不保证执行成功。完整规则在 `src/prepare.py`。

每个行为可定位到源 Parquet、row group、行、span_id、LLM 调用步数、输出 message/part。记录精确相邻重复调用与首次可见工具反馈数量；**没有**用字符串“error”冒充环境错误，也没有把 action 类别切换解释为语义策略切换。代码型 Agent 的实际意图仍有信息损失，这是后续人工核验重点。

## 4. 实际完成的实验

- 100 条顺序 pilot：验证解析、成本和原始映射；它不是随机代表性子集。随后处理全部分片。
- 模型、benchmark、harness 的规模、成功率、长度、行为组成和成功/失败相邻转移统计。
- 原始任务 75/25 划分（seed 2026）；仅训练集发现模式；独立任务集检查相同模式。发现/验证表分别保存。
- Fisher 检验 + 两个候选家族合并 BH，支持集合去重；任务级 bootstrap 及 CMH 控制；支持度 2%/5%/10% 敏感性。
- 三个固定种子 2026/2027/2028，K=3/5/10/20 的 Logistic Regression：prior、统计、Bag of Actions、N-gram、模式、融合、metadata、metadata+N-gram。没有根据测试集调超参。
- K=5 跨 5 模型及 6 benchmark 的冷身份、冷任务留出；细/粗表征、保频率乱序消融；400 次任务簇 bootstrap。
- 保存每条 seed-2026 测试预测、数据划分、所有分数和不利结果。首轮错误地把上游 success 直接当结局的结果单独存于 `results/upstream_success_diagnostic/`，已明确作废，不用于研究结论。

主挖掘共测试 {summary['pattern_tests']} 个候选，发现集 q<0.05 有 {summary['discovery_q05']} 个，验证集对同一候选校正后有 {summary['holdout_q05']} 个。**不能把这些数量当作独立科学发现数量**：模式仍相似、任务内行相关，Fisher/BH 的独立性条件不充分。任务簇 bootstrap 与控制分析比极小 p 值更有说服力。

## 5. 最有价值的发现

### A. 表面失败模式受到任务构成的强烈影响

训练集 `auth > search > search` 的失败/成功支持度为 {pat.fail_support:.1%}/{pat.success_support:.1%}，OR={pat.odds_ratio:.2f}；在独立任务验证中 OR={ph.odds_ratio:.2f}。但它主要涉及需要登录、多应用操作的领域，不能直接解释为“认证后搜索导致失败”。

`auth` 在完整队列的 pooled OR={auth.pooled_full_or:.2f}，控制原始任务后的 CMH OR={auth.task_cmh_or:.2f}（{int(auth.task_strata)} 个有效任务分层），方向反转。加入任务×模型×长度分箱后 OR={auth.joint_cmh_or:.2f}，仅 {int(auth.joint_strata)} 个有效分层。后者稀疏，不能宣称稳定因果效应。**这是混杂敏感性的证据，而不是认证好/坏的通用结论。** 图 09 最适合讲清这个研究问题。

### B. 有限早期信号存在，但身份基线更强

以下为三个任务划分的均值。AUPRC 的正类是 failure，prior 的 AUPRC 等于当前可观测队列的失败率；F1 使用固定 0.5 阈值。

{table(au)}

metadata 只使用执行前已知的领域/模型/harness，没有读取未来。它通常超过纯行为基线；加行为后有一定增益。因此项目不能以行为 AUROC>0.5 就声称学到了通用失败机制。模式特征未稳定超过廉价 N-gram，也没有支持“大规模复杂模式挖掘必然更优”的结论。

K 增加时覆盖率下降，而且留下的任务更难，不能把曲线全部上升归因于获得更多历史。K=20 只有约三分之一的测试轨迹仍有这么多调用。部分轨迹在 K 时已经结束，因此当前 landmark 结果也不是提前报警节省 Token 的实测证据。

### C. 跨 benchmark 泛化很弱

K=5，N-gram 在 6 个冷领域上的 AUROC 为 {domain.auroc.min():.3f}–{domain.auroc.max():.3f}；冷模型为 {model.auroc.min():.3f}–{model.auroc.max():.3f}。完整结果：

{table(trans[['axis','heldout','feature','n_train','n_test','auroc','auprc']])}

这轮结果不支持领域通用失败检测器。合理解释包括行为字典和工具接口差异、harness 可见性差异、标签/目标差异及样本难度漂移。没有通过选取最佳迁移方向隐藏失败方向。

### D. 时序信息的价值并非在所有观察窗口稳定

保留频率、打乱前缀事件顺序。K=10 ordered−shuffled AUROC={k10.delta_auroc:.3f}，任务簇 95% 区间 [{k10.ci_low:.3f}, {k10.ci_high:.3f}]；其他窗口区间见下表。本消融只做一次 shuffle realization，并且进行了多项比较，不能宣称所有 K 都有可靠时序增益。细粒度在部分短窗口更好，但并非普遍规律。

{table(ci)}

支持阈值敏感性（同一训练划分）：

{table(supp)}

这只检查候选数量和已选模式保留情况，**不**等于已验证所有预测分数对支持阈值稳健。长度敏感性目前由分箱控制和不同 landmark 队列检查，尚无完整长度匹配设计。

## 6. 真实案例：相似粗行为不能解释不同结果

图 08 使用同一 AppWorld 任务、同一 Gemini 模型的两次真实执行（不同 harness）：任务要求在无网络的半小时散步中播放足够长的已下载 Spotify 歌单。会话 `{cases[0]['session_id']}` 得分 {cases[0]['score']}，`{cases[1]['session_id']}` 得分 {cases[1]['score']}。两者都查询下载歌曲与歌单，都调用 play_music(playlist_id=440)，最后 finish；粗行为几乎一致，结局却不同。

原始参数中可以看到分页查询和 finish 参数不同；但**没有足够证据把这些差异认定为根因**，也不能凭部分分数断言选错歌单。案例说明应继续引入参数、反馈与执行后状态验证，单靠粗类别序列不够。可用 trace_view.py 定位所有原始消息；案例图是说明性选例，不是匹配实验估计。

## 7. 无效方向、局限与停止决定

1. 原始 success 标签造成的漂亮结果不可用，已保存作废诊断并重跑；绝不混入主结果。
2. 仅按 session_id 隔离无法防同题泄漏，已在正式评估前改为完整语料 task_id；prompt hash 也未用作主分组。
3. 模式方法没有带来一致优势，暂不扩大算法数量或调参预算。
4. 跨领域成绩接近随机，停止包装通用在线监控系统，也暂不投入 Streamlit 前端。
5. 未进行聚类：现有行为强受领域/harness 影响，漂亮投影不足以证明新策略类型。未产生无意义聚类图。
6. 尚未实现环境反馈的结构化错误/恢复分类、语义根因人工金标、完整 BIDE+、外部数据集验证及策略干预。没有把未做的项目写成完成项。
7. 637 个任务仍有限；模型/任务/harness 设计不平衡。规则意图识别有偏差，单响应多调用的日志顺序不一定是环境时序。CMH 控制稀疏且未同时隔离 harness；后验长度控制也可能引入偏差。bootstrap 只反映测试任务采样，不覆盖训练重拟合不确定性。

## 8. PPT / Poster 推荐主线与 Figure

主线建议：“**从日志到可靠结论：标签语义、任务混杂和领域迁移，决定了行为模式能说明什么。**” 当前证据更适合严谨的实证分析项目，而不是宣称新的最优检测算法。

- 图 01：数据规模、修正成功率、长度；交代研究对象。
- 图 02–03：行为组成与转移；需注明是描述性 pooled 统计。
- 图 04：发现集/冷任务验证的判别支持度；不把小 p 值当作根因。
- 图 05：早期性能 + 覆盖率；务必一起展示。
- 图 06：粗/细与顺序消融；补充图 10 的不确定性。
- **图 07、09、10**：最适合主结论——冷领域失效、任务混杂、身份基线和时序增益边界。
- 图 08：相同任务的真实案例；说明抽象信息损失，连接下一阶段。

全部图为英文、白底，PDF 矢量 + 300 DPI PNG；代码位于 src/figures.py。图表对应主队列；完整原始数据规模由审计单独报告。图 04 为减少展示冗余，在 OR 的两个方向各取最多 6 个不同 action-set 的最低发现集 q 模式；统计表保留全部候选。

## 9. 下一阶段优先投入

1. **先做人工核验，而非更换分类器**：每领域/每 harness 分层抽样，核验动作意图、非 API 工具错误、跨调用重复与验证行为，记录双人一致性。
2. 从 full corpus 恢复工具调用—反馈关联，设计参数敏感行为：分页是否完整、修改后是否查询验证、失败后是否更换参数；对比纯类别序列。
3. 同领域内按原始任务和 harness 做更严格匹配/留出，检查任务内/模型内规律，减少 pooled 混杂。
4. 在训练数据内完成多次 shuffle 和支持度选择；保留新的独立评估集，避免在本阶段测试集上反复选择新假设。
5. 若领域内信号稳定，再以 AgentRx 做外部失败案例验证（只失败数据不能算二分类 AUROC），最后实现小型 Explorer。付费 judge、复杂深度模型和 Agent 重运行仍不是当前优先项。

## 10. 复现与审计入口

运行 `PYTHON=../final/.venv/bin/python ./scripts/run.sh`（在 AgentTrace 下），可离线重建数据、实验、bootstrap、图和本记录；初次下载用 --download。配置、环境版本、执行日志和原始预测均保留。脚本检查源文件哈希、PrefixSpan 与暴力枚举一致性、BH 和任务隔离。实际训练/分析耗时见 run_summary.json；预处理及完整执行日志见 results/final_run.log；执行中一次命名冲突已修正，经过验证的最终状态见 results/EXECUTION_NOTES.md 和 verification.log。没有 GPU 或付费 API 成本。
'''
 (R/'RESEARCH_NOTES.md').write_text(text)
 # Compact machine-readable aggregate for presentation reuse.
 avg.to_csv(OUT/'early_summary_three_splits.csv',index=False)
if __name__=='__main__':main()
