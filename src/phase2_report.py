from phase2_common import *
def table(d):
 def fmt(v):return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))
def main():
 a=json.loads((O/'pattern_audit_counts.json').read_text());f=json.loads((O/'feedback_counts.json').read_text());s=json.loads((O/'experiment_summary.json').read_text());e=pd.read_csv(O/'ranking_evaluation.csv');c=pd.read_csv(O/'common_direction_evaluation.csv');allm=pd.concat([e,c]);m=allm[(allm.tag=='no_terminal')&(allm.k==10)].groupby('method')[['direction_replication','robust_replication','task_model_concordance','task_harness_concordance']].mean().reset_index();g=pd.read_csv(O/'matching_feasibility.csv');boot=pd.read_csv(O/'ranking_paired_bootstrap.csv');cb=pd.read_csv(O/'common_direction_bootstrap.csv');inc=pd.read_csv(O/'feedback_increment_bootstrap.csv');order=pd.read_csv(O/'order_constraint_ablation.csv');cases=json.loads((O/'evidence_cases.json').read_text());case=cases[0];tr=pd.read_csv(O/'no_terminal_agent_actions_3101_train_patterns.csv');te=pd.read_csv(O/'no_terminal_agent_actions_3101_test_patterns.csv');sel=pd.read_csv(O/'no_terminal_agent_actions_3101_selection.csv');ix=sel[(sel.method=='cab')&(sel.k==10)].candidate.astype(int);patterns=tr.iloc[ix][['family','pattern','tm_delta','th_delta','context_consistency','n_domains','cab_score']].copy();patterns['test_tm_delta']=te.iloc[ix].tm_delta.to_numpy();patterns['test_th_delta']=te.iloc[ix].th_delta.to_numpy()
 smallboot=boot[(boot.tag=='no_terminal')&(boot.k==10)&(boot.context.isin(['task_model','task_harness']))&(boot.baseline.isin(['global_or','adjusted']))][['seed','context','baseline','delta','ci_low','ci_high']]
 fine=e[(e.tag=='feedback')&(e.k==10)].groupby(['representation','method'])[['direction_replication','task_model_concordance','task_harness_concordance']].mean().reset_index();fine=fine[fine.method.isin(['global_or','adjusted','cab'])]
 txt=f'''# AgentTrace — PHASE 2: Context-Aware Behavioral Pattern Mining

日期：2026-11-24。沿用同一个工程和第一阶段候选生成器；第一阶段数据、结果和研究记录保留，新增代码在 src/phase2_*.py，结果和图分别在 results_phase2/、figures_phase2/。不开发前端或 PPT，不调用付费 API，不使用 GPU，不重新运行 Agent。

## 1. 本阶段最重要的结论

1. **严格 Task×Model×Harness 匹配在现有语料中不可识别。** 修正模型元数据后，没有重复键，而不是“没有显著效应”。不能声称在相同三要素下证明了某个失败机制。
2. **上下文调整非常必要。** 对已有 318 个候选，原序列在修正模型后有 {a['original_sequence'].get('reversed',0)} 个点估计方向反转、{a['original_sequence'].get('weakened',0)} 个减弱。普通全局 OR 的排序很难转化为可比较条件下的诊断依据。
3. **CAB 提供稳定性筛选与拒绝机制，但不是新 SOTA 因果算法。** 排除 finish 后，top-10 模式三次任务留出均复现方向，配对区分能力超过全局 OR；与简单的分层效应排序接近，不能夸大复杂评分的额外收益。
4. **反馈细化没有稳定正增量。** 已完成同队列、同划分、同排名算法的对比和 ID-only 敏感性；真实日志展示 exit 0 也可能伴随断言失败文本。应优先提高语义/工作负载匹配质量，停止堆分类器。

## 2. 可行性审计与新的数据问题

### 2.1 482 条模型身份不一致；147 个“严格混合组”消失

full corpus 根 invoke_agent 的模型与配置路径相互印证，但有 **{a['model_mismatch']} 条**与聊天版 model 元数据不一致，全部涉及 τ²。原先看似相同任务/模型/框架的重复，来自 Gemini 被标为 GPT-5.2 等身份问题。例：`b5a77c7ce6b0_7b20a7e1` 的配置路径为 Gemini，根节点模型也是 Gemini，聊天版 span 的模型却为 GPT-5.2。

**重要澄清：不是已证实的用户模拟文本混入。** 对这些聊天版记录，实际输出角色检查得到 assistant，而不是 user。full corpus 确实包含 GPT 用户模拟器，但不能据此断言聊天版保留了其行为。本阶段确认的是身份元数据错配，不进一步臆测上游生成过程。每条差异及原始定位见 model_identity_disagreements.csv；角色否定性检查见 legacy_role_check.csv。

原队列 10,038 条、637 个任务，按 score==1 定义成功。匹配审计：

{table(g)}

因此我们采用两种**部分匹配**，分别研究同任务同模型但框架可变、同任务同框架但模型可变的差异。二者都一致，仍不等于同时控制了所有三要素，更不等于因果效应。原始任务是划分和不确定性计算单位。

### 2.2 已有 318 个模式的系统审计

使用原候选字符串，不以新发现替换旧模式。分类依据是任务×模型内失败减成功的支持度差，相对于 pooled 差的变化；稳定仅指方向和幅度点估计，不代表显著或根因。

|Sequence|Stable point|Weakened|Reversed|Unidentified|
|---|---|---|---|---|
|Original, corrected model|{a['original_sequence'].get('stable_point',0)}|{a['original_sequence'].get('weakened',0)}|{a['original_sequence'].get('reversed',0)}|{a['original_sequence'].get('unidentified',0)}|
|Full assistant stream|{a['role_corrected'].get('stable_point',0)}|{a['role_corrected'].get('weakened',0)}|{a['role_corrected'].get('reversed',0)}|{a['role_corrected'].get('unidentified',0)}|

“减弱”定义为同方向且调整后绝对效应不足 pooled 的一半；“反转”为点估计异号；有效任务不足 5 时标记不可识别。定义和全部逐模式效应在 references/phase2/PROTOCOL.md 及两个 legacy_318_*_audit.csv。全量模式—轨迹 membership 有 {a['presence_changed']:,} 处变化；这包含观测粒度、无输出 API 错误及文本/工具表示差异，不能全归因为数据错误或 simulator 污染。

### 2.3 调用—参数—反馈的匹配质量

完整工具 span 共 **{f['tools']:,}**，其中 {f['by_link']['id']:,} 个通过唯一 ID 连接到 Agent 调用，{f['by_link']['signature_unique']:,} 个通过唯一工具名＋完整参数签名连接，{f['by_link']['unmatched']:,} 个不强行归属。注意分母是所有工具 spans，其中还含不可归属或其他角色的执行，不是 Agent 调用召回率。分领域/框架的分母、参数及结果完整性见 feedback_quality.csv 和 extraction_coverage.csv。

全工具记录的反馈状态：{json.dumps(f['by_feedback'],ensure_ascii=False)}。这些也是日志层统计，不是 Agent 任务错误率。已连接记录才参与细特征；未知/缺失不视作成功。不用“error”关键词检索标注工具失败，而用结构化验证字段、错误标志和 exit code。认证 token/密码不参与参数重复比较。

已连接记录的参数缺失为 0；928 个带不可恢复结果标志的已连接 span 均实际标记 missing，未当作成功反馈。匹配可靠性有限，故以 ≥5 个 Agent 调用且 ≥80% 可连接调用的 **{s['feedback_rows']:,} 条、{s['feedback_tasks']} 个任务**作为精细特征队列；两个表征完全同队列比较，并做仅 ID 匹配加标签的敏感性。该子样本是质量筛选队列，结论不能外推所有轨迹。

## 3. 方法：Context-Aware Behavioral ranking（CAB）

### 3.1 方法来源与增量范围

已阅读近期原文的方法章节：[AgentDiagnose, EMNLP 2025 Demo](https://aclanthology.org/2025.emnlp-demos.15/)、[TraceElephant, ACL 2026 Long](https://aclanthology.org/2026.acl-long.912/)、[Interpretable Subgroup Drifts, KDD 2025](https://doi.org/10.1145/3690624.3709259)。分别借鉴过程诊断、完整观测及可定位证据、训练期子群发现与不确定性意识；没有复现其 judge、神经模型或漂移检测器。详细阅读范围和区别见 references/phase2/READING_NOTES.md，公开 PDF 和提取文本已保存。

复用 N-gram 与 singleton PrefixSpan：最大长度 3、训练轨迹支持度 5%、至少 10 条。主要改进是模式评价与拒绝，不发明另一个枚举器。

### 3.2 两种可识别分层，任务等权

对模式 p，在每个混合结局分层内计算：

`d_g(p) = mean(present | failure, g) − mean(present | success, g)`。

分别令 g=Task×Model 和 Task×Harness。先平均同任务内各分层，再对原始任务等权平均，得到 delta_TM 和 delta_TH；标准误按任务而非轨迹计算。零对比保留，不因其不利而移除。有效支持度为有结局差异且有模式存在差异的任务数。

`L = max(0, min(|delta_TM|−1.96 SE_TM, |delta_TH|−1.96 SE_TH))`

`CAB = L × C × log(1+min effective tasks) / log(1+training tasks)`。

两种方向必须相同、各至少 20 个有效任务；C 是至少 3 个可估计 Benchmark×Model / Benchmark×Harness 子群中的方向一致率，各子群至少 5 个有效任务，C≥0.6。达不到就不填满 top-K。对每个模式同时报告覆盖领域数，区分只在某些上下文有效和更广泛稳定。L 是排序惩罚，不是经过数据挖掘后的同时置信保证。

### 3.3 公平比较、拒绝和泄漏边界

所有方法同候选、同支持度、同划分、同 K=5/10/20、同 Jaccard>0.9 冗余抑制。比较 support、global_or、adjusted（仅调整效应幅度）、cab_no_consistency 和 CAB。额外 support_ctxdir/global_or_ctxdir 保持原排序但采用 CAB 相同的分层方向，区分方向校准和排序本身。

三次 75/25 原始任务留出 seed=3101/3102/3103。模式生成、去重、排序和方向只看训练任务；测试不补候选、不重新排名。此前已经探索过同一语料，故本阶段是**内部任务留出重分析，不是外部未触碰确认集**。pilot 后加强了不可估计分层处理、Agent 历史隔离、每调用一个复合符号、共同方向基线和顺序约束消融；未围绕测试分数调支持阈值或 CAB 系数。

早期代码曾误把完全固定 Task×Model×Harness 的不可估计子群用于一致性，导致全部拒绝；该实现按审计逻辑修正，保留诊断汇总于 results_phase2/diagnostics/，不用作科学负面结果。当前可重建结果和验证日志才是主结果。

## 4. 主实验：排除终止线索后仍能发现可迁移关联

主队列有 ≥3 个可观察 assistant chat、明确根模型：**{s['primary_rows']:,} 条、{s['primary_tasks']} 个任务**。不同于第一阶段的 chat/API 事件流，因此不把阶段间数字变化解释为纯算法改进。

“方向复现”要求训练方向同时匹配两个测试分层点估计、测试中各至少 5 个有效任务，除以请求 K；不是 10 个独立因果发现。更严格的 robust_replication 还要求两种测试效应的绝对值都超过 1.96 SE，但也未做挖掘后多重推断校正。

应用指标是**轨迹对 concordance**：同任务同模型或同任务同框架内，失败轨迹风险高于成功的比例，平分 ties，然后任务等权。0.5 为无区分，不是常规独立样本分类 AUROC。风险只是模式存在性×训练方向的均值，没有训练分类器。

以下为排除 finish 候选、top-10 的三次划分均值：

{table(m)}

**最稳妥的解释**：全局频率/OR 不是好的可比较条件诊断准则；分层效应本身带来主要收益。CAB 的不确定性/一致性机制提供可审计筛选与拒绝，但 top-10 并没有稳定超过简单 adjusted。图 02 展示全部预定 K；不能只选 CAB 更好的 K=20 宣称普遍领先。

CAB 相对 global_or 和 adjusted 的逐划分、任务 bootstrap 配对差（nofinish/top10）：

{table(smallboot)}

这些区间按测试任务重采样，未重新拟合训练模式库；多个对比未作 multiplicity correction，种子间也不是独立新数据。图中的三划分范围不是置信区间。全部配对任务分数均保留。

### 4.1 哪些模式值得分析？

seed3101、nofinish/CAB 的 top-10，展示训练效应、上下文覆盖与固定库的测试效应：

{table(patterns)}

多数为 **read–search 的交替/扩展检索模式**，在可比较部分条件下与较低失败支持度相关，而不是简单“错误更多”。负数表示成功轨迹更常包含。模式彼此仍相关，不能把多个近似序列包装成多个独立机制。只能把它们当作跨任务复现的诊断描述，不能推断多调用搜索必然提高成功率。它们依赖工具类别规则，尚需人工核验。

### 4.2 长度与时序是否解释结果？

增加相同 task/model 或 task/harness 内的 floor(log2(assistant chat 数)) 分箱，图 04 和 ranking_evaluation.csv 报告结果及有效任务数量。长度是执行后变量，只用于回顾性敏感性，不声称因果控制，也没有早期预测。

固定同一训练模式库，测试时把顺序匹配替换为相同动作次数的无序 multiset 匹配：

{table(order[order.method=='cab'])}

部分划分支持顺序约束具有增量，但并非每种上下文/划分区间都排除 0。该实验是固定库的顺序约束消融，**不是重新训练的最优无序模式基线或随机化检验**。不能据此否定行为频率的价值。

## 5. 精细反馈：已实际验证，收益不稳定

每个真实调用仍是一个事件；把 ERROR、SAME、CHANGED、EXIT0_RECOVERY、READ_AFTER_MODIFY 合成单一符号，避免同一调用内多个标签产生虚构时间先后。参数修改/重复只比较已连接 Agent 调用历史，不混入不可归属工具 span。EXIT0_RECOVERY 只是“之前同工具明确错误，下一次返回 0”的操作性名称，不保证同一脚本、同一实体或同一失败根因已修复。

同一精细队列 top-10 的均值（ID-only 仅 seed3101，不与三种子均值等量比较）：

{table(fine)}

反馈−动作基线的逐任务配对区间见 feedback_increment_bootstrap.csv 和图 05。多数包含 0，有的为负；不能声称参数/错误恢复标签已经提升诊断质量。原因可能包括链接覆盖选择偏差、签名匹配弱于 ID、错误标记跨域语义不同、同一通用 bash 工具承载完全不同工作，以及复合符号降低支持度。**停止扩充分类器和调参**；先改进工作负载级反馈语义。

## 6. 可核查的真实成功—失败对照与检索用途

已保存 3 个 source-backed 对照，不声称人工金标根因。代表案例：任务 `{case['success']['task_group']}`，同一 `{case['success']['harness']}`，成功 `{case['success']['model']}`、失败 `{case['failure']['model']}`（模型不同，不能说严格三因素匹配）。

成功会话 `{case['success']['session_id']}` 的脚本 `{case['shared_script_files'][0]}` 首先遇到 `ModuleNotFoundError: No module named 'repro_app'`、returncode=1；随后修正复现脚本配置，returncode=0，但输出仍有 `Assertion failed: f is not in d`。它展示的是**恢复了复现能力，不是已经修好了任务缺陷**。最终 score=1 来自 benchmark 的完整评估，不能用中途 exit0 代替。失败对照也存在脚本配置/测试错误，时间线保留全部可连接事件；没有把二者错误数差异断言为失败根因。

每个证据包含 span_id、call ID、匹配方式、参数、反馈路径、原始文件/row group/行。evidence_cases.json 保存完整摘录；图 06 负责呈现“局部执行成功≠语义正确”的边界。第二个 Django 案例还显示重复建表报错到复现查询可执行，但仍只作局部过程证据。

训练选出的 nofinish/CAB 模式已在测试任务中建立 **200 条示例索引**（每模式最多 20），支持可定位的同类轨迹浏览，而不是另一个预测器：

```bash
cd AgentTrace
../final/.venv/bin/python scripts/trace_evidence.py --pattern 'search > read > read'
../final/.venv/bin/python scripts/trace_evidence.py --session {case['success']['session_id']} --span {case['success_error']['span_id']}
```

索引只是确定性模式检索原型，没有人工相关性标签，不报告虚构的检索准确率或根因定位分数。

## 7. Figure 的论证职责

所有新增图都为英文、白底、统一字体，PDF 矢量和 300 DPI PNG，代码 phase2_figures.py：

1. 01_feasibility_and_confounding：为什么不能做伪严格匹配；318 个模式的混杂敏感性。
2. **02_ranking_replication_no_terminal**：固定库新任务复现＋配对诊断，展示全部 K 和强基线。
3. 03_fixed_library_heldout_effects：同一训练选定库的测试效应和任务标准误。
4. 04_terminal_and_length_controls：排除 finish、长度分箱后的边界。
5. 05_feedback_increment：精细反馈的负面结果及不确定性，不掩盖失败方向。
6. **06_raw_evidence_not_root_cause**：原始日志证据、配对条件和 exit0 反例。
7. 07_order_constraint_ablation：时序信息增量的适用范围，不用漂亮序列图代替验证。

## 8. 局限、下一阶段和展示主线

当前最扎实的贡献组合是：**真实语料身份审计 → 任务等权的上下文敏感性 → 可拒绝的双轴模式排序 → 新任务配对诊断 → 原始反馈反例**。它比“换一个分类器提高几个点”更完整，也有明确的数据挖掘方法增量；但 CAB 未稳定优于简单 adjusted，严格匹配仍不可识别，不能夸大成通用因果诊断算法。

下一阶段优先：

- 先分层人工核验 retrieval 规则和 top 模式，尤其同一通用 bash 工具是否被错误抽象；建立少量独立标注与一致性数据。
- 获得真正同 Task–Model–Harness 的重复运行或带重复种子的公开语料。现有数据不能靠更复杂统计补出未观测对照；不建议为课程项目大规模付费重跑。
- 把 bash 命令的文件/测试目标、returncode、断言输出关联到相同工作负载；将“成功复现错误”与“修复后验证通过”区分，再决定是否重做细反馈实验。
- 外部新数据或后续封存任务作为确认集；本阶段协议和参数冻结后，先复现简单 adjusted，再检验 CAB 的最小附加价值。
- 保持少量主发现，不加无依据聚类、复杂前端或模型训练。展示时重点用图 01、02、06，辅以图 04/05 说明有效性边界。

## 9. 复现与交付状态

从 AgentTrace 运行 `PYTHON=../final/.venv/bin/python ./scripts/run_phase2.sh`，全程离线使用现有原始数据。无需新运行依赖，沿用 requirements.txt；PDF 阅读依赖只装在临时路径，不是实验依赖。主排名实验在本地 CPU 上的墙钟耗时 {s['seconds']:.1f} 秒，另有全量抽取、审计、附加控制和绘图，运行记录在 results_phase2/。

verify_phase2.py 已验证解析错误规则、手算条件对比、链接一对一、相同事件数、根模型键唯一、任务隔离、训练候选/选择重现及原始数据哈希。第一阶段结果和源数据未覆盖。详细可执行定义见 references/phase2/PROTOCOL.md，参数及补充控制见 configs/phase2.json。所有不利结论、CI 跨零和已拒绝实现的诊断记录均保留。
'''
 (R/'PHASE2_NOTES.md').write_text(txt);m.to_csv(O/'main_no_terminal_summary.csv',index=False);allm.groupby(['tag','representation','method','k']).mean(numeric_only=True).reset_index().to_csv(O/'all_ranking_summary.csv',index=False)
if __name__=='__main__':main()
