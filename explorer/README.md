# OrthoTrace Explorer — 现场演示

在线地址：**https://orthotrace-demo.pages.dev/#view=v2**（Cloudflare Pages）。无需启动本地服务。

## Windows 启动

双击项目根目录 `Start Demo.cmd`，保持服务窗口打开。或在项目根目录运行：

```powershell
python -m http.server 8767 --bind 127.0.0.1 --directory explorer/dist
```

打开 http://127.0.0.1:8767/#view=v2 。无需 npm、CDN 或网络下载。

## 两分钟演示顺序

1. **AST 救活盲区**：从 `code_text` 到标准动作；切换 5 个真实样本，悬停或聚焦右侧调用可联动高亮原始函数。样本代码为导出的精选步骤，序列预览为截取的前缀。
2. **27 条稳定规则**：查看测试后变更审计规则；红色正权重表示失败关联，蓝色负权重表示成功关联。筛选失败、成功或 3/3 种子，点击卡片查看各种子权重和真实案例。行为关联不等同于因果效应。
3. **同任务成败对照**：固定 django-15315 任务和 tool_calling 框架，查看不同结局。
4. **溯源原始日志**：展示 Step 4 工具进程 exit 0、输出却为 Assertion failed 的语义边界。

首页研究图集可展开并放大 4 张 Poster。全量轨迹页支持搜索、顶部范围筛选、分页、离线日志筛选和摘要导出。URL hash 可保留当前筛选和案例。

## 数据与可用范围

- 10,038 条真实轨迹摘要全部可搜索和浏览。
- 27 条 v2 稳定规则来自 `data/v2_demo.json`，与历史 v1 的 303 条上下文模式明确分开。
- 5 个真实 AST 解包对照样本，原始代码不经修改，仅增加语法着色。
- 27 份经过脱敏、截断的离线 OpenTelemetry 日志快照。未打包日志的轨迹显示来源和动作摘要，不会伪造完整日志。
- 此项目副本未包含全量原始 Parquet 数据。

若已另行准备原始数据、处理后的工具记录和 pyarrow，可运行 `python explorer/serve.py`，并访问 `http://127.0.0.1:8767/?mode=local#view=v2` 启用完整原始日志 API；缺失时仍可回退到已有静态快照。

## 检查

```powershell
node --check explorer/dist/app.js
node explorer/check-ui.cjs
node explorer/check-demo.cjs
```

`check-ui.cjs` 保留原有图谱、模式、配对及证据检查。`check-demo.cjs` 覆盖 27 条规则、5 个 AST 样本原文一致性、规则筛选、402 页全量唯一轨迹覆盖、27 份离线日志和缺失日志回退。

所有前端资源位于 `explorer/dist/`。原版 HTML/CSS/JS 备份位于 `explorer/.demo-backup/`。核心算法、定稿结果与原始 JSON 数据未修改。

## 更新线上版本

在 Cloudflare 控制台进入 **Workers & Pages → orthotrace-demo → Create a new deployment**，选择 Production，上传 `explorer/dist/` 文件夹或其内容的 ZIP，然后部署。ZIP 根目录必须直接包含 `index.html`、`app.js`、`styles.css`、`assets/` 和 `data/`。

当前使用 Direct Upload，不会随 GitHub 提交自动更新。线上部署为纯静态版本，数据可用范围如上；无需上传原始 Parquet、Python 服务或整个仓库。
