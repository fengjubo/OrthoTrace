# OrthoTrace: Audit-Driven Cross-Harness Representation & Fixed-Effect Deconfounded Behavioral Ranking for LLM Agents

**OrthoTrace** (SJTU AI3602 Data Mining Project) is an interpretable, deconfounded behavioral mining and diagnostic framework over **10,038 audited real LLM agent trajectories** spanning **6 benchmarks** (`AppWorld`, `BrowseComp+`, `SWE-bench`, `Tau2 Airline/Retail/Telecom`), **5 frontier models**, and **5 execution harnesses**.

> **Team Demo Handoff**: Looking to take over, polish, and run the live interactive Explorer Demo? Start directly with **[DEMO_HANDOFF.md](DEMO_HANDOFF.md)**.

---

## Key Contributions & Headline Results

1. **Data Audit & Cross-Harness Representation Alignment (`src/v2_probe/features_v2.py`)**
   - **Outcome & Identity Audit**: Corrected SWE-bench partial-score inflation (**92.0% → 61.1%** under strict `score == 1`, fixing 609 SWE-bench / 622 total outcome mismatches) and 482 root-model attribution errors.
   - **Zero-Leakage AST Unpacking**: Content-triggered Python AST parsing (with regex fallback) rescues **`smolagents_code`** tool recovery from **0.0% → 95.9%** (2,329 / 2,428 trajectories) using zero harness metadata.
   - **SWE-bench `code_other` 3-Way Semantic Split**: Decodes **81.4%** of 23,544 opaque shell commands into `code_exec_script` (41.1%), `code_inspect` (29.3%), and `code_diff` (11.0%).
   - **Cross-Harness Progression Primitives**: Adds 3 length-normalized, error-aligned execution progression primitives (`repeat_stagnation_rate`, `novel_target_ratio`, clean `error_stagnation_rate`).

2. **Fixed-Effect Contrastive Ranking (`FE-Ridge` / `Relaxed FE-Sparse` / `FE-XGBRanker`)**
   - Strictly convex within-task contrastive logistic objective absorbing `Benchmark × Model × Harness` confounding into train-only nuisance fixed effects $\boldsymbol{\eta}$ (discarded completely at test time for zero-metadata inference):
     $$\min_{\mathbf{w}, \boldsymbol{\eta}} \sum_{t} \sum_{(i,j)\in\mathcal{P}_t} w_{ij} \log\!\left(1 + \exp\big(-(\mathbf{w}^\top(\boldsymbol{\phi}_i - \boldsymbol{\phi}_j) + \eta_{c_i} - \eta_{c_j})\big)\right) + \lambda_1 \|\mathbf{w}\|_1 + \frac{\lambda_2}{2}\|\mathbf{w}\|_2^2 + \frac{\epsilon}{2}\|\boldsymbol{\eta}\|_2^2$$
   - **Model-Agnostic Plugin (`FE-XGBRanker`)**: Injects $\hat{\boldsymbol{\eta}}$ via 3-round block coordinate descent (`base_margin`) into nonlinear `XGBRanker`, lifting semi-synthetic Joint confounding Precision@4 from **0.000 → 1.000** and achieving **#1** length-controlled cold transfer (`TH_len = 0.6624`).

---

## Core Experimental Results (3 Task-Disjoint Seeds: `4101 / 4102 / 4103`, Zero Leakage)

### 1. Semi-Synthetic Joint Confounding Stress Test (10 Reps, Precision@4)

| Method | No Confounding (`s = 0.0`) | Moderate Joint (`s = 1.5`) | Strong Joint (`s = 3.0`) | False Context@4 (`s = 3.0`) |
|---|---:|---:|---:|---:|
| Old Marginal CAB (Top-10) | 1.000 | 0.825 | 0.025 | 0.975 |
| Pooled LogReg (A2) | 1.000 | 0.900 | 0.000 | 1.000 |
| Native Task-Grouped XGBRanker | 1.000 | 0.075 | 0.000 | 1.000 |
| **FE-Ridge / Relaxed FE-Sparse (Ours)** | **1.000** | **1.000** | **1.000** | **0.000** |
| **FE-XGBRanker Plugin (Ours)** | **1.000** | **1.000** | **1.000** | **0.000** |

### 2. 3-Seed In-Distribution Concordance & Ladder Ablation (`mean ± std`)

| Group | Model | `TM` | `TH` | `TM_len` | `TH_len` | Avg `nnz` |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Old CAB (Top-10) | 0.5497 ± 0.0454 | 0.5831 ± 0.0199 | 0.5510 ± 0.0484 | 0.5779 ± 0.0186 | 10.0 |
| Baseline | Length-Only | 0.5156 ± 0.0097 | 0.5375 ± 0.0232 | 0.4988 ± 0.0315 | 0.5192 ± 0.0222 | 1.0 |
| Baseline | FE-Ridge (Unordered Multiset ≤3) | 0.6483 ± 0.0156 | 0.6497 ± 0.0069 | 0.6243 ± 0.0250 | 0.6590 ± 0.0397 | 185.7 |
| Baseline | Native XGBRanker (v2, non-deconfounded) | 0.6952 ± 0.0172 | 0.7564 ± 0.0051 | 0.6824 ± 0.0208 | 0.7665 ± 0.0338 | 289.3 |
| Baseline | FE-XGBRanker (v2, 3-round BCD) | 0.6519 ± 0.0224 | 0.6652 ± 0.0308 | 0.6500 ± 0.0361 | 0.6764 ± 0.0468 | 245.7 |
| Ablation | A0 (`v1` motifs + LogReg) | 0.6554 ± 0.0047 | 0.6634 ± 0.0274 | 0.6247 ± 0.0278 | 0.6492 ± 0.0147 | 292.3 |
| Ablation | A1 (`+ v2` AST & split + LogReg) | 0.6687 ± 0.0113 | 0.6868 ± 0.0166 | 0.6426 ± 0.0141 | 0.6816 ± 0.0171 | 412.3 |
| Ablation | A2 (`+ 3` primitives + LogReg) | 0.6678 ± 0.0149 | 0.6942 ± 0.0189 | 0.6366 ± 0.0183 | 0.7054 ± 0.0187 | 415.3 |
| **Main** | **FE-Ridge (Ours)** | **0.6570 ± 0.0072** | **0.6642 ± 0.0170** | **0.6520 ± 0.0255** | **0.6813 ± 0.0051** | 415.3 |
| **Sparse** | **Relaxed FE-Sparse (`\|S\|=30`, Ours)** | **0.6060 ± 0.0166** | **0.6250 ± 0.0166** | **0.6029 ± 0.0084** | **0.6208 ± 0.0126** | **30.0** |

### 3. 3-Seed Leave-One-Harness-Out (LOHO) Cold Transfer (4 Held-Out Harnesses)

| Model | `claude_code` | `openai_solo` | `smolagents_code` | `tool_calling` | **4-Harness Mean `TH`** | **4-Harness Mean `TH_len`** |
|---|---:|---:|---:|---:|---:|---:|
| A2 LogReg | 0.5676 / 0.6589 | 0.5997 / 0.6262 | 0.5733 / 0.5907 | 0.5585 / 0.5347 | 0.5748 ± 0.0353 | 0.6026 ± 0.0104 |
| Native XGBRanker | 0.6342 / 0.6833 | 0.6803 / 0.6976 | 0.5795 / 0.6187 | 0.5892 / 0.5845 | 0.6208 ± 0.0059 | 0.6460 ± 0.0104 |
| **FE-XGBRanker (Ours)** | 0.6057 / 0.6864 | **0.6890 / 0.7337** | 0.5847 / 0.6100 | 0.5981 / 0.6195 | 0.6194 ± 0.0320 | **0.6624 ± 0.0314** |
| **FE-Ridge (Ours)** | **0.6492 / 0.7054** | 0.6588 / 0.6927 | **0.6229 / 0.6267** | 0.5873 / 0.5947 | **0.6295 ± 0.0267** | **0.6549 ± 0.0161** |
| Relaxed FE-Sparse (`\|S\|=30`) | 0.6116 / 0.6333 | 0.6519 / 0.6767 | 0.5733 / 0.5581 | **0.6005** / 0.6051 | 0.6093 ± 0.0196 | 0.6183 ± 0.0074 |

- **27 Zero-Conflict Stable Rules**: Across all 3 seeds, `Relaxed FE-Sparse (|S|=30)` discovers **27** behavioral rules selected in $\ge 2/3$ seeds with **0 sign conflicts** (10 selected in 3/3 seeds, 17 in 2/3 seeds). See full report in [`results_v2_final/summary.md`](results_v2_final/summary.md).

---

## Quickstart: Run the Interactive Demo (Out-of-the-Box)

**Online demo:** [OrthoTrace Explorer](https://orthotrace-demo.pages.dev/#view=v2), hosted on Cloudflare Pages. The online version includes all trace summaries and bundled evidence snapshots; the optional full-Parquet API is local-only.

The interactive Explorer (`explorer/dist/`) has **zero npm/CDN dependencies** and bundles all 10,038 trace summaries, 27 v2 stable rules, 5 curated `smolagents_code` AST before/after comparisons, and 27 offline evidence snapshots:

```bash
git clone https://github.com/fengjubo/OrthoTrace.git
cd OrthoTrace
./scripts/start_demo.sh
# Open http://127.0.0.1:8767/#view=v2
```

Verify UI integrity (zero JS errors):
```bash
node --check explorer/dist/app.js && node explorer/check-ui.cjs
```

---

## Reproducing Full Experiments from Raw Data

Raw HuggingFace Parquet archives (`~1.2 GB`) are excluded from git; pinned commits & SHA256 manifests live in `references/*_api.json` and `data/manifest*.json`.

```bash
pip install -r requirements.txt

# 1. Download raw Exgentic traces (canonical + full)
python3 scripts/download.py
python3 scripts/download.py --full

# 2. Build audited canonical dataset (data/final/traces.jsonl)
./scripts/run_final.sh

# 3. Run OrthoTrace v2 3-seed official benchmark + LOHO + Prefix-K + stable rules
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/v2_probe/run_3seed_final.py

# 4. Regenerate A1 Poster figures (figures_poster/) & Explorer v2 payload
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/v2_probe/make_poster_figures.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/v2_probe/build_explorer_v2_data.py
```

---

## Repository Structure

```text
OrthoTrace/
├── README.md                              # Project overview & main results
├── DEMO_HANDOFF.md                        # Teammate handoff & Demo polish guide
├── requirements.txt                       # Python dependencies
├── configs/                               # Experiment protocol configs
├── src/
│   ├── prepare.py, analyze.py, ...        # Audited ingestion, splitting & base utilities
│   ├── final_semisynthetic.py             # Controlled Task/Joint confounding DGP
│   └── v2_probe/
│       ├── features_v2.py                 # AST unpacking, code_other 3-way split, 3 primitives
│       ├── fe_sparse.py                   # Convex FE-Ridge / FE-ElasticNet / Relaxed FE-Sparse
│       ├── fe_xgb.py                      # Model-agnostic FE-XGBRanker (base_margin BCD)
│       ├── run_3seed_final.py             # Official 3-seed main / LOHO / Prefix-K / stable rules
│       ├── make_poster_figures.py         # Generates 4 A1 Poster figures (PNG + vector PDF)
│       └── build_explorer_v2_data.py      # Builds explorer/dist/data/v2_demo.json
├── results_v2_final/                      # Official 3-seed summary.json & summary.md
├── results_v2_probe/                      # Step 1 / 1.5 / 1.8 reports, audits & semi-synthetic CSVs
├── figures_poster/                        # 4 A1 Poster figures (300 DPI PNG + vector PDF)
├── explorer/                              # Interactive 5-view Visual Analytics Explorer
│   ├── dist/                              # Zero-dependency frontend (index.html, app.js, styles.css, data/)
│   ├── serve.py                           # Optional local Parquet raw-span API server
│   └── check-ui.cjs                       # Automated DOM & invariant check
└── scripts/
    ├── start_demo.sh                      # 1-command static demo launcher (no raw data needed)
    ├── run_explorer.sh                    # Local full-Parquet API launcher
    └── download.py                        # Pinned Exgentic dataset downloader
```

## Poster Figures (`figures_poster/`)

| Figure | Preview File | Summary |
|---|---|---|
| Fig 1 | `figures_poster/poster_fig1_audit_alignment.png` | 6-benchmark audited success (`SWE-bench 92.0% → 61.1%`), `smolagents_code` AST recovery (`0% → 95.9%`), `code_other` 3-way split |
| Fig 2 | `figures_poster/poster_fig2_deconfounding_ood.png` | Semi-synthetic `Joint` stress test (`1.000` vs `0.000`) & 3-seed LOHO cold transfer (`FE-Ridge` & `FE-XGB` #1) |
| Fig 3 | `figures_poster/poster_fig3_ablation_baselines.png` | 3-seed main table & ladder ablation (`TM / TH / TM_len / TH_len`) |
| Fig 4 | `figures_poster/poster_fig4_stable_rules.png` | Diverging chart of all 6 failure rules (+) & Top 8 success rules (-) across 3 seeds |
