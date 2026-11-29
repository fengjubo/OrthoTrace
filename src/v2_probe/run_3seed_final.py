"""3-Seed Final Evaluation for AgentTrace v2 (seeds 4101, 4102, 4103).

Reuses `src/v2_probe/` modules exclusively; zero modification to `results_final/`,
`figures_paper/`, or `explorer/`. Saves outputs to `results_v2_final/summary.{json,md}`.

Fixed configuration (zero test leakage):
  - Feature set: v2 cleaned 410d (`mode="full_v2_clean"`), refitted strictly per train split
  - Contrastive pairs: `pair_mode="all_task"`
  - Semi-synthetic 10-rep stress test is NOT re-run (already completed in Step 1.5 / 1.8).
"""
import collections
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/v2_probe"))

from analyze import split
from phase2_common import evaluate_patterns, candidates, membership, paired_concordance
from final_mining import rank as old_rank
from diagnose_step1 import paired_concordance_detailed
from features_v2 import build_unified_event_cache_v15, V2FeatureExtractor
from fe_sparse import DEFAULT_LAMBDA2_GRID, FEElasticNetRanker, RelaxedFESparseRanker
from fe_xgb import FEXGBRanker
from run_step1_5_probe import eval_scores_full, fit_pooled_logreg, fit_xgb_ranker_cv

SEEDS = [4101, 4102, 4103]
BENCHMARKS = ["appworld", "browsecompplus", "swebench", "tau2_airline", "tau2_retail", "tau2_telecom"]
LOHO_HARNESSES = ["claude_code", "openai_solo", "smolagents_code", "tool_calling"]
PREFIX_KS = [5, 10, 20]

OOD_L2_GRID = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 1.0]
FAST_XGB_GRID = [
    dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
    dict(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5),
]

MAIN_MODEL_ORDER = [
    "Old CAB (Top-10)",
    "Length-Only",
    "FE-Ridge (Unordered Multiset <=3)",
    "Native XGBRanker (v2)",
    "FE-XGBRanker (v2)",
    "A0 (v1+LogReg)",
    "A1 (v2对齐+LogReg)",
    "A2 (v2+3原语+LogReg)",
    "FE-Ridge",
    "Relaxed FE-Sparse (|S|=30)",
]
LOHO_MODEL_ORDER = [
    "A2 LogReg",
    "Native XGBRanker",
    "FE-XGBRanker",
    "FE-Ridge",
    "Relaxed FE-Sparse (|S|=30)",
]
PREFIX_MODEL_ORDER = ["A2 LogReg", "Native XGBRanker", "FE-Ridge"]

DATA = ROOT / "data/final"
OUT = ROOT / "results_v2_final"
OUT.mkdir(parents=True, exist_ok=True)


def _mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), sd


def _fmt_ms(m, s):
    if np.isnan(m):
        return "—"
    return f"{m:.4f} ± {s:.4f}"


def _eval_old_cab(train: pd.DataFrame, test: pd.DataFrame):
    A = train.agent_actions.tolist()
    B = test.agent_actions.tolist()
    pats = [p for p in candidates(A) if "finish" not in p[1]]
    X = membership(A, pats)
    Z = membership(B, pats)
    a, _, _ = evaluate_patterns(train, X)
    ix, dirs = old_rank(a, X, "cab", 10)
    sc = Z[:, ix] @ dirs[ix] / max(1, len(ix))
    return eval_scores_full(test, sc, len(ix), "Old CAB (Top-10)")


def _eval_length_only(train: pd.DataFrame, test: pd.DataFrame):
    tr_len = train["n_spans"].to_numpy(dtype=np.float64)
    te_len = test["n_spans"].to_numpy(dtype=np.float64)
    tm_dir = np.mean(list(paired_concordance(train, tr_len, ["task_group", "model"]).values()))
    sign = 1.0 if tm_dir >= 0.5 else -1.0
    return eval_scores_full(test, sign * te_len, 1, "Length-Only")


def run_part1_main(df: pd.DataFrame, records: dict):
    """Part 1: 3-seed Main Table & Ablation + Relaxed FE-Sparse (|S|=30) weight collection."""
    per_seed_rows = []
    relaxed30_by_seed = {}
    seed_dims = {}

    for seed in SEEDS:
        tr_idx, te_idx = split(df, seed)
        train = df.iloc[tr_idx].reset_index(drop=True)
        test = df.iloc[te_idx].reset_index(drop=True)
        y_tr = train["failure"].to_numpy()

        # Fit extractors strictly on train
        ext_v1 = V2FeatureExtractor(mode="motifs_v1")
        X1_tr = ext_v1.fit_transform(train, records, standardize=False)
        X1_te = ext_v1.transform(test, records, standardize=False)

        ext_v2m = V2FeatureExtractor(mode="motifs_v2")
        X2m_tr = ext_v2m.fit_transform(train, records, standardize=False)
        X2m_te = ext_v2m.transform(test, records, standardize=False)

        ext_v2c = V2FeatureExtractor(mode="full_v2_clean")
        X2c_tr = ext_v2c.fit_transform(train, records, standardize=False)
        X2c_te = ext_v2c.transform(test, records, standardize=False)

        ext_ms = V2FeatureExtractor(mode="unordered_multiset_v2")
        Xms_tr = ext_ms.fit_transform(train, records, standardize=False)
        Xms_te = ext_ms.transform(test, records, standardize=False)

        seed_dims[str(seed)] = dict(
            n_train=len(train),
            n_test=len(test),
            v1=int(X1_tr.shape[1]),
            v2_motifs=int(X2m_tr.shape[1]),
            v2_clean=int(X2c_tr.shape[1]),
            unordered_multiset=int(Xms_tr.shape[1]),
        )

        # Baselines
        rows = [
            _eval_old_cab(train, test),
            _eval_length_only(train, test),
        ]

        fe_ms = FEElasticNetRanker(
            ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode="all_task", cv_folds=3
        ).fit(train, Xms_tr)
        rows.append(eval_scores_full(test, fe_ms.score(Xms_te), fe_ms.fit_info_["nnz"], "FE-Ridge (Unordered Multiset <=3)"))

        sc_xgb, nnz_xgb, _ = fit_xgb_ranker_cv(train, X2c_tr, X2c_te, seed=seed, fast=False)
        rows.append(eval_scores_full(test, sc_xgb, nnz_xgb, "Native XGBRanker (v2)"))

        fexgb = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", cv_folds=3, seed=seed).fit(train, X2c_tr)
        rows.append(eval_scores_full(test, fexgb.score(X2c_te), fexgb.fit_info_["nnz"], "FE-XGBRanker (v2)"))

        # Ablation & Main Models
        sc_a0, _, nnz_a0 = fit_pooled_logreg(X1_tr, y_tr, X1_te, seed=seed)
        rows.append(eval_scores_full(test, sc_a0, nnz_a0, "A0 (v1+LogReg)"))

        sc_a1, _, nnz_a1 = fit_pooled_logreg(X2m_tr, y_tr, X2m_te, seed=seed)
        rows.append(eval_scores_full(test, sc_a1, nnz_a1, "A1 (v2对齐+LogReg)"))

        sc_a2, _, nnz_a2 = fit_pooled_logreg(X2c_tr, y_tr, X2c_te, seed=seed)
        rows.append(eval_scores_full(test, sc_a2, nnz_a2, "A2 (v2+3原语+LogReg)"))

        fe_ridge = FEElasticNetRanker(
            ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode="all_task", cv_folds=3
        ).fit(train, X2c_tr)
        rows.append(eval_scores_full(test, fe_ridge.score(X2c_te), fe_ridge.fit_info_["nnz"], "FE-Ridge"))

        rel30 = RelaxedFESparseRanker(
            target_ks=[30], lambda2_screen=0.05, lambda2_refit_grid=DEFAULT_LAMBDA2_GRID,
            eps=1e-4, pair_mode="all_task", cv_folds=3,
        ).fit(train, X2c_tr)
        rows.append(eval_scores_full(test, rel30.score(X2c_te), rel30.fit_info_["nnz"], "Relaxed FE-Sparse (|S|=30)"))

        # Collect Relaxed FE-Sparse (|S|=30) non-zero weights for Part 4
        w30 = rel30.w_
        fnames = ext_v2c.feature_names_
        nz = sorted(np.flatnonzero(np.abs(w30) > 1e-8), key=lambda i: -abs(w30[i]))
        relaxed30_by_seed[str(seed)] = [
            dict(
                rank=k + 1,
                feature=fnames[i],
                weight=float(w30[i]),
                sign=(1 if w30[i] > 0 else -1),
                direction=("failure (+)" if w30[i] > 0 else "success (-)"),
            )
            for k, i in enumerate(nz)
        ]

        for r in rows:
            r["seed"] = seed
            per_seed_rows.append(r)

    # Aggregate 3-seed summary
    summary = []
    for m in MAIN_MODEL_ORDER:
        mrows = [r for r in per_seed_rows if r["model"] == m]
        rec = {"model": m}
        for metric in ["TM", "TH", "TM_len", "TH_len"]:
            mu, sd = _mean_std([r[metric] for r in mrows])
            rec[f"{metric}_mean"] = mu
            rec[f"{metric}_std"] = sd
        rec["nnz_mean"] = float(np.mean([r["nnz"] for r in mrows]))
        bench_tm = {}
        bench_th = {}
        for b in BENCHMARKS:
            bench_tm[b], _ = _mean_std([r["per_bench"]["TM"][b]["concordance"] for r in mrows])
            bench_th[b], _ = _mean_std([r["per_bench"]["TH"][b]["concordance"] for r in mrows])
        rec["per_bench_TM_mean"] = bench_tm
        rec["per_bench_TH_mean"] = bench_th
        summary.append(rec)

    return summary, per_seed_rows, relaxed30_by_seed, seed_dims


def run_part2_loho(df: pd.DataFrame, records: dict):
    """Part 2: 3-seed Leave-One-Harness-Out (LOHO) cold transfer across 4 main harnesses."""
    per_fold_rows = []
    for seed in SEEDS:
        tr_idx, te_idx = split(df, seed)
        train_base = df.iloc[tr_idx].reset_index(drop=True)
        test_base = df.iloc[te_idx].reset_index(drop=True)

        for h_val in LOHO_HARNESSES:
            tr_sub = train_base[train_base["harness"] != h_val].reset_index(drop=True)
            te_sub = test_base[test_base["harness"] == h_val].reset_index(drop=True)

            ext = V2FeatureExtractor(mode="full_v2_clean")
            X_tr = ext.fit_transform(tr_sub, records, standardize=False)
            X_te = ext.transform(te_sub, records, standardize=False)
            y_tr = tr_sub["failure"].to_numpy()

            preds = {}
            sc_lr, _, nnz_lr = fit_pooled_logreg(X_tr, y_tr, X_te, seed=seed)
            preds["A2 LogReg"] = (sc_lr, nnz_lr)

            sc_xgb, nnz_xgb, _ = fit_xgb_ranker_cv(tr_sub, X_tr, X_te, seed=seed, fast=True)
            preds["Native XGBRanker"] = (sc_xgb, nnz_xgb)

            fex = FEXGBRanker(
                n_rounds=3, eps=1e-4, pair_mode="all_task", param_grid=FAST_XGB_GRID, cv_folds=3, seed=seed
            ).fit(tr_sub, X_tr)
            preds["FE-XGBRanker"] = (fex.score(X_te), fex.fit_info_["nnz"])

            fr = FEElasticNetRanker(
                ridge_only=True, lambda2_grid=OOD_L2_GRID, eps=1e-4, pair_mode="all_task", cv_folds=3
            ).fit(tr_sub, X_tr)
            preds["FE-Ridge"] = (fr.score(X_te), fr.fit_info_["nnz"])

            rel30 = RelaxedFESparseRanker(
                target_ks=[30], lambda2_screen=0.05, lambda2_refit_grid=OOD_L2_GRID,
                eps=1e-4, pair_mode="all_task", cv_folds=3,
            ).fit(tr_sub, X_tr)
            preds["Relaxed FE-Sparse (|S|=30)"] = (rel30.score(X_te), rel30.fit_info_["nnz"])

            for mname, (sc, nnz) in preds.items():
                d_th = paired_concordance_detailed(te_sub, sc, ["task_group", "harness"])
                d_thl = paired_concordance_detailed(te_sub, sc, ["task_group", "harness", "length_bin"])
                per_fold_rows.append(dict(
                    seed=seed,
                    heldout_harness=h_val,
                    model=mname,
                    nnz=int(nnz),
                    TH=d_th["concordance"],
                    TH_tasks=d_th["n_tasks"],
                    TH_len=d_thl["concordance"],
                    TH_len_tasks=d_thl["n_tasks"],
                ))

    # Aggregate 3-seed mean per harness + macro mean across 4 harnesses
    summary = []
    for m in LOHO_MODEL_ORDER:
        mrows = [r for r in per_fold_rows if r["model"] == m]
        by_h = {}
        for h in LOHO_HARNESSES:
            hr = [r for r in mrows if r["heldout_harness"] == h]
            th_m, th_s = _mean_std([r["TH"] for r in hr])
            thl_m, thl_s = _mean_std([r["TH_len"] for r in hr])
            by_h[h] = dict(TH_mean=th_m, TH_std=th_s, TH_len_mean=thl_m, TH_len_std=thl_s)
        # Seed-level 4-harness macro means for clean 3-seed mean ± std
        seed_th_macro = [
            float(np.mean([r["TH"] for r in mrows if r["seed"] == s])) for s in SEEDS
        ]
        seed_thl_macro = [
            float(np.mean([r["TH_len"] for r in mrows if r["seed"] == s])) for s in SEEDS
        ]
        th_mac_m, th_mac_s = _mean_std(seed_th_macro)
        thl_mac_m, thl_mac_s = _mean_std(seed_thl_macro)
        summary.append(dict(
            model=m,
            nnz_mean=float(np.mean([r["nnz"] for r in mrows])),
            macro_TH_mean=th_mac_m,
            macro_TH_std=th_mac_s,
            macro_TH_len_mean=thl_mac_m,
            macro_TH_len_std=thl_mac_s,
            by_harness=by_h,
        ))
    return summary, per_fold_rows


def run_part3_prefix(df: pd.DataFrame, records: dict):
    """Part 3: 3-seed Prefix Early Warning (K in {5, 10, 20}) on surviving trajectories (n_spans >= K)."""
    per_run_rows = []
    survival_rows = []

    for seed in SEEDS:
        tr_idx, te_idx = split(df, seed)
        train_full = df.iloc[tr_idx].reset_index(drop=True)
        test_full = df.iloc[te_idx].reset_index(drop=True)

        # Reference full-test mixed task counts for survival coverage denominator
        dummy = np.zeros(len(test_full), dtype=np.float64)
        full_tm_tasks = paired_concordance_detailed(test_full, dummy, ["task_group", "model"])["n_tasks"]
        full_th_tasks = paired_concordance_detailed(test_full, dummy, ["task_group", "harness"])["n_tasks"]

        for K in PREFIX_KS:
            tr_k = train_full[train_full["n_spans"] >= K].reset_index(drop=True)
            te_k = test_full[test_full["n_spans"] >= K].reset_index(drop=True)

            # Causal prefix-K extraction strictly on surviving train_k
            ext_k = V2FeatureExtractor(mode="full_v2_clean", max_step=K)
            X_tr = ext_k.fit_transform(tr_k, records, standardize=False)
            X_te = ext_k.transform(te_k, records, standardize=False)
            y_tr = tr_k["failure"].to_numpy()

            preds = {}
            sc_lr, _, nnz_lr = fit_pooled_logreg(X_tr, y_tr, X_te, seed=seed)
            preds["A2 LogReg"] = (sc_lr, nnz_lr)

            sc_xgb, nnz_xgb, _ = fit_xgb_ranker_cv(tr_k, X_tr, X_te, seed=seed, fast=True)
            preds["Native XGBRanker"] = (sc_xgb, nnz_xgb)

            fr = FEElasticNetRanker(
                ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode="all_task", cv_folds=3
            ).fit(tr_k, X_tr)
            preds["FE-Ridge"] = (fr.score(X_te), fr.fit_info_["nnz"])

            d_tm_ref = paired_concordance_detailed(te_k, sc_lr, ["task_group", "model"])
            d_th_ref = paired_concordance_detailed(te_k, sc_lr, ["task_group", "harness"])
            surv_trace_rate = len(te_k) / max(1, len(test_full))
            surv_tm_rate = d_tm_ref["n_tasks"] / max(1, full_tm_tasks)
            surv_th_rate = d_th_ref["n_tasks"] / max(1, full_th_tasks)
            survival_rows.append(dict(
                seed=seed,
                K=K,
                n_train_surv=len(tr_k),
                n_test_surv=len(te_k),
                n_test_full=len(test_full),
                trace_survival_rate=surv_trace_rate,
                tm_tasks_surv=d_tm_ref["n_tasks"],
                tm_tasks_full=full_tm_tasks,
                tm_task_survival_rate=surv_tm_rate,
                th_tasks_surv=d_th_ref["n_tasks"],
                th_tasks_full=full_th_tasks,
                th_task_survival_rate=surv_th_rate,
                n_features=int(X_tr.shape[1]),
            ))

            for mname, (sc, nnz) in preds.items():
                d_tm = paired_concordance_detailed(te_k, sc, ["task_group", "model"])
                d_th = paired_concordance_detailed(te_k, sc, ["task_group", "harness"])
                per_run_rows.append(dict(
                    seed=seed,
                    K=K,
                    model=mname,
                    nnz=int(nnz),
                    TM=d_tm["concordance"],
                    TH=d_th["concordance"],
                    TM_tasks=d_tm["n_tasks"],
                    TH_tasks=d_th["n_tasks"],
                    trace_survival_rate=surv_trace_rate,
                ))

    summary = []
    for K in PREFIX_KS:
        srows = [r for r in survival_rows if r["K"] == K]
        cov_tr, _ = _mean_std([r["trace_survival_rate"] for r in srows])
        cov_tm, _ = _mean_std([r["tm_task_survival_rate"] for r in srows])
        cov_th, _ = _mean_std([r["th_task_survival_rate"] for r in srows])
        for m in PREFIX_MODEL_ORDER:
            mrows = [r for r in per_run_rows if r["K"] == K and r["model"] == m]
            tm_m, tm_s = _mean_std([r["TM"] for r in mrows])
            th_m, th_s = _mean_std([r["TH"] for r in mrows])
            summary.append(dict(
                K=K,
                model=m,
                trace_survival_rate_mean=cov_tr,
                tm_task_survival_rate_mean=cov_tm,
                th_task_survival_rate_mean=cov_th,
                TM_mean=tm_m,
                TM_std=tm_s,
                TH_mean=th_m,
                TH_std=th_s,
                nnz_mean=float(np.mean([r["nnz"] for r in mrows])),
            ))
    return summary, per_run_rows, survival_rows


def extract_stable_rules(relaxed30_by_seed: dict):
    """Part 4: Features selected in >= 2/3 seeds with consistent sign in Relaxed FE-Sparse (|S|=30)."""
    feat_hits = collections.defaultdict(dict)
    for s_str, items in relaxed30_by_seed.items():
        for it in items:
            feat_hits[it["feature"]][int(s_str)] = float(it["weight"])

    stable = []
    sign_conflicts = []
    for feat, sw in feat_hits.items():
        if len(sw) < 2:
            continue
        signs = {1 if w > 0 else -1 for w in sw.values()}
        if len(signs) > 1:
            sign_conflicts.append(dict(feature=feat, weights_by_seed={str(k): v for k, v in sorted(sw.items())}))
            continue
        sgn = next(iter(signs))
        ws = list(sw.values())
        w_all3 = [sw.get(s, 0.0) for s in SEEDS]
        fam, _, pat = feat.partition(":")
        stable.append(dict(
            feature=feat,
            family=fam,
            pattern=pat,
            n_seeds=len(sw),
            seeds=sorted(sw.keys()),
            sign=sgn,
            direction=("failure (+)" if sgn > 0 else "success (-)"),
            mean_weight_selected=float(np.mean(ws)),
            std_weight_selected=float(np.std(ws, ddof=1)) if len(ws) > 1 else 0.0,
            mean_weight_all3=float(np.mean(w_all3)),
            weights_by_seed={str(s): (sw[s] if s in sw else None) for s in SEEDS},
        ))

    stable.sort(key=lambda r: (-r["n_seeds"], -abs(r["mean_weight_selected"])))
    for idx, r in enumerate(stable, 1):
        r["rank"] = idx
    return dict(
        n_total_unique_selected=len(feat_hits),
        n_stable_ge2=len(stable),
        n_stable_3of3=sum(1 for r in stable if r["n_seeds"] == 3),
        n_stable_2of3=sum(1 for r in stable if r["n_seeds"] == 2),
        n_sign_conflicts=len(sign_conflicts),
        sign_conflicts=sign_conflicts,
        rules=stable,
    )


def render_markdown(part1_sum, part2_sum, part3_sum, stable_info, seed_dims, elapsed_sec):
    dims_str = ", ".join(f"{s}:{d['v2_clean']}" for s, d in seed_dims.items())
    lines = [
        "# AgentTrace v2 3-Seed Final Summary (`4101 / 4102 / 4103`)",
        "",
        f"> **配置锁定**：v2 清洗特征 `full_v2_clean`（3-seed 维度 `{dims_str}`）、`all_task` 同任务对比配对、严格任务隔离零测试泄漏；标准差为 3-seed 样本标准差（`ddof=1`）。总耗时 `{elapsed_sec:.1f}s`。",
        "",
        "## 1. 3-Seed 主表与消融（`mean ± std`）",
        "",
        "| 组别 | 模型 | `TM` | `TH` | `TM_len` | `TH_len` | 平均 `nnz` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    baselines = set(MAIN_MODEL_ORDER[:5])
    for r in part1_sum:
        grp = "基线" if r["model"] in baselines else "消融/主模型"
        lines.append(
            f"| {grp} | {r['model']} | {_fmt_ms(r['TM_mean'], r['TM_std'])} | {_fmt_ms(r['TH_mean'], r['TH_std'])} "
            f"| {_fmt_ms(r['TM_len_mean'], r['TM_len_std'])} | {_fmt_ms(r['TH_len_mean'], r['TH_len_std'])} | {r['nnz_mean']:.1f} |"
        )

    lines.extend([
        "",
        "### 1.1 6 大基准分项 3-Seed 均值（`TM / TH`）",
        "",
        "| 模型 | `appworld` | `browsecompplus` | `swebench` | `tau2_airline` | `tau2_retail` | `tau2_telecom` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in part1_sum:
        cells = [
            f"{r['per_bench_TM_mean'][b]:.3f} / {r['per_bench_TH_mean'][b]:.3f}"
            for b in BENCHMARKS
        ]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 2. 3-Seed 跨框架冷迁移（LOHO：4 主框架留出测试）",
        "",
        "| 模型 | `claude_code` (`TH / TH_len`) | `openai_solo` (`TH / TH_len`) | `smolagents_code` (`TH / TH_len`) | `tool_calling` (`TH / TH_len`) | 4 框架均值 `TH` | 4 框架均值 `TH_len` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in part2_sum:
        hcells = [
            f"{r['by_harness'][h]['TH_mean']:.4f} / {r['by_harness'][h]['TH_len_mean']:.4f}"
            for h in LOHO_HARNESSES
        ]
        lines.append(
            f"| {r['model']} | " + " | ".join(hcells)
            + f" | {_fmt_ms(r['macro_TH_mean'], r['macro_TH_std'])} | {_fmt_ms(r['macro_TH_len_mean'], r['macro_TH_len_std'])} |"
        )

    lines.extend([
        "",
        "## 3. 3-Seed 前缀早判（$K \\in \\{5, 10, 20\\}$，因果截断 + 存活队列 `n_spans >= K`）",
        "",
        "| 截断步数 $K$ | 轨迹存活率 | 任务存活率 (`TM / TH`) | 模型 | `TM` | `TH` | 平均 `nnz` |",
        "|---:|---:|---:|---|---:|---:|---:|",
    ])
    for r in part3_sum:
        lines.append(
            f"| $K={r['K']}$ | {r['trace_survival_rate_mean']:.1%} | "
            f"{r['tm_task_survival_rate_mean']:.1%} / {r['th_task_survival_rate_mean']:.1%} | "
            f"{r['model']} | {_fmt_ms(r['TM_mean'], r['TM_std'])} | {_fmt_ms(r['TH_mean'], r['TH_std'])} | {r['nnz_mean']:.1f} |"
        )

    lines.extend([
        "",
        f"## 4. `Relaxed FE-Sparse (|S|=30)` 稳定规则（$\\ge 2/3$ 种子入选且符号一致：共 {stable_info['n_stable_ge2']} 条，其中 3/3 = {stable_info['n_stable_3of3']} 条，2/3 = {stable_info['n_stable_2of3']} 条，符号冲突 = {stable_info['n_sign_conflicts']} 条）",
        "",
        "| 排名 | 特征名 | 入选种子 | 方向 | 均值权重（入选种子） | 各子种子权重 (`4101 / 4102 / 4103`) |",
        "|---:|---|---:|---|---:|---|",
    ])
    for rule in stable_info["rules"]:
        wstr = " / ".join(
            f"{rule['weights_by_seed'][str(s)]:+.4f}" if rule["weights_by_seed"][str(s)] is not None else "—"
            for s in SEEDS
        )
        lines.append(
            f"| {rule['rank']} | `{rule['feature']}` | {rule['n_seeds']}/3 | {rule['direction']} "
            f"| {rule['mean_weight_selected']:+.4f} | {wstr} |"
        )

    lines.append("")
    return "\n".join(lines)


def main():
    t0 = time.time()
    df_all = pd.DataFrame(map(json.loads, (DATA / "traces.jsonl").open()))
    records, _ = build_unified_event_cache_v15(force=False)
    df = df_all[df_all.n_spans >= 3].reset_index(drop=True)

    part1_sum, part1_per_seed, relaxed30_by_seed, seed_dims = run_part1_main(df, records)
    part2_sum, part2_per_fold = run_part2_loho(df, records)
    part3_sum, part3_per_run, part3_survival = run_part3_prefix(df, records)
    stable_info = extract_stable_rules(relaxed30_by_seed)

    elapsed = round(time.time() - t0, 2)
    payload = dict(
        meta=dict(
            seeds=SEEDS,
            feature_mode="full_v2_clean",
            pair_mode="all_task",
            std_ddof=1,
            cohort_traces=len(df),
            cohort_tasks=int(df["task_group"].nunique()),
            seed_dims=seed_dims,
            elapsed_sec=elapsed,
        ),
        part1_main_summary=part1_sum,
        part1_per_seed=part1_per_seed,
        part2_loho_summary=part2_sum,
        part2_loho_per_fold=part2_per_fold,
        part3_prefix_summary=part3_sum,
        part3_prefix_per_run=part3_per_run,
        part3_prefix_survival=part3_survival,
        part4_stable_rules=stable_info,
        part4_relaxed30_by_seed=relaxed30_by_seed,
    )

    md_text = render_markdown(part1_sum, part2_sum, part3_sum, stable_info, seed_dims, elapsed)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    (OUT / "summary.md").write_text(md_text)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
