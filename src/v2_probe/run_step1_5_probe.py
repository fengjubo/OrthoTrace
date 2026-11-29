"""Step 1.5 Refinement Probe:
1. Unigram deduplication & smolagents error-drift cleanup + A2 primitive sub-ablation.
2. Pair-mode check (all_task vs tm_union_th), FE-Ridge, FE-ElasticNet (2D CV), Relaxed FE-Sparse (|S|=20/30/40 + CV).
3. Fair Unordered Multiset (<=3) baseline, Semi-Synthetic full baseline (incl. Pooled LogReg & XGBRanker),
   and Leave-One-Harness-Out (LOHO) / Leave-One-Model-Out (LOMO) OOD cold-transfer evaluation.

Strictly read-only on `data/`, `results_final/`, `figures_paper/`, `explorer/dist/`.
All outputs saved exclusively to `results_v2_probe/`.
"""
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/v2_probe"))

from analyze import split
from phase2_common import evaluate_patterns, candidates, membership, paired_concordance
from final_mining import rank as old_rank
from final_semisynthetic import generate as semisyn_generate
from diagnose_step1 import paired_concordance_detailed
from features_v2 import build_unified_event_cache_v15, V2FeatureExtractor
from fe_sparse import (
    DEFAULT_LAMBDA2_GRID,
    FEElasticNetRanker,
    RelaxedFESparseRanker,
    build_context_matrix,
    build_within_task_pairs,
    fit_fe_sparse,
)

OUT = ROOT / "results_v2_probe"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/final"


def eval_scores_full(test_df: pd.DataFrame, scores: np.ndarray, nnz: int, name: str):
    res = {"model": name, "nnz": int(nnz)}
    per_bench = {}
    for cname, cols in [
        ("TM", ["task_group", "model"]),
        ("TH", ["task_group", "harness"]),
        ("TM_len", ["task_group", "model", "length_bin"]),
        ("TH_len", ["task_group", "harness", "length_bin"]),
    ]:
        d = paired_concordance_detailed(test_df, scores, cols)
        res[cname] = d["concordance"]
        res[f"{cname}_tasks"] = d["n_tasks"]
        res[f"{cname}_nontie_cov"] = d["nontie_cov_pair_pooled"]
        res[f"{cname}_nontie_acc"] = d["nontie_acc_pair_pooled"]
        if cname in ("TM", "TH"):
            per_bench[cname] = d["per_bench"]
    res["per_bench"] = per_bench
    return res


def fit_pooled_logreg(X_tr_raw: np.ndarray, y_tr: np.ndarray, X_te_raw: np.ndarray, seed: int = 4101):
    mu = X_tr_raw.mean(axis=0)
    sd = X_tr_raw.std(axis=0)
    sd[sd < 1e-8] = 1.0
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed)
    clf.fit(X_tr, y_tr)
    w = clf.coef_.ravel()
    return X_te @ w, w, int(np.sum(np.abs(w) > 1e-8))


def fit_xgb_ranker_cv(df_train: pd.DataFrame, X_tr_raw: np.ndarray, X_te_raw: np.ndarray, seed: int = 4101, fast: bool = False):
    df_tr = df_train.reset_index(drop=True)
    y_tr = df_tr["failure"].to_numpy().astype(np.float32)

    def _fit_one(d_sub, X_sub, y_sub, params):
        order = np.argsort(d_sub["task_group"].to_numpy(), kind="stable")
        tg = d_sub["task_group"].to_numpy()[order]
        _, qid = np.unique(tg, return_inverse=True)
        model = xgb.XGBRanker(
            objective="rank:pairwise",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            **params,
        )
        model.fit(X_sub[order], y_sub[order], qid=qid, verbose=False)
        return model

    if fast:
        param_grid = [
            dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
            dict(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5),
        ]
    else:
        param_grid = [
            dict(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5),
            dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
            dict(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
        ]
    gkf = GroupKFold(n_splits=3)
    best_p = param_grid[0]
    best_cv = -1.0
    for p in param_grid:
        vals = []
        for f_tr, f_va in gkf.split(df_tr, groups=df_tr["task_group"]):
            d_f_tr = df_tr.iloc[f_tr].reset_index(drop=True)
            d_f_va = df_tr.iloc[f_va].reset_index(drop=True)
            m = _fit_one(d_f_tr, X_tr_raw[f_tr], y_tr[f_tr], p)
            sc = m.predict(X_tr_raw[f_va])
            tm_d = paired_concordance(d_f_va, sc, ["task_group", "model"])
            th_d = paired_concordance(d_f_va, sc, ["task_group", "harness"])
            v = [np.mean(list(d.values())) for d in (tm_d, th_d) if d]
            if v:
                vals.append(float(np.mean(v)))
        cv_score = float(np.mean(vals)) if vals else 0.0
        if cv_score > best_cv:
            best_cv = cv_score
            best_p = p

    final_m = _fit_one(df_tr, X_tr_raw, y_tr, best_p)
    te_scores = final_m.predict(X_te_raw).astype(np.float64)
    imp = final_m.feature_importances_
    return te_scores, int(np.sum(imp > 0)), final_m


def run_semisynthetic_full_baselines(real_df: pd.DataFrame, reps: int = 10, pair_mode: str = "all_task"):
    """Full semi-synthetic comparison including Pooled LogReg (A2), Task-Grouped XGBRanker,
    FE-ElasticNet, Relaxed FE-Sparse, Old CAB, Simple Dual Adjusted, and Oracle."""
    t0 = time.time()
    out_rows = []
    # Run Joint s in {0.0, 1.5, 3.0} and Task s in {1.5, 3.0}
    configs = [("task", 1.5), ("task", 3.0), ("joint", 0.0), ("joint", 1.5), ("joint", 3.0)]
    for regime, strength in configs:
        for rep in range(reps):
            df_s, X_s, pats, roles, beta, seqs, mu, prop = semisyn_generate(real_df, rep, strength, regime)
            tr, te = split(df_s, 6100 + rep)
            train = df_s.iloc[tr].reset_index(drop=True)
            test = df_s.iloc[te].reset_index(drop=True)
            X_tr = X_s[tr].astype(np.float64)
            y_tr = train["failure"].to_numpy()
            train_fe = train.copy()
            train_fe["length_bin"] = 0

            a, _, _ = evaluate_patterns(train, X_s[tr])
            b, _, _ = evaluate_patterns(test, X_s[te])

            def _record(method_name, ix, dirs):
                direct = np.array([roles[j] == "direct" for j in ix])
                pseudo = np.array([roles[j] == "context_only" for j in ix])
                replicated = (np.sign(b.iloc[ix].tm_delta.to_numpy()) == dirs[ix]) & (
                    np.sign(b.iloc[ix].th_delta.to_numpy()) == dirs[ix]
                )
                out_rows.append(dict(
                    regime=regime, strength=strength, rep=rep, method=method_name,
                    precision_at4=float(np.sum(direct) / 4.0),
                    false_context_at4=float(np.sum(pseudo) / 4.0),
                    direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == dirs[j] for j in ix) / 4.0),
                    heldout_direction=float(np.sum(replicated) / 4.0),
                ))

            # 1. Legacy CAB & Simple Dual Adjusted & Task-Only
            for m in ["task_only", "dual_adjusted", "cab"]:
                ix, dirs = old_rank(a, X_s[tr], m, 4)
                _record(m, ix, dirs)

            # 2. Pooled LogReg (A2 equivalent)
            mu_x = X_tr.mean(axis=0); sd_x = X_tr.std(axis=0); sd_x[sd_x < 1e-8] = 1.0
            clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=6100 + rep)
            clf.fit((X_tr - mu_x) / sd_x, y_tr)
            w_lr = clf.coef_.ravel()
            ix_lr = np.argsort(-np.abs(w_lr))[:4]
            _record("pooled_logreg", ix_lr, np.sign(w_lr))

            # 3. Task-Grouped XGBRanker (Top-4 by feature_importances_; sign from within-task train delta)
            order = np.argsort(train["task_group"].to_numpy(), kind="stable")
            _, qid = np.unique(train["task_group"].to_numpy()[order], return_inverse=True)
            xm = xgb.XGBRanker(
                objective="rank:pairwise", tree_method="hist", n_jobs=1,
                n_estimators=150, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                random_state=6100 + rep,
            )
            xm.fit(X_tr[order], y_tr[order].astype(np.float32), qid=qid, verbose=False)
            imp = xm.feature_importances_
            ix_xgb = np.argsort(-imp)[:4]
            dirs_xgb = np.sign(a["task_delta"].to_numpy())
            _record("xgb_ranker", ix_xgb, dirs_xgb)

            # 4. FE-ElasticNet (CV over lambda2 & lambda1)
            fe_en = FEElasticNetRanker(
                ridge_only=False, lambda2_grid=[1e-3, 1e-2, 0.1], n_l1_grid=6,
                eps=1e-4, use_context_fe=True, pair_mode=pair_mode, cv_folds=3,
            )
            fe_en.fit(train_fe, X_tr)
            w_en = fe_en.w_
            nz = np.flatnonzero(np.abs(w_en) > 1e-8)
            if len(nz) >= 4:
                ix_en = nz[np.argsort(-np.abs(w_en[nz]))[:4]]
                dirs_en = np.sign(w_en)
            else:
                fe_r = FEElasticNetRanker(ridge_only=True, lambda2_grid=[1e-3, 1e-2, 0.1], eps=1e-4, use_context_fe=True, pair_mode=pair_mode)
                fe_r.fit(train_fe, X_tr)
                ix_en = np.argsort(-np.abs(fe_r.w_))[:4]
                dirs_en = np.sign(fe_r.w_)
            _record("fe_elasticnet", ix_en, dirs_en)

            # 5. Relaxed FE-Sparse (target |S|=4 screen + debiased ridge refit)
            fe_rel = RelaxedFESparseRanker(
                target_ks=[4], lambda2_screen=1e-2, lambda2_refit_grid=[1e-3, 1e-2, 0.1],
                eps=1e-4, use_context_fe=True, pair_mode=pair_mode, cv_folds=3,
            )
            fe_rel.fit(train_fe, X_tr)
            ix_rel = fe_rel.support_
            _record("relaxed_fe_sparse", ix_rel, np.sign(fe_rel.w_))

            # 6. Oracle Context Reference
            residual = (X_s[tr] - prop[tr]) * (df_s.failure.to_numpy()[tr, None] - mu[tr, None])
            oracle = residual.mean(0)
            ix_o = np.argsort(-abs(oracle))[:4]
            out_rows.append(dict(
                regime=regime, strength=strength, rep=rep, method="oracle_context_reference",
                precision_at4=float(sum(roles[j] == "direct" for j in ix_o) / 4.0),
                false_context_at4=float(sum(roles[j] == "context_only" for j in ix_o) / 4.0),
                direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == np.sign(oracle[j]) for j in ix_o) / 4.0),
                heldout_direction=np.nan,
            ))

        print(f"  [semisyn-1.5] regime={regime} s={strength} done ({time.time()-t0:.1f}s)", flush=True)

    ss_df = pd.DataFrame(out_rows)
    ss_df.to_csv(OUT / "semisynthetic_v15.csv", index=False)
    ss_sum = (
        ss_df.groupby(["regime", "strength", "method"])[
            ["precision_at4", "false_context_at4", "direct_correct_sign_at4", "heldout_direction"]
        ]
        .mean()
        .reset_index()
    )
    ss_sum.to_csv(OUT / "semisynthetic_v15_summary.csv", index=False)
    return ss_sum


def run_ood_cold_transfer(
    train_base: pd.DataFrame,
    test_base: pd.DataFrame,
    records: dict,
    chosen_mode: str,
    chosen_pair_mode: str,
    best_l2_screen: float,
):
    """LOHO (4 main harnesses) & LOMO (5 models) cold transfer under strict task isolation."""
    t0 = time.time()
    loho_harnesses = ["claude_code", "openai_solo", "smolagents_code", "tool_calling"]
    lomo_models = sorted(train_base["model"].unique().tolist())

    ood_l2_grid = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 1.0]

    def _eval_axis(axis_name, holdouts, metric_cols, metric_len_cols):
        rows = []
        for h_val in holdouts:
            tr_sub = train_base[train_base[axis_name] != h_val].reset_index(drop=True)
            te_sub = test_base[test_base[axis_name] == h_val].reset_index(drop=True)

            # Strictly re-mine v2 features ONLY on tr_sub (zero leakage from held-out axis or test tasks)
            ext = V2FeatureExtractor(mode=chosen_mode)
            X_tr = ext.fit_transform(tr_sub, records, standardize=False)
            X_te = ext.transform(te_sub, records, standardize=False)
            y_tr = tr_sub["failure"].to_numpy()

            model_scores = {}
            # 1. A2 Pooled LogReg
            sc_lr, _, nnz_lr = fit_pooled_logreg(X_tr, y_tr, X_te)
            model_scores["A2: Pooled LogReg (v2)"] = (sc_lr, nnz_lr)

            # 2. Task-Grouped XGBRanker (v2)
            sc_xgb, nnz_xgb, _ = fit_xgb_ranker_cv(tr_sub, X_tr, X_te, fast=True)
            model_scores["Task-Grouped XGBRanker (v2)"] = (sc_xgb, nnz_xgb)

            # 3. A3 FE-Ridge
            fe_r = FEElasticNetRanker(ridge_only=True, lambda2_grid=ood_l2_grid, eps=1e-4, use_context_fe=True, pair_mode=chosen_pair_mode, cv_folds=3)
            fe_r.fit(tr_sub, X_tr)
            model_scores["A3: FE-Ridge (v2)"] = (fe_r.score(X_te), fe_r.fit_info_["nnz"])

            # 4. A4 FE-ElasticNet
            fe_en = FEElasticNetRanker(ridge_only=False, lambda2_grid=[1e-2, 5e-2, 0.1, 0.3, 1.0], n_l1_grid=6, eps=1e-4, use_context_fe=True, pair_mode=chosen_pair_mode, cv_folds=3)
            fe_en.fit(tr_sub, X_tr)
            model_scores["A4: FE-ElasticNet (v2)"] = (fe_en.score(X_te), fe_en.fit_info_["nnz"])

            # 5. Relaxed FE-Sparse (|S|=30)
            fe_rel = RelaxedFESparseRanker(target_ks=[30], lambda2_screen=best_l2_screen, lambda2_refit_grid=ood_l2_grid, eps=1e-4, use_context_fe=True, pair_mode=chosen_pair_mode, cv_folds=3)
            fe_rel.fit(tr_sub, X_tr)
            model_scores["Relaxed FE-Sparse (nnz=30)"] = (fe_rel.score(X_te), fe_rel.fit_info_["nnz"])

            for mname, (sc, nnz) in model_scores.items():
                d_main = paired_concordance_detailed(te_sub, sc, metric_cols)
                d_len = paired_concordance_detailed(te_sub, sc, metric_len_cols)
                rows.append(dict(
                    axis=axis_name,
                    heldout=h_val,
                    model=mname,
                    nnz=int(nnz),
                    n_train=len(tr_sub),
                    n_test=len(te_sub),
                    main_conc=d_main["concordance"],
                    main_tasks=d_main["n_tasks"],
                    main_nontie_cov=d_main["nontie_cov_pair_pooled"],
                    len_conc=d_len["concordance"],
                    len_tasks=d_len["n_tasks"],
                ))
            print(f"  [OOD {axis_name}] heldout={h_val} done ({time.time()-t0:.1f}s)", flush=True)
        return rows

    print("\n=== Running LOHO (Leave-One-Harness-Out) Cold Transfer ===", flush=True)
    loho_rows = _eval_axis("harness", loho_harnesses, ["task_group", "harness"], ["task_group", "harness", "length_bin"])

    print("\n=== Running LOMO (Leave-One-Model-Out) Cold Transfer ===", flush=True)
    lomo_rows = _eval_axis("model", lomo_models, ["task_group", "model"], ["task_group", "model", "length_bin"])

    return loho_rows, lomo_rows


def main():
    t0 = time.time()
    print("=== Loading canonical traces & v1.5 event cache ===", flush=True)
    df_all = pd.DataFrame(map(json.loads, (DATA / "traces.jsonl").open()))
    records, audit_v15 = build_unified_event_cache_v15(force=False)

    df = df_all[df_all.n_spans >= 3].reset_index(drop=True)
    tr_idx, te_idx = split(df, 4101)
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    y_tr = train["failure"].to_numpy()
    print(f"Cohort: {len(df)} traces ({df.task_group.nunique()} tasks) -> train={len(train)} ({train.task_group.nunique()} tasks), test={len(test)} ({test.task_group.nunique()} tasks)", flush=True)

    # ------------------------------------------------------------------
    # REFINEMENT 1: Dedup unigrams + A2 primitive sub-ablation
    # ------------------------------------------------------------------
    print("\n=== Refinement 1: Feature extraction & A0/A1/A2 sub-ablation ===", flush=True)
    ext_v1 = V2FeatureExtractor(mode="motifs_v1")
    X1_tr = ext_v1.fit_transform(train, records, standardize=False)
    X1_te = ext_v1.transform(test, records, standardize=False)

    ext_v2m = V2FeatureExtractor(mode="motifs_v2")
    X2m_tr = ext_v2m.fit_transform(train, records, standardize=False)
    X2m_te = ext_v2m.transform(test, records, standardize=False)

    ext_2p = V2FeatureExtractor(mode="full_v2_2prim")
    X2p_tr = ext_2p.fit_transform(train, records, standardize=False)
    X2p_te = ext_2p.transform(test, records, standardize=False)

    ext_3p_clean = V2FeatureExtractor(mode="full_v2_clean")
    X3c_tr = ext_3p_clean.fit_transform(train, records, standardize=False)
    X3c_te = ext_3p_clean.transform(test, records, standardize=False)

    ext_3p_raw = V2FeatureExtractor(mode="full_v2_raw")
    X3r_tr = ext_3p_raw.fit_transform(train, records, standardize=False)
    X3r_te = ext_3p_raw.transform(test, records, standardize=False)

    ext_ms = V2FeatureExtractor(mode="unordered_multiset_v2")
    Xms_tr = ext_ms.fit_transform(train, records, standardize=False)
    Xms_te = ext_ms.transform(test, records, standardize=False)

    # Verify ZERO duplicate columns in motifs_v2
    n_unique_cols = len({X2m_tr[:, j].tobytes() for j in range(X2m_tr.shape[1])})
    print(f"  Dims: v1={X1_tr.shape[1]}, v2_motifs_dedup={X2m_tr.shape[1]} (unique_cols={n_unique_cols}), "
          f"v2_2prim={X2p_tr.shape[1]}, v2_3prim_clean={X3c_tr.shape[1]}, unordered_multiset={Xms_tr.shape[1]}", flush=True)
    assert n_unique_cols == X2m_tr.shape[1], "Duplicate column found in deduped motifs!"

    # A0, A1, A2 variants (Pooled LogReg)
    sc_a0, _, nnz_a0 = fit_pooled_logreg(X1_tr, y_tr, X1_te)
    sc_a1, _, nnz_a1 = fit_pooled_logreg(X2m_tr, y_tr, X2m_te)
    sc_a2_2p, _, nnz_a2_2p = fit_pooled_logreg(X2p_tr, y_tr, X2p_te)
    sc_a2_3c, _, nnz_a2_3c = fit_pooled_logreg(X3c_tr, y_tr, X3c_te)
    sc_a2_3r, _, nnz_a2_3r = fit_pooled_logreg(X3r_tr, y_tr, X3r_te)

    a2_sub = [
        eval_scores_full(test, sc_a0, nnz_a0, "A0: Raw Motifs (v1) + Pooled LogReg"),
        eval_scores_full(test, sc_a1, nnz_a1, "A1: + AST + code_other Split + Dedup (Pooled LogReg)"),
        eval_scores_full(test, sc_a2_2p, nnz_a2_2p, "A2-2p: + 2 Pure Param Primitives (Pooled LogReg)"),
        eval_scores_full(test, sc_a2_3c, nnz_a2_3c, "A2-3p (clean): + Clean Env Error Prim (Pooled LogReg)"),
        eval_scores_full(test, sc_a2_3r, nnz_a2_3r, "A2-3p (raw): + Raw Error Prim (Pooled LogReg)"),
    ]
    for r in a2_sub:
        print(f"  {r['model']:56s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} | nnz={r['nnz']}", flush=True)

    # Select between 2-prim vs 3-prim (clean) strictly via train 3-fold CV with FE-Ridge (ZERO test peeking!)
    cv_2p = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode="all_task").fit(train, X2p_tr)
    cv_3c = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode="all_task").fit(train, X3c_tr)
    print(f"  Train CV FE-Ridge check: 2-prim CV={cv_2p.fit_info_['best_cv_mean']:.4f} (TM={cv_2p.fit_info_['best_cv_TM']:.4f}, TH={cv_2p.fit_info_['best_cv_TH']:.4f}) "
          f"vs 3-prim(clean) CV={cv_3c.fit_info_['best_cv_mean']:.4f} (TM={cv_3c.fit_info_['best_cv_TM']:.4f}, TH={cv_3c.fit_info_['best_cv_TH']:.4f})", flush=True)
    # Keep 3-prim clean as primary (or pick winner strictly by train CV; also evaluate the other for transparency!)
    if cv_3c.fit_info_["best_cv_mean"] >= cv_2p.fit_info_["best_cv_mean"]:
        chosen_mode = "full_v2_clean"
        Xf_tr, Xf_te, ext_f = X3c_tr, X3c_te, ext_3p_clean
    else:
        chosen_mode = "full_v2_2prim"
        Xf_tr, Xf_te, ext_f = X2p_tr, X2p_te, ext_2p
    print(f"  Train-CV selected primary v2 feature set: {chosen_mode} (d={Xf_tr.shape[1]})", flush=True)

    # ------------------------------------------------------------------
    # REFINEMENT 2: Pair-mode CV check + FE-Ridge + FE-ElasticNet + Relaxed FE-Sparse
    # ------------------------------------------------------------------
    print("\n=== Refinement 2: Pair-Mode Check (all_task vs tm_union_th) on Train CV ===", flush=True)
    pair_mode_check = {}
    for pm in ["all_task", "tm_union_th"]:
        pi_pm, _, _, nt_pm = build_within_task_pairs(train, pair_mode=pm)
        fr = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=pm).fit(train, Xf_tr)
        fen = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=8, eps=1e-4, pair_mode=pm).fit(train, Xf_tr)
        pair_mode_check[pm] = dict(
            train_mixed_tasks=nt_pm,
            train_pairs=len(pi_pm),
            ridge_best_l2=fr.best_lambda2_,
            ridge_cv_TM=fr.fit_info_["best_cv_TM"],
            ridge_cv_TH=fr.fit_info_["best_cv_TH"],
            ridge_cv_mean=fr.fit_info_["best_cv_mean"],
            en_best_l1=fen.best_lambda1_,
            en_best_l2=fen.best_lambda2_,
            en_nnz=fen.fit_info_["nnz"],
            en_cv_TM=fen.fit_info_["best_cv_TM"],
            en_cv_TH=fen.fit_info_["best_cv_TH"],
            en_cv_mean=fen.fit_info_["best_cv_mean"],
        )
        print(f"  pair_mode={pm:12s} (tasks={nt_pm}, pairs={len(pi_pm):5d}) | "
              f"FE-Ridge CV={fr.fit_info_['best_cv_mean']:.4f} (l2={fr.best_lambda2_}) | "
              f"FE-EN CV={fen.fit_info_['best_cv_mean']:.4f} (l1={fen.best_lambda1_:.5f}, l2={fen.best_lambda2_}, nnz={fen.fit_info_['nnz']})", flush=True)

    # Pick winning pair_mode strictly by train CV ElasticNet (tie-break by Ridge CV)
    chosen_pair_mode = max(
        ["all_task", "tm_union_th"],
        key=lambda pm: (pair_mode_check[pm]["en_cv_mean"], pair_mode_check[pm]["ridge_cv_mean"]),
    )
    print(f"  Train-CV selected pair_mode: {chosen_pair_mode}", flush=True)

    print("\n=== Fitting Final A3 (FE-Ridge), A4 (FE-ElasticNet), and Relaxed FE-Sparse ===", flush=True)
    fe_ridge = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xf_tr)
    fe_en = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=10, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xf_tr)
    best_l2_screen = fe_en.best_lambda2_ if fe_en.best_lambda2_ >= 1e-2 else 0.05

    # Also fit Relaxed FE-Sparse at |S|=20, 30, 40 AND CV-selected across {20, 30, 40}
    rel_cv = RelaxedFESparseRanker(
        target_ks=[20, 30, 40], lambda2_screen=best_l2_screen,
        lambda2_refit_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=chosen_pair_mode, cv_folds=3,
    ).fit(train, Xf_tr)

    rel_by_k = {}
    for k_t in [20, 30, 40]:
        rk = RelaxedFESparseRanker(
            target_ks=[k_t], lambda2_screen=best_l2_screen,
            lambda2_refit_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=chosen_pair_mode, cv_folds=3,
        ).fit(train, Xf_tr)
        rel_by_k[k_t] = rk

    # Check FE-Ridge on the alternative primitive version (2-prim vs 3-prim clean) for full transparency
    alt_mode = "full_v2_2prim" if chosen_mode == "full_v2_clean" else "full_v2_clean"
    Xalt_tr, Xalt_te = (X2p_tr, X2p_te) if alt_mode == "full_v2_2prim" else (X3c_tr, X3c_te)
    fe_ridge_alt = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xalt_tr)
    fe_en_alt = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=8, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xalt_tr)

    # Check A3/A4 with the OTHER pair_mode on test too just for complete diagnostic visibility (clearly marked as diagnostic)
    other_pm = "tm_union_th" if chosen_pair_mode == "all_task" else "all_task"
    fe_ridge_opm = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=other_pm).fit(train, Xf_tr)
    fe_en_opm = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=8, eps=1e-4, pair_mode=other_pm).fit(train, Xf_tr)

    # Assemble Full Step 1.5 Ladder Ablation Table
    ladder = [
        a2_sub[0],  # A0
        a2_sub[1],  # A1
        a2_sub[2],  # A2-2p
        a2_sub[3],  # A2-3p clean
        a2_sub[4],  # A2-3p raw
        eval_scores_full(test, fe_ridge.score(Xf_te), fe_ridge.fit_info_["nnz"], f"A3: FE-Ridge (l2={fe_ridge.best_lambda2_}, {chosen_pair_mode})"),
        eval_scores_full(test, fe_en.score(Xf_te), fe_en.fit_info_["nnz"], f"A4: FE-ElasticNet (l1={fe_en.best_lambda1_:.4f}, l2={fe_en.best_lambda2_})"),
        eval_scores_full(test, rel_by_k[20].score(Xf_te), rel_by_k[20].fit_info_["nnz"], f"Relaxed FE-Sparse (|S|=20, l2_refit={rel_by_k[20].best_lambda2_refit_})"),
        eval_scores_full(test, rel_by_k[30].score(Xf_te), rel_by_k[30].fit_info_["nnz"], f"Relaxed FE-Sparse (|S|=30, l2_refit={rel_by_k[30].best_lambda2_refit_})"),
        eval_scores_full(test, rel_by_k[40].score(Xf_te), rel_by_k[40].fit_info_["nnz"], f"Relaxed FE-Sparse (|S|=40, l2_refit={rel_by_k[40].best_lambda2_refit_})"),
        eval_scores_full(test, rel_cv.score(Xf_te), rel_cv.fit_info_["nnz"], f"Relaxed FE-Sparse (CV |S|={rel_cv.best_k_}, l2_refit={rel_cv.best_lambda2_refit_})"),
    ]
    print("\n=== STEP 1.5 LADDER ABLATION (seed 4101 TEST) ===", flush=True)
    for r in ladder:
        print(f"  {r['model']:62s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} | nnz={r['nnz']}", flush=True)

    # ------------------------------------------------------------------
    # REFINEMENT 3.1: Fair Unordered Multiset (<=3) & Strong Baselines
    # ------------------------------------------------------------------
    print("\n=== Refinement 3.1: Fair Unordered Multiset (<=3) & Strong Baselines ===", flush=True)
    fe_ms_en = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=8, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xms_tr)
    fe_ms_rel = RelaxedFESparseRanker(target_ks=[30], lambda2_screen=fe_ms_en.best_lambda2_, lambda2_refit_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=chosen_pair_mode).fit(train, Xms_tr)
    sc_xgb_v2, nnz_xgb_v2, _ = fit_xgb_ranker_cv(train, Xf_tr, Xf_te, fast=False)

    # Old CAB Top-10 reference
    A_old = train.agent_actions.tolist(); B_old = test.agent_actions.tolist()
    pats_old = [p for p in candidates(A_old) if "finish" not in p[1]]
    X_old = membership(A_old, pats_old); Z_old = membership(B_old, pats_old)
    a_old, _, _ = evaluate_patterns(train, X_old)
    ix_cab, dirs_cab = old_rank(a_old, X_old, "cab", 10)
    sc_cab = Z_old[:, ix_cab] @ dirs_cab[ix_cab] / max(1, len(ix_cab))

    a2_primary_row = a2_sub[3] if chosen_mode == "full_v2_clean" else a2_sub[2]
    comparison_rows = [
        eval_scores_full(test, sc_cab, len(ix_cab), "Old Marginal CAB (Top-10)"),
        eval_scores_full(test, fe_ms_en.score(Xms_te), fe_ms_en.fit_info_["nnz"], f"FE-ElasticNet (Unordered Multiset <=3, d={Xms_tr.shape[1]})"),
        eval_scores_full(test, fe_ms_rel.score(Xms_te), fe_ms_rel.fit_info_["nnz"], "Relaxed FE-Sparse (Unordered Multiset <=3, |S|=30)"),
        a2_primary_row,
        eval_scores_full(test, sc_xgb_v2, nnz_xgb_v2, f"Task-Grouped XGBRanker ({chosen_mode})"),
        ladder[5],  # A3 FE-Ridge
        ladder[6],  # A4 FE-ElasticNet
        ladder[8],  # Relaxed FE-Sparse |S|=30
        ladder[10], # Relaxed FE-Sparse CV
    ]
    for r in comparison_rows:
        print(f"  {r['model']:62s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} | nnz={r['nnz']}", flush=True)

    # Full non-zero feature table for Relaxed FE-Sparse (|S|=30)
    w30 = rel_by_k[30].w_
    fnames = ext_f.feature_names_
    nz30 = np.flatnonzero(np.abs(w30) > 1e-8)
    nz30_sorted = sorted(nz30, key=lambda i: -abs(w30[i]))
    relaxed30_weights = [
        dict(rank=k + 1, feature=fnames[i], weight=float(w30[i]), direction=("failure (+)" if w30[i] > 0 else "success (-)"))
        for k, i in enumerate(nz30_sorted)
    ]
    print("\n=== Relaxed FE-Sparse (|S|=30) ALL Non-Zero Features ===", flush=True)
    for item in relaxed30_weights:
        print(f"  {item['rank']:2d}. {item['weight']:+.4f}  {item['feature']}", flush=True)

    # ------------------------------------------------------------------
    # REFINEMENT 3.2: Semi-Synthetic Full Baseline Comparison (10 reps)
    # ------------------------------------------------------------------
    print("\n=== Refinement 3.2: Semi-Synthetic Full Baseline Probe (10 reps) ===", flush=True)
    ss_summary = run_semisynthetic_full_baselines(df_all, reps=10, pair_mode=chosen_pair_mode)
    print(ss_summary.to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # REFINEMENT 3.3: OOD Cold Transfer (LOHO & LOMO)
    # ------------------------------------------------------------------
    loho_rows, lomo_rows = run_ood_cold_transfer(
        train, test, records,
        chosen_mode=chosen_mode,
        chosen_pair_mode=chosen_pair_mode,
        best_l2_screen=best_l2_screen,
    )

    loho_df = pd.DataFrame(loho_rows)
    lomo_df = pd.DataFrame(lomo_rows)
    loho_df.to_csv(OUT / "loho_cold_transfer.csv", index=False)
    lomo_df.to_csv(OUT / "lomo_cold_transfer.csv", index=False)

    print("\n=== LOHO Summary (Mean across 4 held-out harnesses) ===", flush=True)
    print(loho_df.groupby("model")[["main_conc", "len_conc", "nnz"]].mean().round(4), flush=True)
    print("\n=== LOMO Summary (Mean across 5 held-out models) ===", flush=True)
    print(lomo_df.groupby("model")[["main_conc", "len_conc", "nnz"]].mean().round(4), flush=True)

    # Save complete structured JSON
    payload = dict(
        elapsed_sec=round(time.time() - t0, 2),
        chosen_mode=chosen_mode,
        alt_mode=alt_mode,
        chosen_pair_mode=chosen_pair_mode,
        feature_dims=dict(
            v1_motifs=X1_tr.shape[1],
            v2_motifs_dedup=X2m_tr.shape[1],
            v2_2prim=X2p_tr.shape[1],
            v2_3prim_clean=X3c_tr.shape[1],
            v2_unordered_multiset=Xms_tr.shape[1],
        ),
        prim_cv_check=dict(
            two_prim=cv_2p.fit_info_,
            three_prim_clean=cv_3c.fit_info_,
            alt_mode_test_ridge=eval_scores_full(test, fe_ridge_alt.score(Xalt_te), fe_ridge_alt.fit_info_["nnz"], f"FE-Ridge ({alt_mode})"),
            alt_mode_test_en=eval_scores_full(test, fe_en_alt.score(Xalt_te), fe_en_alt.fit_info_["nnz"], f"FE-ElasticNet ({alt_mode})"),
        ),
        pair_mode_check=pair_mode_check,
        other_pair_mode_diag=dict(
            pair_mode=other_pm,
            ridge_test=eval_scores_full(test, fe_ridge_opm.score(Xf_te), fe_ridge_opm.fit_info_["nnz"], f"FE-Ridge ({other_pm})"),
            en_test=eval_scores_full(test, fe_en_opm.score(Xf_te), fe_en_opm.fit_info_["nnz"], f"FE-ElasticNet ({other_pm})"),
        ),
        fe_ridge_cv_grid=fe_ridge.cv_grid_,
        fe_en_best=dict(lambda1=fe_en.best_lambda1_, lambda2=fe_en.best_lambda2_, info=fe_en.fit_info_),
        relaxed_cv_table=rel_cv.cv_table_,
        relaxed_by_k_info={str(k): rel_by_k[k].fit_info_ for k in [20, 30, 40]},
        ladder=ladder,
        comparison=comparison_rows,
        relaxed30_weights=relaxed30_weights,
        semisynthetic_summary=ss_summary.to_dict(orient="records"),
        loho_rows=loho_rows,
        lomo_rows=lomo_rows,
    )
    (OUT / "step1_5_results.json").write_text(json.dumps(payload, indent=2))
    print(f"\n=== STEP 1.5 ALL DONE in {time.time() - t0:.1f}s -> results_v2_probe/step1_5_results.json ===", flush=True)


if __name__ == "__main__":
    main()
