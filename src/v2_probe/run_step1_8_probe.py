"""Step 1.8 Finalization Probe (seed 4101 only; zero modification to results_final/figures_paper/explorer):

Test 1: Greedy Jaccard deduplication of 407 v2_motifs (tau=0.85 & 0.80, strictly unsupervised on train)
        -> FE-Ridge / FE-ElasticNet (all_task vs tm_union_th) + Relaxed FE-Sparse (|S|=20, 30, 40)
        on seed 4101 test & LOHO cold transfer.
Test 2: Model-agnostic Fixed-Effect XGBRanker (`FE-XGBRanker`, 3-round BCD with base_margin = eta[b,m,h])
        -> seed 4101 in-distribution + 6 benchmarks, LOHO & LOMO cold transfer,
           and semi-synthetic Joint (s=1.5 & 3.0) + Task (s=3.0) (10 reps).
"""
import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/v2_probe"))

from analyze import split
from phase2_common import evaluate_patterns, paired_concordance
from final_semisynthetic import generate as semisyn_generate
from diagnose_step1 import paired_concordance_detailed
from features_v2 import build_unified_event_cache_v15, V2FeatureExtractor
from fe_sparse import DEFAULT_LAMBDA2_GRID, FEElasticNetRanker, RelaxedFESparseRanker
from fe_xgb import jaccard_dedup_motifs, FEXGBRanker
from run_step1_5_probe import eval_scores_full, fit_pooled_logreg, fit_xgb_ranker_cv

OUT = ROOT / "results_v2_probe"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/final"


def run_test1_jaccard_dedup(train: pd.DataFrame, test: pd.DataFrame, records: dict):
    """Test 1: Greedy Jaccard dedup (tau=0.85, 0.80) on 407 v2_motifs + 3 clean primitives."""
    print("\n=== TEST 1: Greedy Jaccard Deduplication (tau=0.85 & 0.80) ===", flush=True)
    ext = V2FeatureExtractor(mode="full_v2_clean")
    X_tr_full = ext.fit_transform(train, records, standardize=False)
    X_te_full = ext.transform(test, records, standardize=False)
    fnames_full = ext.feature_names_

    tau_results = {}
    for tau in [0.85, 0.80]:
        kept_idx, jinfo = jaccard_dedup_motifs(X_tr_full, fnames_full, tau=tau)
        X_tr_d = X_tr_full[:, kept_idx]
        X_te_d = X_te_full[:, kept_idx]
        fnames_d = [fnames_full[i] for i in kept_idx]
        print(
            f"\n--- tau={tau:.2f}: motifs {jinfo['n_motifs_before']} -> {jinfo['n_motifs_after']} "
            f"(merged {jinfo['n_merged']}), total with 3 prims = {jinfo['total_after']} ---",
            flush=True,
        )

        rows = []
        rel30_weights = {}
        pair_models = {}
        for pm in ["all_task", "tm_union_th"]:
            fr = FEElasticNetRanker(ridge_only=True, lambda2_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=pm).fit(train, X_tr_d)
            fen = FEElasticNetRanker(ridge_only=False, lambda2_grid=DEFAULT_LAMBDA2_GRID, n_l1_grid=8, eps=1e-4, pair_mode=pm).fit(train, X_tr_d)
            r_fr = eval_scores_full(test, fr.score(X_te_d), fr.fit_info_["nnz"], f"FE-Ridge (tau={tau}, {pm}, l2={fr.best_lambda2_})")
            r_fr["cv_mean"] = fr.fit_info_["best_cv_mean"]
            r_fen = eval_scores_full(test, fen.score(X_te_d), fen.fit_info_["nnz"], f"FE-ElasticNet (tau={tau}, {pm}, l1={fen.best_lambda1_:.4f}, l2={fen.best_lambda2_})")
            r_fen["cv_mean"] = fen.fit_info_["best_cv_mean"]
            rows.extend([r_fr, r_fen])
            pair_models[pm] = (fr, fen)

            l2_scr = fen.best_lambda2_ if fen.best_lambda2_ >= 1e-2 else 0.05
            ks = [20, 30, 40] if pm == "all_task" else [30]
            for kt in ks:
                rk = RelaxedFESparseRanker(
                    target_ks=[kt], lambda2_screen=l2_scr,
                    lambda2_refit_grid=DEFAULT_LAMBDA2_GRID, eps=1e-4, pair_mode=pm, cv_folds=3,
                ).fit(train, X_tr_d)
                r_rk = eval_scores_full(test, rk.score(X_te_d), rk.fit_info_["nnz"], f"Relaxed FE-Sparse (tau={tau}, {pm}, |S|={kt}, l2={rk.best_lambda2_refit_})")
                r_rk["cv_mean"] = rk.fit_info_["best_cv_mean"]
                rows.append(r_rk)
                if kt == 30:
                    w30 = rk.w_
                    nz = sorted(np.flatnonzero(np.abs(w30) > 1e-8), key=lambda i: -abs(w30[i]))
                    rel30_weights[pm] = [
                        dict(rank=k + 1, feature=fnames_d[i], weight=float(w30[i]), direction=("failure (+)" if w30[i] > 0 else "success (-)"))
                        for k, i in enumerate(nz)
                    ]

        for r in rows:
            print(
                f"  {r['model']:68s} | CV={r['cv_mean']:.4f} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} | nnz={r['nnz']}",
                flush=True,
            )

        tau_results[str(tau)] = dict(
            dedup_info=jinfo,
            rows=rows,
            rel30_weights=rel30_weights,
        )

    # Pick best tau strictly by train CV of Relaxed FE-Sparse (|S|=30, all_task) (tie-break FE-Ridge CV)
    best_tau = max(
        [0.85, 0.80],
        key=lambda t: (
            next(r["cv_mean"] for r in tau_results[str(t)]["rows"] if "Relaxed FE-Sparse" in r["model"] and "all_task" in r["model"] and "|S|=30" in r["model"]),
            next(r["cv_mean"] for r in tau_results[str(t)]["rows"] if "FE-Ridge" in r["model"] and "all_task" in r["model"]),
        ),
    )
    print(f"\n  Train-CV selected best Jaccard tau = {best_tau}", flush=True)
    return X_tr_full, X_te_full, fnames_full, tau_results, best_tau


def run_test2_fexgb_indist(train: pd.DataFrame, test: pd.DataFrame, X_tr_full: np.ndarray, X_te_full: np.ndarray, fnames_full: list, best_tau: float):
    """Test 2A: Native XGBRanker vs FE-XGBRanker (3-round BCD) on seed 4101 in-distribution."""
    print("\n=== TEST 2A: Native XGBRanker vs FE-XGBRanker (seed 4101 in-dist) ===", flush=True)
    kept_idx, _ = jaccard_dedup_motifs(X_tr_full, fnames_full, tau=best_tau)
    X_tr_d = X_tr_full[:, kept_idx]
    X_te_d = X_te_full[:, kept_idx]

    # Native XGBRanker on full 410d & deduped
    sc_xgb_full, nnz_xgb_full, _ = fit_xgb_ranker_cv(train, X_tr_full, X_te_full, fast=False)
    sc_xgb_dedup, nnz_xgb_dedup, _ = fit_xgb_ranker_cv(train, X_tr_d, X_te_d, fast=False)

    # FE-XGBRanker (all_task & tm_union_th) on full 410d & deduped
    fexgb_full_all = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", cv_folds=3, seed=4101).fit(train, X_tr_full)
    fexgb_full_tmth = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="tm_union_th", cv_folds=3, seed=4101).fit(train, X_tr_full)
    fexgb_dedup_all = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", cv_folds=3, seed=4101).fit(train, X_tr_d)

    rows = [
        eval_scores_full(test, sc_xgb_full, nnz_xgb_full, "Native Task-Grouped XGBRanker (410d)"),
        eval_scores_full(test, fexgb_full_all.score(X_te_full), fexgb_full_all.fit_info_["nnz"], "FE-XGBRanker (410d, 3-round BCD, all_task)"),
        eval_scores_full(test, fexgb_full_tmth.score(X_te_full), fexgb_full_tmth.fit_info_["nnz"], "FE-XGBRanker (410d, 3-round BCD, tm_union_th)"),
        eval_scores_full(test, sc_xgb_dedup, nnz_xgb_dedup, f"Native Task-Grouped XGBRanker (dedup tau={best_tau})"),
        eval_scores_full(test, fexgb_dedup_all.score(X_te_d), fexgb_dedup_all.fit_info_["nnz"], f"FE-XGBRanker (dedup tau={best_tau}, 3-round BCD, all_task)"),
    ]
    for r in rows:
        print(
            f"  {r['model']:62s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} | nnz={r['nnz']}",
            flush=True,
        )
    return rows, dict(
        full_all=fexgb_full_all.fit_info_,
        full_tmth=fexgb_full_tmth.fit_info_,
        dedup_all=fexgb_dedup_all.fit_info_,
    )


def run_test2_semisynthetic(real_df: pd.DataFrame, reps: int = 10):
    """Test 2C: Semi-synthetic Joint (s=1.5 & 3.0) + Task (s=3.0), 10 reps: Native XGBRanker vs FE-XGBRanker."""
    print("\n=== TEST 2C: Semi-Synthetic Probe (Native XGBRanker vs FE-XGBRanker, 10 reps) ===", flush=True)
    t0 = time.time()
    out_rows = []
    configs = [("task", 3.0), ("joint", 1.5), ("joint", 3.0)]
    fixed_xgb_p = dict(
        n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5,
    )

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

            def _learned_dirs(model, X_ref):
                """Zero-leakage marginal directional effect of each binary feature inside trained tree model."""
                dirs = np.zeros(X_ref.shape[1], dtype=np.float64)
                # Use 1000-row subsample for fast exact marginal finite difference
                sub = X_ref[:min(1000, len(X_ref))]
                for j in range(X_ref.shape[1]):
                    x1 = sub.copy(); x1[:, j] = 1.0
                    x0 = sub.copy(); x0[:, j] = 0.0
                    diff = float(np.mean(model.predict(x1) - model.predict(x0)))
                    dirs[j] = np.sign(diff) if abs(diff) > 1e-12 else 0.0
                return dirs

            def _rec(mname, ix, dirs):
                direct = np.array([roles[j] == "direct" for j in ix])
                pseudo = np.array([roles[j] == "context_only" for j in ix])
                replicated = (np.sign(b.iloc[ix].tm_delta.to_numpy()) == dirs[ix]) & (
                    np.sign(b.iloc[ix].th_delta.to_numpy()) == dirs[ix]
                )
                out_rows.append(dict(
                    regime=regime, strength=strength, rep=rep, method=mname,
                    precision_at4=float(np.sum(direct) / 4.0),
                    false_context_at4=float(np.sum(pseudo) / 4.0),
                    direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == dirs[j] for j in ix) / 4.0),
                    heldout_direction=float(np.sum(replicated) / 4.0),
                ))

            # 1. Native Task-Grouped XGBRanker
            order = np.argsort(train["task_group"].to_numpy(), kind="stable")
            _, qid = np.unique(train["task_group"].to_numpy()[order], return_inverse=True)
            xm = xgb.XGBRanker(objective="rank:pairwise", tree_method="hist", n_jobs=1, random_state=6100 + rep, **fixed_xgb_p)
            xm.fit(X_tr[order], y_tr[order].astype(np.float32), qid=qid, verbose=False)
            ix_nat = np.argsort(-xm.feature_importances_)[:4]
            _rec("native_xgb_ranker", ix_nat, _learned_dirs(xm, X_tr))

            # 2. FE-XGBRanker (3-round BCD with base_margin = eta[b,m,h])
            fex = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", seed=6100 + rep)
            fex.fit(train_fe, X_tr, fixed_params=fixed_xgb_p)
            ix_fex = np.argsort(-fex.model_.feature_importances_)[:4]
            _rec("fe_xgb_ranker", ix_fex, _learned_dirs(fex.model_, X_tr))

            # 3. FE-Ridge reference (for side-by-side table)
            fe_r = FEElasticNetRanker(ridge_only=True, lambda2_grid=[1e-3, 1e-2, 0.1], eps=1e-4, pair_mode="all_task").fit(train_fe, X_tr)
            ix_fer = np.argsort(-np.abs(fe_r.w_))[:4]
            _rec("fe_ridge", ix_fer, np.sign(fe_r.w_))

            # 4. Oracle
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

        print(f"  [semisyn-1.8] regime={regime} s={strength} done ({time.time()-t0:.1f}s)", flush=True)

    ss_df = pd.DataFrame(out_rows)
    ss_df.to_csv(OUT / "semisynthetic_v18.csv", index=False)
    ss_sum = (
        ss_df.groupby(["regime", "strength", "method"])[
            ["precision_at4", "false_context_at4", "direct_correct_sign_at4", "heldout_direction"]
        ]
        .mean()
        .reset_index()
    )
    print(ss_sum.to_string(index=False), flush=True)
    return ss_sum


def run_ood_step18(train_base: pd.DataFrame, test_base: pd.DataFrame, records: dict, best_tau: float):
    """LOHO (4 harnesses) & LOMO (5 models) comparing:
       - Deduped FE-Ridge (all_task & tm_union_th)
       - Deduped Relaxed FE-Sparse (|S|=30, all_task & tm_union_th)
       - Native Task-Grouped XGBRanker (410d)
       - FE-XGBRanker (410d, 3-round BCD)
       - FE-XGBRanker (dedup, 3-round BCD)
    """
    t0 = time.time()
    loho_harnesses = ["claude_code", "openai_solo", "smolagents_code", "tool_calling"]
    lomo_models = sorted(train_base["model"].unique().tolist())
    ood_l2 = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 1.0]
    fast_xgb_grid = [
        dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
        dict(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5),
    ]

    def _run_axis(axis_name, holdouts, metric_cols, metric_len_cols, include_dedup_fe=True):
        rows = []
        for h_val in holdouts:
            tr_sub = train_base[train_base[axis_name] != h_val].reset_index(drop=True)
            te_sub = test_base[test_base[axis_name] == h_val].reset_index(drop=True)

            ext = V2FeatureExtractor(mode="full_v2_clean")
            X_tr_full = ext.fit_transform(tr_sub, records, standardize=False)
            X_te_full = ext.transform(te_sub, records, standardize=False)
            kept_idx, _ = jaccard_dedup_motifs(X_tr_full, ext.feature_names_, tau=best_tau)
            X_tr_d = X_tr_full[:, kept_idx]
            X_te_d = X_te_full[:, kept_idx]

            model_scores = {}

            # Native XGBRanker (410d)
            sc_xgb, nnz_xgb, _ = fit_xgb_ranker_cv(tr_sub, X_tr_full, X_te_full, fast=True)
            model_scores["Native XGBRanker (full v2)"] = (sc_xgb, nnz_xgb)

            # FE-XGBRanker (full v2, 3-round BCD)
            fex_f = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", param_grid=fast_xgb_grid, cv_folds=3, seed=4101).fit(tr_sub, X_tr_full)
            model_scores["FE-XGBRanker (full v2, 3-round BCD)"] = (fex_f.score(X_te_full), fex_f.fit_info_["nnz"])

            # FE-XGBRanker (dedup, 3-round BCD)
            fex_d = FEXGBRanker(n_rounds=3, eps=1e-4, pair_mode="all_task", param_grid=fast_xgb_grid, cv_folds=3, seed=4101).fit(tr_sub, X_tr_d)
            model_scores[f"FE-XGBRanker (dedup tau={best_tau})"] = (fex_d.score(X_te_d), fex_d.fit_info_["nnz"])

            # Deduped FE-Ridge (all_task)
            fr_all = FEElasticNetRanker(ridge_only=True, lambda2_grid=ood_l2, eps=1e-4, pair_mode="all_task", cv_folds=3).fit(tr_sub, X_tr_d)
            model_scores[f"FE-Ridge (dedup tau={best_tau}, all_task)"] = (fr_all.score(X_te_d), fr_all.fit_info_["nnz"])

            if include_dedup_fe:
                # Deduped FE-Ridge (tm_union_th)
                fr_tmth = FEElasticNetRanker(ridge_only=True, lambda2_grid=ood_l2, eps=1e-4, pair_mode="tm_union_th", cv_folds=3).fit(tr_sub, X_tr_d)
                model_scores[f"FE-Ridge (dedup tau={best_tau}, tm_union_th)"] = (fr_tmth.score(X_te_d), fr_tmth.fit_info_["nnz"])

                # Deduped Relaxed FE-Sparse (|S|=30, all_task)
                rel_all = RelaxedFESparseRanker(target_ks=[30], lambda2_screen=0.05, lambda2_refit_grid=ood_l2, eps=1e-4, pair_mode="all_task", cv_folds=3).fit(tr_sub, X_tr_d)
                model_scores[f"Relaxed FE-Sparse (dedup tau={best_tau}, |S|=30, all_task)"] = (rel_all.score(X_te_d), rel_all.fit_info_["nnz"])

                # Deduped Relaxed FE-Sparse (|S|=30, tm_union_th)
                rel_tmth = RelaxedFESparseRanker(target_ks=[30], lambda2_screen=0.05, lambda2_refit_grid=ood_l2, eps=1e-4, pair_mode="tm_union_th", cv_folds=3).fit(tr_sub, X_tr_d)
                model_scores[f"Relaxed FE-Sparse (dedup tau={best_tau}, |S|=30, tm_union_th)"] = (rel_tmth.score(X_te_d), rel_tmth.fit_info_["nnz"])

            for mname, (sc, nnz) in model_scores.items():
                d_main = paired_concordance_detailed(te_sub, sc, metric_cols)
                d_len = paired_concordance_detailed(te_sub, sc, metric_len_cols)
                rows.append(dict(
                    axis=axis_name, heldout=h_val, model=mname, nnz=int(nnz),
                    main_conc=d_main["concordance"], main_tasks=d_main["n_tasks"],
                    len_conc=d_len["concordance"], len_tasks=d_len["n_tasks"],
                ))
            print(f"  [OOD-1.8 {axis_name}] heldout={h_val} done ({time.time()-t0:.1f}s)", flush=True)
        return rows

    print("\n=== Running LOHO Cold Transfer (Step 1.8) ===", flush=True)
    loho_rows = _run_axis("harness", loho_harnesses, ["task_group", "harness"], ["task_group", "harness", "length_bin"], include_dedup_fe=True)
    print("\n=== Running LOMO Cold Transfer (Step 1.8) ===", flush=True)
    lomo_rows = _run_axis("model", lomo_models, ["task_group", "model"], ["task_group", "model", "length_bin"], include_dedup_fe=False)

    print("\n--- LOHO Mean Summary (Step 1.8) ---", flush=True)
    print(pd.DataFrame(loho_rows).groupby("model")[["main_conc", "len_conc", "nnz"]].mean().round(4), flush=True)
    print("\n--- LOMO Mean Summary (Step 1.8) ---", flush=True)
    print(pd.DataFrame(lomo_rows).groupby("model")[["main_conc", "len_conc", "nnz"]].mean().round(4), flush=True)
    return loho_rows, lomo_rows


def main():
    t0 = time.time()
    df_all = pd.DataFrame(map(json.loads, (DATA / "traces.jsonl").open()))
    records, _ = build_unified_event_cache_v15(force=False)

    df = df_all[df_all.n_spans >= 3].reset_index(drop=True)
    tr_idx, te_idx = split(df, 4101)
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)

    # Test 1
    X_tr_full, X_te_full, fnames_full, tau_results, best_tau = run_test1_jaccard_dedup(train, test, records)

    # Test 2A: In-distribution FE-XGBRanker
    fexgb_indist, fexgb_info = run_test2_fexgb_indist(train, test, X_tr_full, X_te_full, fnames_full, best_tau)

    # Test 2C: Semi-synthetic FE-XGBRanker
    ss_sum = run_test2_semisynthetic(df_all, reps=10)

    # Test 1B + 2B: LOHO & LOMO
    loho_rows, lomo_rows = run_ood_step18(train, test, records, best_tau)

    payload = dict(
        elapsed_sec=round(time.time() - t0, 2),
        best_tau=best_tau,
        test1_tau_results=tau_results,
        test2_fexgb_indist=fexgb_indist,
        test2_fexgb_info=fexgb_info,
        test2_semisynthetic=ss_sum.to_dict(orient="records"),
        loho_rows=loho_rows,
        lomo_rows=lomo_rows,
    )
    (OUT / "step1_8_results.json").write_text(json.dumps(payload, indent=2))
    print(f"\n=== STEP 1.8 ALL DONE in {time.time() - t0:.1f}s -> results_v2_probe/step1_8_results.json ===", flush=True)


if __name__ == "__main__":
    main()
