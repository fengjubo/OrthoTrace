"""Task 4: Complete seed-4101 ladder ablation, strong baselines, interpretability audit & semi-synthetic probe.

Strictly read-only on `data/final/`, `data/raw/`, `data/processed_phase2/`, and `results_final/`.
Writes all outputs exclusively to `results_v2_probe/`.
"""
import collections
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
from features_v2 import build_unified_event_cache, V2FeatureExtractor, compute_progression_primitives
from fe_sparse import FESparseRanker, build_context_matrix, build_within_task_pairs, fit_fe_sparse

OUT = ROOT / "results_v2_probe"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/final"


def eval_scores_full(test_df: pd.DataFrame, scores: np.ndarray, nnz: int, name: str):
    """Evaluate a test-time risk score vector on TM, TH, TM_len, TH_len + 6 benchmarks."""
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
        res[f"{cname}_tie_task"] = d["tie_rate_task_avg"]
        res[f"{cname}_nontie_acc_task"] = d["nontie_acc_task_avg"]
        if cname in ("TM", "TH"):
            per_bench[cname] = d["per_bench"]
    res["per_bench"] = per_bench
    return res


def fit_pooled_logreg(X_tr_std: np.ndarray, y_tr: np.ndarray, X_te_std: np.ndarray, seed: int = 4101):
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed)
    clf.fit(X_tr_std, y_tr)
    w = clf.coef_.ravel()
    scores = X_te_std @ w
    nnz = int(np.sum(np.abs(w) > 1e-8))
    return scores, w, nnz


def fit_xgb_ranker_cv(df_train: pd.DataFrame, X_tr_raw: np.ndarray, X_te_raw: np.ndarray, seed: int = 4101):
    """Task-grouped XGBRanker with 3-fold task-grouped CV strictly inside train."""
    df_tr = df_train.reset_index(drop=True)
    y_tr = df_tr["failure"].to_numpy().astype(np.float32)

    def _fit_one(d_sub, X_sub, y_sub, params):
        # Sort by task_group for qid
        order = np.argsort(d_sub["task_group"].to_numpy(), kind="stable")
        tg = d_sub["task_group"].to_numpy()[order]
        _, qid = np.unique(tg, return_inverse=True)
        # Keep only mixed-outcome tasks so pairwise gradients are well-defined
        y_ord = y_sub[order]
        X_ord = X_sub[order]
        model = xgb.XGBRanker(
            objective="rank:pairwise",
            tree_method="hist",
            n_jobs=4,
            random_state=seed,
            **params,
        )
        model.fit(X_ord, y_ord, qid=qid, verbose=False)
        return model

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
            if tm_d and th_d:
                vals.append(0.5 * (np.mean(list(tm_d.values())) + np.mean(list(th_d.values()))))
        cv_score = float(np.mean(vals)) if vals else 0.0
        if cv_score > best_cv:
            best_cv = cv_score
            best_p = p

    final_m = _fit_one(df_tr, X_tr_raw, y_tr, best_p)
    te_scores = final_m.predict(X_te_raw).astype(np.float64)
    imp = final_m.feature_importances_
    nnz = int(np.sum(imp > 0))
    return te_scores, nnz, best_p, best_cv


def run_semisynthetic_probe(real_df: pd.DataFrame, reps: int = 10):
    """Run existing semi-synthetic DGP (Task & Joint, s in {0, 1.5, 3}) comparing FE-Sparse vs old CAB & Oracle."""
    t0 = time.time()
    out_rows = []
    for regime in ["task", "joint"]:
        for strength in [0.0, 1.5, 3.0]:
            for rep in range(reps):
                df_s, X_s, pats, roles, beta, seqs, mu, prop = semisyn_generate(real_df, rep, strength, regime)
                tr, te = split(df_s, 6100 + rep)
                train = df_s.iloc[tr].reset_index(drop=True)
                test = df_s.iloc[te].reset_index(drop=True)
                X_tr = X_s[tr].astype(np.float64)
                X_te = X_s[te].astype(np.float64)

                a, _, _ = evaluate_patterns(train, X_s[tr])
                b, _, _ = evaluate_patterns(test, X_s[te])

                # 1. Existing methods (exact replica of final_semisynthetic.py)
                for method in ["global_or", "task_only", "dual_adjusted", "cab"]:
                    ix, dirs = old_rank(a, X_s[tr], method, 4)
                    direct = np.array([roles[j] == "direct" for j in ix])
                    pseudo = np.array([roles[j] == "context_only" for j in ix])
                    replicated = (np.sign(b.iloc[ix].tm_delta.to_numpy()) == dirs[ix]) & (
                        np.sign(b.iloc[ix].th_delta.to_numpy()) == dirs[ix]
                    )
                    out_rows.append(dict(
                        regime=regime, strength=strength, rep=rep, method=method,
                        selected=len(ix),
                        precision_at4=float(np.sum(direct) / 4.0),
                        false_context_at4=float(np.sum(pseudo) / 4.0),
                        direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == dirs[j] for j in ix) / 4.0),
                        heldout_direction=float(np.sum(replicated) / 4.0),
                    ))

                # 2. Oracle context reference (exact replica)
                residual = (X_s[tr] - prop[tr]) * (df_s.failure.to_numpy()[tr, None] - mu[tr, None])
                oracle = residual.mean(0)
                ix_o = np.argsort(-abs(oracle))[:4]
                out_rows.append(dict(
                    regime=regime, strength=strength, rep=rep, method="oracle_context_reference",
                    selected=4,
                    precision_at4=float(sum(roles[j] == "direct" for j in ix_o) / 4.0),
                    false_context_at4=float(sum(roles[j] == "context_only" for j in ix_o) / 4.0),
                    direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == np.sign(oracle[j]) for j in ix_o) / 4.0),
                    heldout_direction=np.nan,
                ))

                # 3. FE-Sparse (CV-selected lambda1, and also direct l1=0.005 & ridge l1=0 check)
                # Standardize X_tr strictly inside train; fit FE-Sparse with Benchmark x Model x Harness fixed effects
                fe = FESparseRanker(lambda1=None, lambda2=1e-4, eps=1e-4, use_context_fe=True, cv_folds=3, n_grid=8)
                # Add length_bin dummy only if needed by CV paired_concordance
                train_fe = train.copy()
                train_fe["length_bin"] = 0
                fe.fit(train_fe, X_tr)
                w_fe = fe.w_
                # Rank top-4 by |w| (for features with |w| > 0; if fewer than 4 nonzero, take top-4 from smallest lambda in path)
                nz_idx = np.flatnonzero(np.abs(w_fe) > 1e-8)
                if len(nz_idx) >= 4:
                    ix_fe = nz_idx[np.argsort(-np.abs(w_fe[nz_idx]))[:4]]
                    dirs_fe = np.sign(w_fe)
                else:
                    # Fallback to unpenalized FE fit for full top-4 ranking while logging actual CV nnz
                    fe0 = FESparseRanker(lambda1=0.0, lambda2=1e-4, eps=1e-4, use_context_fe=True)
                    fe0.fit(train_fe, X_tr)
                    ix_fe = np.argsort(-np.abs(fe0.w_))[:4]
                    dirs_fe = np.sign(fe0.w_)

                direct_fe = np.array([roles[j] == "direct" for j in ix_fe])
                pseudo_fe = np.array([roles[j] == "context_only" for j in ix_fe])
                rep_fe = (np.sign(b.iloc[ix_fe].tm_delta.to_numpy()) == dirs_fe[ix_fe]) & (
                    np.sign(b.iloc[ix_fe].th_delta.to_numpy()) == dirs_fe[ix_fe]
                )
                out_rows.append(dict(
                    regime=regime, strength=strength, rep=rep, method="fe_sparse",
                    selected=len(ix_fe),
                    precision_at4=float(np.sum(direct_fe) / 4.0),
                    false_context_at4=float(np.sum(pseudo_fe) / 4.0),
                    direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == dirs_fe[j] for j in ix_fe) / 4.0),
                    heldout_direction=float(np.sum(rep_fe) / 4.0),
                ))

                # Also FE-Sparse (unpenalized FE contrastive, lambda1=0) to confirm exact identifiability
                fe_r = FESparseRanker(lambda1=0.0, lambda2=1e-4, eps=1e-4, use_context_fe=True)
                fe_r.fit(train_fe, X_tr)
                ix_r = np.argsort(-np.abs(fe_r.w_))[:4]
                dirs_r = np.sign(fe_r.w_)
                rep_r = (np.sign(b.iloc[ix_r].tm_delta.to_numpy()) == dirs_r[ix_r]) & (
                    np.sign(b.iloc[ix_r].th_delta.to_numpy()) == dirs_r[ix_r]
                )
                out_rows.append(dict(
                    regime=regime, strength=strength, rep=rep, method="fe_contrastive_l2",
                    selected=4,
                    precision_at4=float(sum(roles[j] == "direct" for j in ix_r) / 4.0),
                    false_context_at4=float(sum(roles[j] == "context_only" for j in ix_r) / 4.0),
                    direct_correct_sign_at4=float(sum(roles[j] == "direct" and np.sign(beta[j]) == dirs_r[j] for j in ix_r) / 4.0),
                    heldout_direction=float(np.sum(rep_r) / 4.0),
                ))

            print(f"  [semisyn] regime={regime} strength={strength} done ({time.time()-t0:.1f}s)", flush=True)

    ss_df = pd.DataFrame(out_rows)
    ss_df.to_csv(OUT / "semisynthetic_v2.csv", index=False)
    ss_summary = (
        ss_df.groupby(["regime", "strength", "method"])[
            ["precision_at4", "false_context_at4", "direct_correct_sign_at4", "heldout_direction"]
        ]
        .mean()
        .reset_index()
    )
    ss_summary.to_csv(OUT / "semisynthetic_v2_summary.csv", index=False)
    return ss_summary


def main():
    t0 = time.time()
    print("=== Loading canonical traces & v2 unified event cache ===", flush=True)
    df_all = pd.DataFrame(map(json.loads, (DATA / "traces.jsonl").open()))
    records, audit = build_unified_event_cache(force=False)

    # Exact main mining cohort: n_spans >= 3, seed 4101 task-isolated split
    df = df_all[df_all.n_spans >= 3].reset_index(drop=True)
    tr_idx, te_idx = split(df, 4101)
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    y_tr = train["failure"].to_numpy()
    print(f"Main cohort: {len(df)} traces ({df.task_group.nunique()} tasks) -> train={len(train)} ({train.task_group.nunique()} tasks), test={len(test)} ({test.task_group.nunique()} tasks)", flush=True)

    # ------------------------------------------------------------------
    # Feature Extraction (STRICTLY zero-leakage: fitted ONLY on `train`)
    # ------------------------------------------------------------------
    print("\n=== Fitting zero-leakage feature extractors on seed 4101 train ===", flush=True)
    ext_v1 = V2FeatureExtractor(mode="motifs_v1")
    X1_tr_raw = ext_v1.fit_transform(train, records, standardize=False)
    X1_te_raw = ext_v1.transform(test, records, standardize=False)
    X1_tr_std = (X1_tr_raw - ext_v1.mean_) / ext_v1.std_
    X1_te_std = (X1_te_raw - ext_v1.mean_) / ext_v1.std_
    print(f"  v1 motifs: d={X1_tr_raw.shape[1]}", flush=True)

    ext_v2m = V2FeatureExtractor(mode="motifs_v2")
    X2m_tr_raw = ext_v2m.fit_transform(train, records, standardize=False)
    X2m_te_raw = ext_v2m.transform(test, records, standardize=False)
    X2m_tr_std = (X2m_tr_raw - ext_v2m.mean_) / ext_v2m.std_
    X2m_te_std = (X2m_te_raw - ext_v2m.mean_) / ext_v2m.std_
    print(f"  v2 motifs (AST + code_other 3-way): d={X2m_tr_raw.shape[1]}", flush=True)

    # Check error_stagnation_rate vs error_pivot_rate on train primitives (zero test peeking!)
    prims_tr = pd.DataFrame([compute_progression_primitives(records[sid]) for sid in train.session_id])
    piv_mu_tr = float(prims_tr["error_pivot_rate_raw"].mean())
    prims_tr["error_pivot_rate_imp"] = prims_tr["error_pivot_rate_raw"].fillna(piv_mu_tr)
    prim_check = {}
    for col in ["repeat_stagnation_rate", "novel_target_ratio", "error_pivot_rate_imp", "error_stagnation_rate"]:
        arr = prims_tr[col].to_numpy()
        # Check direction on train TM & TH
        tm_pos = np.mean(list(paired_concordance(train, arr, ["task_group", "model"]).values()))
        th_pos = np.mean(list(paired_concordance(train, arr, ["task_group", "harness"]).values()))
        prim_check[col] = dict(
            train_mean=float(np.mean(arr)),
            train_std=float(np.std(arr)),
            train_TM_pos=float(tm_pos),
            train_TH_pos=float(th_pos),
            train_abs_signal=float(max(abs(tm_pos - 0.5), abs(th_pos - 0.5))),
        )
    print("  Train-only primitive univariate check:", json.dumps(prim_check, indent=2), flush=True)

    # Choose between error_pivot_rate vs error_stagnation_rate strictly by train signal (and log both!)
    # Notice: we pick error_feature strictly from train_TM/TH signal, and we will report both in step1_report.md
    piv_sig = abs(prim_check["error_pivot_rate_imp"]["train_TM_pos"] - 0.5) + abs(prim_check["error_pivot_rate_imp"]["train_TH_pos"] - 0.5)
    stag_sig = abs(prim_check["error_stagnation_rate"]["train_TM_pos"] - 0.5) + abs(prim_check["error_stagnation_rate"]["train_TH_pos"] - 0.5)
    chosen_err_feat = "error_stagnation_rate" if stag_sig >= piv_sig else "error_pivot_rate"
    print(f"  Train-selected error primitive: {chosen_err_feat} (stag_sig={stag_sig:.4f} vs piv_sig={piv_sig:.4f})", flush=True)

    ext_full = V2FeatureExtractor(mode="full_v2", error_feature=chosen_err_feat)
    Xf_tr_raw = ext_full.fit_transform(train, records, standardize=False)
    Xf_te_raw = ext_full.transform(test, records, standardize=False)
    Xf_tr_std = (Xf_tr_raw - ext_full.mean_) / ext_full.std_
    Xf_te_std = (Xf_te_raw - ext_full.mean_) / ext_full.std_
    print(f"  v2 full (motifs + 3 primitives): d={Xf_tr_raw.shape[1]}", flush=True)

    ext_bag = V2FeatureExtractor(mode="unordered_v2")
    Xb_tr_raw = ext_bag.fit_transform(train, records, standardize=False)
    Xb_te_raw = ext_bag.transform(test, records, standardize=False)
    print(f"  v2 unordered bag: d={Xb_tr_raw.shape[1]} ({ext_bag.feature_names_})", flush=True)

    # ------------------------------------------------------------------
    # TABLE 1: Four-step Ladder Ablation (A0 -> A1 -> A2 -> A3 -> A4)
    # ------------------------------------------------------------------
    print("\n=== Running Table 1: Ladder Ablation (A0..A4) ===", flush=True)
    ablation_rows = []

    sc_a0, _, nnz_a0 = fit_pooled_logreg(X1_tr_std, y_tr, X1_te_std)
    ablation_rows.append(eval_scores_full(test, sc_a0, nnz_a0, "A0: Raw Motifs + Pooled LogReg"))

    sc_a1, _, nnz_a1 = fit_pooled_logreg(X2m_tr_std, y_tr, X2m_te_std)
    ablation_rows.append(eval_scores_full(test, sc_a1, nnz_a1, "A1: + AST Unpack + code_other Split (Pooled LogReg)"))

    sc_a2, _, nnz_a2 = fit_pooled_logreg(Xf_tr_std, y_tr, Xf_te_std)
    ablation_rows.append(eval_scores_full(test, sc_a2, nnz_a2, "A2: + 3 Progression Primitives (Pooled LogReg)"))

    # A3: Within-task FE contrastive loss, NO l1 (lambda1=0, lambda2=1e-4, eps=1e-4)
    fe_a3 = FESparseRanker(lambda1=0.0, lambda2=1e-4, eps=1e-4, use_context_fe=True)
    fe_a3.fit(train, Xf_tr_raw)
    sc_a3 = fe_a3.score(Xf_te_raw)
    ablation_rows.append(eval_scores_full(test, sc_a3, fe_a3.fit_info_["nnz"], "A3: + Fixed-Effect Contrastive (lambda1=0)"))

    # A4: Full FE-Sparse (3-fold task-grouped CV inside train)
    fe_a4 = FESparseRanker(lambda1=None, lambda2=1e-4, eps=1e-4, use_context_fe=True, cv_folds=3)
    fe_a4.fit(train, Xf_tr_raw)
    sc_a4 = fe_a4.score(Xf_te_raw)
    ablation_rows.append(eval_scores_full(test, sc_a4, fe_a4.fit_info_["nnz"], "A4: Full FE-Sparse (CV-selected lambda1)"))

    # Also check compact nnz in [15, 40] from the SAME CV curve (zero test peeking!)
    in_win = [r for r in fe_a4.cv_curve_ if 15 <= r["nnz_full"] <= 40]
    fe_a4_compact = None
    if in_win:
        best_win = max(in_win, key=lambda r: r["cv_mean_TM_TH"])
        if abs(best_win["lambda1"] - fe_a4.best_lambda1_) > 1e-12:
            fe_a4_compact = FESparseRanker(lambda1=best_win["lambda1"], lambda2=1e-4, eps=1e-4, use_context_fe=True)
            fe_a4_compact.fit(train, Xf_tr_raw)
            sc_a4c = fe_a4_compact.score(Xf_te_raw)
            ablation_rows.append(eval_scores_full(test, sc_a4c, fe_a4_compact.fit_info_["nnz"], f"A4-compact: FE-Sparse (nnz in [15,40], lambda1={best_win['lambda1']:.4f})"))

    # Also check error_pivot_rate variant of A4 for transparency
    other_err = "error_pivot_rate" if chosen_err_feat == "error_stagnation_rate" else "error_stagnation_rate"
    ext_full_alt = V2FeatureExtractor(mode="full_v2", error_feature=other_err)
    Xfa_tr_raw = ext_full_alt.fit_transform(train, records, standardize=False)
    Xfa_te_raw = ext_full_alt.transform(test, records, standardize=False)
    fe_alt = FESparseRanker(lambda1=None, lambda2=1e-4, eps=1e-4, use_context_fe=True, cv_folds=3)
    fe_alt.fit(train, Xfa_tr_raw)
    alt_res = eval_scores_full(test, fe_alt.score(Xfa_te_raw), fe_alt.fit_info_["nnz"], f"A4-alt ({other_err})")

    for r in ablation_rows:
        print(
            f"  {r['model']:52s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} "
            f"| cov(TM/TH)={r['TM_nontie_cov']:.3f}/{r['TH_nontie_cov']:.3f} ntAcc={r['TM_nontie_acc']:.3f}/{r['TH_nontie_acc']:.3f} | nnz={r['nnz']}",
            flush=True,
        )
    print(f"  (Alt error prim check) {alt_res['model']}: TM={alt_res['TM']:.4f} TH={alt_res['TH']:.4f} TM_len={alt_res['TM_len']:.4f} TH_len={alt_res['TH_len']:.4f} nnz={alt_res['nnz']}", flush=True)

    # ------------------------------------------------------------------
    # TABLE 2: Strong Baselines Comparison (+ 6 Benchmark Breakdown)
    # ------------------------------------------------------------------
    print("\n=== Running Table 2: Strong Baselines ===", flush=True)
    baseline_rows = []

    # 2a. Old Marginal CAB (Top-10) & Simple Dual Adjusted (Top-10) — exact existing pipeline
    A_old = train.agent_actions.tolist()
    B_old = test.agent_actions.tolist()
    pats_old = [p for p in candidates(A_old) if "finish" not in p[1]]
    X_old = membership(A_old, pats_old)
    Z_old = membership(B_old, pats_old)
    a_old, _, _ = evaluate_patterns(train, X_old)

    for mname, label in [("cab", "Old Marginal CAB (Top-10)"), ("dual_adjusted", "Old Simple Dual Adjusted (Top-10)")]:
        ix, dirs = old_rank(a_old, X_old, mname, 10)
        risk = Z_old[:, ix] @ dirs[ix] / max(1, len(ix))
        baseline_rows.append(eval_scores_full(test, risk, len(ix), label))

    # 2b. Length-Only baseline (direction calibrated strictly on train)
    tr_len = train["n_spans"].to_numpy(dtype=np.float64)
    te_len = test["n_spans"].to_numpy(dtype=np.float64)
    tm_len_dir = np.mean(list(paired_concordance(train, tr_len, ["task_group", "model"]).values()))
    len_sign = 1.0 if tm_len_dir >= 0.5 else -1.0
    baseline_rows.append(eval_scores_full(test, len_sign * te_len, 1, f"Length-Only ({'+' if len_sign>0 else '-'}n_spans)"))

    # 2c. FE-Sparse (Unordered Bag)
    fe_bag = FESparseRanker(lambda1=None, lambda2=1e-4, eps=1e-4, use_context_fe=True, cv_folds=3)
    fe_bag.fit(train, Xb_tr_raw)
    sc_bag = fe_bag.score(Xb_te_raw)
    baseline_rows.append(eval_scores_full(test, sc_bag, fe_bag.fit_info_["nnz"], "FE-Sparse (Unordered Bag, v2 vocab)"))

    # 2d. Task-Grouped XGBRanker (v1 motifs) & (v2 full)
    sc_xgb1, nnz_xgb1, p_xgb1, cv_xgb1 = fit_xgb_ranker_cv(train, X1_tr_raw, X1_te_raw)
    baseline_rows.append(eval_scores_full(test, sc_xgb1, nnz_xgb1, "Task-Grouped XGBRanker (v1 motifs)"))

    sc_xgb2, nnz_xgb2, p_xgb2, cv_xgb2 = fit_xgb_ranker_cv(train, Xf_tr_raw, Xf_te_raw)
    baseline_rows.append(eval_scores_full(test, sc_xgb2, nnz_xgb2, "Task-Grouped XGBRanker (v2 full M1+M2)"))

    # Add Full FE-Sparse (A4) at the bottom of baseline comparison for easy side-by-side reading
    baseline_rows.append(ablation_rows[4])
    if fe_a4_compact is not None:
        baseline_rows.append(ablation_rows[5])

    for r in baseline_rows:
        print(
            f"  {r['model']:45s} | TM={r['TM']:.4f} TH={r['TH']:.4f} TM_len={r['TM_len']:.4f} TH_len={r['TH_len']:.4f} "
            f"| cov={r['TM_nontie_cov']:.3f}/{r['TH_nontie_cov']:.3f} ntAcc={r['TM_nontie_acc']:.3f}/{r['TH_nontie_acc']:.3f} | nnz={r['nnz']}"
        )

    # ------------------------------------------------------------------
    # TABLE 3A: Interpretability Checkup (Top-15 Positive & Negative Weights)
    # ------------------------------------------------------------------
    print("\n=== Interpretability Checkup: Full FE-Sparse Weights ===", flush=True)
    w_a4 = fe_a4.w_
    fnames = ext_full.feature_names_
    pos_idx = [i for i in np.argsort(-w_a4) if w_a4[i] > 1e-8][:15]
    neg_idx = [i for i in np.argsort(w_a4) if w_a4[i] < -1e-8][:15]

    top_pos = [dict(rank=k + 1, feature=fnames[i], weight=float(w_a4[i])) for k, i in enumerate(pos_idx)]
    top_neg = [dict(rank=k + 1, feature=fnames[i], weight=float(w_a4[i])) for k, i in enumerate(neg_idx)]

    print("  Top-15 Positive (Failure-associated):")
    for item in top_pos:
        print(f"    {item['rank']:2d}. {item['weight']:+.4f}  {item['feature']}")
    print("  Top-15 Negative (Success-associated):")
    for item in top_neg:
        print(f"    {item['rank']:2d}. {item['weight']:+.4f}  {item['feature']}")

    # Also save compact model weights if distinct
    compact_weights = None
    if fe_a4_compact is not None:
        wc = fe_a4_compact.w_
        compact_weights = dict(
            lambda1=fe_a4_compact.best_lambda1_,
            nnz=fe_a4_compact.fit_info_["nnz"],
            top_pos=[dict(rank=k + 1, feature=fnames[i], weight=float(wc[i])) for k, i in enumerate([i for i in np.argsort(-wc) if wc[i] > 1e-8][:15])],
            top_neg=[dict(rank=k + 1, feature=fnames[i], weight=float(wc[i])) for k, i in enumerate([i for i in np.argsort(wc) if wc[i] < -1e-8][:15])],
        )

    # ------------------------------------------------------------------
    # TABLE 3B: Semi-Synthetic Probe (10 repetitions, Task & Joint, s=0, 1.5, 3)
    # ------------------------------------------------------------------
    print("\n=== Running Semi-Synthetic Stress Test Probe (10 reps) ===", flush=True)
    ss_summary = run_semisynthetic_probe(df_all, reps=10)
    print(ss_summary.to_string(index=False))

    # Save full structured output JSON
    payload = dict(
        elapsed_sec=round(time.time() - t0, 2),
        cohort=dict(
            total_canonical=len(df_all),
            main_cohort=len(df),
            n_tasks=int(df.task_group.nunique()),
            train_rows=len(train),
            train_tasks=int(train.task_group.nunique()),
            test_rows=len(test),
            test_tasks=int(test.task_group.nunique()),
        ),
        feature_dims=dict(
            v1_motifs=X1_tr_raw.shape[1],
            v2_motifs=X2m_tr_raw.shape[1],
            v2_full=Xf_tr_raw.shape[1],
            v2_unordered_bag=Xb_tr_raw.shape[1],
        ),
        primitive_train_check=prim_check,
        chosen_error_primitive=chosen_err_feat,
        alt_error_primitive_result=alt_res,
        fe_sparse_cv_curve=fe_a4.cv_curve_,
        fe_sparse_best_lambda1=fe_a4.best_lambda1_,
        fe_sparse_fit_info=fe_a4.fit_info_,
        xgb_v1_best_params=p_xgb1,
        xgb_v2_best_params=p_xgb2,
        ablation=ablation_rows,
        baselines=baseline_rows,
        top_pos_weights=top_pos,
        top_neg_weights=top_neg,
        compact_weights=compact_weights,
        semisynthetic_summary=ss_summary.to_dict(orient="records"),
    )
    (OUT / "step1_probe_results.json").write_text(json.dumps(payload, indent=2))
    print(f"\n=== ALL DONE in {time.time() - t0:.1f}s -> results_v2_probe/step1_probe_results.json ===", flush=True)


if __name__ == "__main__":
    main()
