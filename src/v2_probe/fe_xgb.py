"""Step 1.8 modules:
1. Unsupervised greedy Jaccard deduplication of binary motif columns (strictly on train).
2. Model-agnostic Fixed-Effect XGBRanker (`FE-XGBRanker`) via 3-round block coordinate descent
   passing context fixed effects `eta[b, m, h]` as `base_margin` during training, and
   discarding `eta` (`base_margin=0`) at test time.
"""
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/v2_probe"))

from phase2_common import paired_concordance
from fe_sparse import build_context_matrix, build_within_task_pairs


def _motif_sort_key(idx: int, name: str, support: float):
    """Priority: shorter pattern > family (unigram < ngram < subsequence) > higher support > alpha."""
    fam, _, pat = name.partition(":")
    plen = len(pat.split(" > ")) if pat else 1
    fam_rank = {"unigram": 0, "ngram": 1, "subsequence": 2}.get(fam, 3)
    return (plen, fam_rank, -support, name)


def jaccard_dedup_motifs(X_tr_raw: np.ndarray, feature_names: list, tau: float = 0.85):
    """Unsupervised greedy Jaccard deduplication on binary motif columns (zero label/test leakage).

    Continuous primitive columns (`prim:*`) are ALWAYS retained untouched.
    Returns (kept_indices, info_dict).
    """
    motif_idxs = [i for i, n in enumerate(feature_names) if not n.startswith("prim:")]
    prim_idxs = [i for i, n in enumerate(feature_names) if n.startswith("prim:")]

    if not motif_idxs:
        return np.array(prim_idxs, dtype=np.int64), dict(tau=tau, n_motifs_before=0, n_motifs_after=0, n_prims=len(prim_idxs))

    Xm = (X_tr_raw[:, motif_idxs] > 0.5).astype(np.float64)
    supp = Xm.sum(axis=0)
    inter = Xm.T @ Xm
    union = supp[:, None] + supp[None, :] - inter
    jacc = np.divide(inter, np.maximum(1.0, union))

    order_local = sorted(
        range(len(motif_idxs)),
        key=lambda li: _motif_sort_key(motif_idxs[li], feature_names[motif_idxs[li]], float(supp[li])),
    )

    kept_local = []
    clusters = {}
    for li in order_local:
        # Find if any already-kept representative has Jaccard > tau
        merged_into = None
        for rep in kept_local:
            if jacc[li, rep] > tau:
                merged_into = rep
                break
        if merged_into is None:
            kept_local.append(li)
            clusters[li] = [feature_names[motif_idxs[li]]]
        else:
            clusters[merged_into].append(feature_names[motif_idxs[li]])

    kept_global = [motif_idxs[li] for li in kept_local] + prim_idxs
    kept_global = sorted(kept_global)

    # Top merged clusters for audit transparency
    merged_examples = sorted(
        [(clusters[rep][0], len(members), members[1:5]) for rep, members in clusters.items() if len(members) > 1],
        key=lambda z: -z[1],
    )[:12]

    info = dict(
        tau=float(tau),
        n_motifs_before=len(motif_idxs),
        n_motifs_after=len(kept_local),
        n_merged=len(motif_idxs) - len(kept_local),
        n_prims=len(prim_idxs),
        total_after=len(kept_global),
        top_merged_clusters=[dict(rep=r, size=s, absorbed_sample=m) for r, s, m in merged_examples],
    )
    return np.array(kept_global, dtype=np.int64), info


def fit_eta_given_offset(
    f_offset: np.ndarray,
    e_idx: np.ndarray,
    C: int,
    pi: np.ndarray,
    pj: np.ndarray,
    pw: np.ndarray,
    eps: float = 1e-4,
    eta_init: np.ndarray = None,
) -> np.ndarray:
    """Exact strictly convex L-BFGS-B solve for context fixed effects eta given behavior offset f."""
    N = len(f_offset)
    x0 = np.zeros(C, dtype=np.float64) if eta_init is None else eta_init.astype(np.float64).copy()

    def _fg(eta):
        s = f_offset + eta[e_idx]
        z = s[pi] - s[pj]
        loss = float(np.dot(pw, np.logaddexp(0.0, -z))) + 0.5 * eps * float(np.dot(eta, eta))
        c = pw * expit(-z)
        g_s = np.bincount(pj, weights=c, minlength=N) - np.bincount(pi, weights=c, minlength=N)
        g_eta = np.bincount(e_idx, weights=g_s, minlength=C) + eps * eta
        return loss, g_eta

    opt = minimize(_fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-7})
    return opt.x


class FEXGBRanker:
    """Model-agnostic Fixed-Effect XGBRanker via R-round Block Coordinate Descent.

    Round r = 1..R:
      1) Fit eta^(r) minimizing within-task pairwise logistic loss with offset f^(r-1) and ridge eps.
      2) Fit Task-Grouped XGBRanker (rank:pairwise) with sample base_margin = eta^(r)[b, m, h].
      3) Update f^(r) = model.predict(X_tr) (pure behavior score, base_margin=0).
    At test time, eta is discarded completely (base_margin=0).
    """

    def __init__(
        self,
        n_rounds: int = 3,
        eps: float = 1e-4,
        pair_mode: str = "all_task",
        param_grid=None,
        cv_folds: int = 3,
        seed: int = 4101,
    ):
        self.n_rounds = int(n_rounds)
        self.eps = float(eps)
        self.pair_mode = pair_mode
        self.param_grid = param_grid or [
            dict(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=5),
            dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
            dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10),
        ]
        self.cv_folds = cv_folds
        self.seed = seed

        self.model_ = None
        self.eta_ = None
        self.best_params_ = None
        self.round_trace_ = []
        self.fit_info_ = {}

    def _fit_bcd(self, df_tr: pd.DataFrame, X_tr: np.ndarray, params: dict, record_trace: bool = False):
        df_sub = df_tr.reset_index(drop=True)
        y_tr = df_sub["failure"].to_numpy().astype(np.float32)

        E, _ = build_context_matrix(df_sub)
        e_idx = np.argmax(E, axis=1).astype(np.int64)
        C = E.shape[1]
        pi, pj, pw, n_tasks = build_within_task_pairs(df_sub, pair_mode=self.pair_mode)

        order = np.argsort(df_sub["task_group"].to_numpy(), kind="stable")
        tg_ord = df_sub["task_group"].to_numpy()[order]
        _, qid = np.unique(tg_ord, return_inverse=True)
        X_ord = X_tr[order]
        y_ord = y_tr[order]

        f = np.zeros(len(df_sub), dtype=np.float64)
        eta = np.zeros(C, dtype=np.float64)
        trace = []
        model = None

        for r in range(self.n_rounds):
            eta = fit_eta_given_offset(f, e_idx, C, pi, pj, pw, eps=self.eps, eta_init=eta)
            bm = eta[e_idx]
            model = xgb.XGBRanker(
                objective="rank:pairwise",
                tree_method="hist",
                n_jobs=1,
                random_state=self.seed,
                **params,
            )
            model.fit(X_ord, y_ord, qid=qid, base_margin=bm[order], verbose=False)
            f = model.predict(X_tr).astype(np.float64)
            if record_trace:
                trace.append(dict(
                    round=r + 1,
                    eta_std=float(np.std(eta)),
                    eta_max_abs=float(np.max(np.abs(eta))) if len(eta) else 0.0,
                    f_std=float(np.std(f)),
                    nnz_feats=int(np.sum(model.feature_importances_ > 0)),
                ))
        return model, eta, trace, n_tasks, len(pi)

    def fit(self, df_train: pd.DataFrame, X_train_raw: np.ndarray, fixed_params: dict = None):
        df_tr = df_train.reset_index(drop=True)
        if fixed_params is not None:
            self.best_params_ = dict(fixed_params)
            best_cv = np.nan
        elif len(self.param_grid) == 1:
            self.best_params_ = dict(self.param_grid[0])
            best_cv = np.nan
        else:
            gkf = GroupKFold(n_splits=self.cv_folds)
            best_cv = -1.0
            self.best_params_ = dict(self.param_grid[0])
            for p in self.param_grid:
                vals = []
                for f_tr, f_va in gkf.split(df_tr, groups=df_tr["task_group"]):
                    d_f_tr = df_tr.iloc[f_tr].reset_index(drop=True)
                    d_f_va = df_tr.iloc[f_va].reset_index(drop=True)
                    m_f, _, _, _, _ = self._fit_bcd(d_f_tr, X_train_raw[f_tr], p, record_trace=False)
                    sc = m_f.predict(X_train_raw[f_va]).astype(np.float64)
                    tm_d = paired_concordance(d_f_va, sc, ["task_group", "model"])
                    th_d = paired_concordance(d_f_va, sc, ["task_group", "harness"])
                    v = [np.mean(list(d.values())) for d in (tm_d, th_d) if d]
                    if v:
                        vals.append(float(np.mean(v)))
                cv_s = float(np.mean(vals)) if vals else 0.0
                if cv_s > best_cv:
                    best_cv = cv_s
                    self.best_params_ = dict(p)

        self.model_, self.eta_, self.round_trace_, n_tasks, n_pairs = self._fit_bcd(
            df_tr, X_train_raw, self.best_params_, record_trace=True
        )
        imp = self.model_.feature_importances_
        self.fit_info_ = dict(
            nnz=int(np.sum(imp > 0)),
            n_rounds=self.n_rounds,
            best_cv_mean=float(best_cv) if not np.isnan(best_cv) else None,
            best_params=self.best_params_,
            train_mixed_tasks=n_tasks,
            train_pairs=n_pairs,
            round_trace=self.round_trace_,
        )
        return self

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        """Pure behavioral score at test time (base_margin=0, eta discarded)."""
        return self.model_.predict(X_raw).astype(np.float64)
