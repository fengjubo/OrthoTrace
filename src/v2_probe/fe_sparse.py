"""Fixed-Effect Elastic-Net & Relaxed Debiased Sparse Contrastive Ranking (Step 1.5).

Strictly convex within-task contrastive objective with nuisance fixed effects:
    min_{w, eta}  sum_t sum_{(i,j) in P_t} w_{ij} log(1 + exp(-w^T (phi_i - phi_j) - eta^T (e_i - e_j)))
                  + lambda_1 * ||w||_1 + (lambda_2 / 2) * ||w||_2^2 + (eps / 2) * ||eta||_2^2

Supports:
1. Pair construction modes:
   - `pair_mode="all_task"`: all opposite-outcome pairs inside each task_group (task-equal-weighted)
   - `pair_mode="tm_union_th"`: only opposite-outcome pairs sharing same model OR same harness inside each task_group
2. `FE-Ridge` (lambda1=0, lambda2 tuned via 3-fold task-grouped CV)
3. `FE-ElasticNet` (joint 2D grid over lambda2 and lambda1 via 3-fold task-grouped CV)
4. `RelaxedFESparseRanker` (two-step debiased sparse refit: Step 1 selects sparse support S of size |S|
   via FE-ElasticNet path; Step 2 refits FE-Ridge with lambda1=0 strictly on X[:, S] with CV-tuned lambda2).
   All steps strictly inside training folds (zero selection-bias or test leakage).
"""
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from phase2_common import paired_concordance

DEFAULT_LAMBDA2_GRID = [1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.3, 1.0]


def build_within_task_pairs(df: pd.DataFrame, pair_mode: str = "all_task"):
    """Construct equal-task-weighted within-task opposite-outcome pairs (i=fail, j=succ)."""
    y = df["failure"].to_numpy()
    models = df["model"].to_numpy()
    harnesses = df["harness"].to_numpy()

    pair_i = []
    pair_j = []
    pair_w = []
    mixed_tasks = []

    for task, ix in df.groupby("task_group", sort=True).indices.items():
        ix = np.asarray(ix)
        bad = ix[y[ix] == 1]
        good = ix[y[ix] == 0]
        if len(bad) == 0 or len(good) == 0:
            continue
        bi = np.repeat(bad, len(good))
        gj = np.tile(good, len(bad))
        if pair_mode == "tm_union_th":
            keep = (models[bi] == models[gj]) | (harnesses[bi] == harnesses[gj])
            bi = bi[keep]
            gj = gj[keep]
            if len(bi) == 0:
                continue
        mixed_tasks.append(task)
        pair_i.append(bi)
        pair_j.append(gj)
        pair_w.append(np.full(len(bi), 1.0 / len(bi), dtype=np.float64))

    if not mixed_tasks:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            0,
        )

    n_tasks = len(mixed_tasks)
    pi = np.concatenate(pair_i).astype(np.int64)
    pj = np.concatenate(pair_j).astype(np.int64)
    pw = np.concatenate(pair_w) / float(n_tasks)
    return pi, pj, pw, n_tasks


def build_context_matrix(df: pd.DataFrame, categories=None):
    """One-hot indicator matrix for Benchmark x Model x Harness (train-only nuisance control)."""
    keys = [f"{b}|{m}|{h}" for b, m, h in zip(df["benchmark"], df["model"], df["harness"])]
    if categories is None:
        categories = sorted(set(keys))
    cat2idx = {c: i for i, c in enumerate(categories)}
    E = np.zeros((len(df), len(categories)), dtype=np.float64)
    for row_i, k in enumerate(keys):
        if k in cat2idx:
            E[row_i, cat2idx[k]] = 1.0
    return E, categories


def _context_indices(E: np.ndarray):
    if E is None or E.shape[1] == 0:
        return None, 0
    return np.argmax(E, axis=1).astype(np.int64), E.shape[1]


def _soft_threshold(x: np.ndarray, thresh: float) -> np.ndarray:
    if thresh <= 0.0:
        return x
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _loss_only(w, eta, Phi, e_idx, pi, pj, pw, lambda2, eps):
    s = Phi @ w
    if e_idx is not None:
        s = s + eta[e_idx]
    z = s[pi] - s[pj]
    loss = float(np.dot(pw, np.logaddexp(0.0, -z))) + 0.5 * lambda2 * float(np.dot(w, w))
    if e_idx is not None:
        loss += 0.5 * eps * float(np.dot(eta, eta))
    return loss


def _loss_and_grad(w, eta, Phi, e_idx, C, pi, pj, pw, lambda2, eps):
    N = Phi.shape[0]
    s = Phi @ w
    if e_idx is not None:
        s = s + eta[e_idx]
    z = s[pi] - s[pj]
    loss = float(np.dot(pw, np.logaddexp(0.0, -z))) + 0.5 * lambda2 * float(np.dot(w, w))
    if e_idx is not None:
        loss += 0.5 * eps * float(np.dot(eta, eta))

    c = pw * expit(-z)
    g_s = np.bincount(pj, weights=c, minlength=N) - np.bincount(pi, weights=c, minlength=N)
    grad_w = Phi.T @ g_s + lambda2 * w
    if e_idx is not None:
        grad_eta = np.bincount(e_idx, weights=g_s, minlength=C) + eps * eta
    else:
        grad_eta = np.zeros(0, dtype=np.float64)
    return loss, grad_w, grad_eta


def fit_fe_sparse(
    Phi: np.ndarray,
    E: np.ndarray,
    pi: np.ndarray,
    pj: np.ndarray,
    pw: np.ndarray,
    lambda1: float = 0.01,
    lambda2: float = 1e-2,
    eps: float = 1e-4,
    max_iter: int = 800,
    tol: float = 1e-5,
    w_init: np.ndarray = None,
    eta_init: np.ndarray = None,
    L_init: float = None,
):
    """Solve convex FE-ElasticNet via FISTA+adaptive restart (or L-BFGS-B when lambda1 == 0)."""
    Phi = np.ascontiguousarray(Phi, dtype=np.float64)
    d = Phi.shape[1]
    e_idx, C = _context_indices(E)

    if lambda1 == 0.0:
        x0 = np.zeros(d + C, dtype=np.float64)
        if w_init is not None and len(w_init) == d:
            x0[:d] = w_init
        if eta_init is not None and len(eta_init) == C:
            x0[d:] = eta_init

        def _fun_grad(x):
            wv, ev = x[:d], x[d:]
            lv, gwv, gev = _loss_and_grad(wv, ev, Phi, e_idx, C, pi, pj, pw, lambda2, eps)
            return lv, np.concatenate([gwv, gev]) if C > 0 else gwv

        opt = minimize(_fun_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-7})
        w = opt.x[:d].copy()
        eta = opt.x[d:].copy()
        f_cur, gw_c, geta_c = _loss_and_grad(w, eta, Phi, e_idx, C, pi, pj, pw, lambda2, eps)
        res_w = float(np.max(np.abs(gw_c))) if d > 0 else 0.0
        res_e = float(np.max(np.abs(geta_c))) if C > 0 else 0.0
        return dict(
            w=w,
            eta=eta,
            nnz=int(np.sum(np.abs(w) > 1e-8)),
            obj=float(f_cur),
            kkt_res=float(max(res_w, res_e)),
            n_iter=int(opt.nit),
            L_final=1.0,
        )

    w = np.zeros(d, dtype=np.float64) if w_init is None else w_init.astype(np.float64).copy()
    eta = np.zeros(C, dtype=np.float64) if eta_init is None else eta_init.astype(np.float64).copy()
    yw = w.copy()
    yeta = eta.copy()

    L = float(L_init) if (L_init is not None and L_init > 0) else max(1.0, 1.0 + lambda2)
    t_mom = 1.0
    prev_obj = np.inf
    kkt_res = np.inf

    for it in range(max_iter):
        f_y, gw, geta = _loss_and_grad(yw, yeta, Phi, e_idx, C, pi, pj, pw, lambda2, eps)
        while True:
            step = 1.0 / L
            w_next = _soft_threshold(yw - step * gw, step * lambda1)
            eta_next = yeta - step * geta if C > 0 else yeta
            dw = w_next - yw
            deta = eta_next - yeta
            f_next = _loss_only(w_next, eta_next, Phi, e_idx, pi, pj, pw, lambda2, eps)
            quad = (
                f_y
                + float(np.dot(gw, dw))
                + (float(np.dot(geta, deta)) if C > 0 else 0.0)
                + 0.5 * L * (float(np.dot(dw, dw)) + (float(np.dot(deta, deta)) if C > 0 else 0.0))
            )
            if f_next <= quad + 1e-12 or L > 1e7:
                break
            L *= 2.0

        L = max(1e-3, L * 0.97)
        dot_restart = float(np.dot(yw - w_next, w_next - w))
        if C > 0:
            dot_restart += float(np.dot(yeta - eta_next, eta_next - eta))

        if dot_restart > 0.0:
            t_next = 1.0
            yw = w_next.copy()
            yeta = eta_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_mom * t_mom))
            beta = (t_mom - 1.0) / t_next
            yw = w_next + beta * (w_next - w)
            yeta = eta_next + beta * (eta_next - eta) if C > 0 else eta_next

        w = w_next
        eta = eta_next
        t_mom = t_next

        if (it + 1) % 25 == 0 or it == max_iter - 1:
            f_cur, gw_c, geta_c = _loss_and_grad(w, eta, Phi, e_idx, C, pi, pj, pw, lambda2, eps)
            obj = f_cur + lambda1 * float(np.sum(np.abs(w)))
            sub_w = np.where(
                np.abs(w) > 1e-12,
                gw_c + lambda1 * np.sign(w),
                np.maximum(0.0, np.abs(gw_c) - lambda1),
            )
            res_w = float(np.max(np.abs(sub_w))) if d > 0 else 0.0
            res_e = float(np.max(np.abs(geta_c))) if C > 0 else 0.0
            kkt_res = max(res_w, res_e)
            if kkt_res < tol or abs(prev_obj - obj) / max(1.0, abs(prev_obj)) < 1e-9:
                prev_obj = obj
                break
            prev_obj = obj

    w[np.abs(w) < 1e-8] = 0.0
    return dict(
        w=w,
        eta=eta,
        nnz=int(np.sum(np.abs(w) > 1e-8)),
        obj=float(prev_obj),
        kkt_res=float(kkt_res),
        n_iter=int(it + 1),
        L_final=float(L),
    )


def compute_lambda_max(Phi, E, pi, pj, pw, eps=1e-4):
    res0 = fit_fe_sparse(np.zeros((Phi.shape[0], 0)), E, pi, pj, pw, lambda1=0.0, lambda2=1e-4, eps=eps)
    e_idx, C = _context_indices(E)
    _, gw0, _ = _loss_and_grad(np.zeros(Phi.shape[1]), res0["eta"], Phi, e_idx, C, pi, pj, pw, 1e-4, eps)
    return float(np.max(np.abs(gw0))) if Phi.shape[1] > 0 else 1.0


def _score_val_fold(d_va: pd.DataFrame, sc_va: np.ndarray):
    tm_d = paired_concordance(d_va, sc_va, ["task_group", "model"])
    th_d = paired_concordance(d_va, sc_va, ["task_group", "harness"])
    tml_d = paired_concordance(d_va, sc_va, ["task_group", "model", "length_bin"])
    thl_d = paired_concordance(d_va, sc_va, ["task_group", "harness", "length_bin"])
    tm = float(np.mean(list(tm_d.values()))) if tm_d else np.nan
    th = float(np.mean(list(th_d.values()))) if th_d else np.nan
    tml = float(np.mean(list(tml_d.values()))) if tml_d else np.nan
    thl = float(np.mean(list(thl_d.values()))) if thl_d else np.nan
    return tm, th, tml, thl


def _make_cv_folds(df_tr: pd.DataFrame, X_train_raw: np.ndarray, cv_folds: int, use_context_fe: bool, pair_mode: str):
    gkf = GroupKFold(n_splits=cv_folds)
    folds = []
    for f_tr, f_va in gkf.split(df_tr, groups=df_tr["task_group"]):
        d_tr = df_tr.iloc[f_tr].reset_index(drop=True)
        d_va = df_tr.iloc[f_va].reset_index(drop=True)
        mu_f = X_train_raw[f_tr].mean(axis=0)
        sd_f = X_train_raw[f_tr].std(axis=0)
        sd_f[sd_f < 1e-8] = 1.0
        Xf_tr = (X_train_raw[f_tr] - mu_f) / sd_f
        Xf_va = (X_train_raw[f_va] - mu_f) / sd_f
        Ef_tr, _ = build_context_matrix(d_tr) if use_context_fe else (np.zeros((len(d_tr), 0)), [])
        pi_f, pj_f, pw_f, _ = build_within_task_pairs(d_tr, pair_mode=pair_mode)
        folds.append(dict(d_tr=d_tr, d_va=d_va, X_tr=Xf_tr, X_va=Xf_va, E_tr=Ef_tr, pi=pi_f, pj=pj_f, pw=pw_f))
    return folds


def _select_support_of_size(X_std, E, pi, pj, pw, target_k: int, lambda2_screen: float, eps: float = 1e-4, lmax: float = None):
    """Select an exact support S of size ~target_k along the FE-ElasticNet path strictly on train data."""
    d = X_std.shape[1]
    if target_k >= d:
        return np.arange(d, dtype=np.int64), 0.0
    if lmax is None:
        lmax = compute_lambda_max(X_std, E, pi, pj, pw, eps=eps)

    # Coarse-to-fine bisection on log(lambda1) to bracket nnz == target_k cleanly
    lo = max(lmax * 1e-4, 1e-5)
    hi = max(lmax * 0.95, 1e-4)

    # First check endpoints / quick grid of 10 points from hi to lo with warm start
    grid = np.geomspace(hi, lo, 10)
    w_warm, eta_warm, L_warm = None, None, None
    best_res = None
    best_lam = grid[0]
    best_diff = 10**9
    for lam in grid:
        res = fit_fe_sparse(
            X_std, E, pi, pj, pw,
            lambda1=float(lam), lambda2=lambda2_screen, eps=eps,
            w_init=w_warm, eta_init=eta_warm, L_init=L_warm,
            tol=1e-4, max_iter=500,
        )
        w_warm, eta_warm, L_warm = res["w"], res["eta"], res["L_final"]
        nnz = res["nnz"]
        if nnz >= target_k and (nnz - target_k) < best_diff:
            best_diff = nnz - target_k
            best_res = res
            best_lam = float(lam)
        if nnz >= target_k + 10:
            break

    if best_res is None:
        # Even smallest lambda had fewer than target_k; fall back to last non-zero solution
        res = fit_fe_sparse(X_std, E, pi, pj, pw, lambda1=0.0, lambda2=lambda2_screen, eps=eps)
        w = res["w"]
        S = np.argsort(-np.abs(w))[:target_k]
        return np.sort(S).astype(np.int64), 0.0

    w = best_res["w"]
    nz = np.flatnonzero(np.abs(w) > 1e-8)
    if len(nz) > target_k:
        # Keep the top target_k largest |w| within the active Elastic-Net support
        top_local = np.argsort(-np.abs(w[nz]))[:target_k]
        S = np.sort(nz[top_local])
    else:
        S = np.sort(nz)
    return S.astype(np.int64), best_lam


class FEElasticNetRanker:
    """FE-Ridge (ridge_only=True) or joint 2D-CV FE-ElasticNet."""

    def __init__(
        self,
        ridge_only: bool = False,
        lambda2_grid=None,
        n_l1_grid: int = 10,
        eps: float = 1e-4,
        use_context_fe: bool = True,
        pair_mode: str = "all_task",
        cv_folds: int = 3,
    ):
        self.ridge_only = ridge_only
        self.lambda2_grid = list(lambda2_grid) if lambda2_grid is not None else list(DEFAULT_LAMBDA2_GRID)
        self.n_l1_grid = n_l1_grid
        self.eps = eps
        self.use_context_fe = use_context_fe
        self.pair_mode = pair_mode
        self.cv_folds = cv_folds

        self.w_ = None
        self.eta_ = None
        self.mean_ = None
        self.std_ = None
        self.best_lambda1_ = 0.0
        self.best_lambda2_ = 1e-2
        self.cv_grid_ = []
        self.fit_info_ = {}

    def fit(self, df_train: pd.DataFrame, X_train_raw: np.ndarray, fixed_lambda1: float = None, fixed_lambda2: float = None):
        df_tr = df_train.reset_index(drop=True)
        self.mean_ = X_train_raw.mean(axis=0)
        self.std_ = X_train_raw.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        X_std = (X_train_raw - self.mean_) / self.std_

        E_full, _ = build_context_matrix(df_tr) if self.use_context_fe else (np.zeros((len(df_tr), 0)), [])
        pi_full, pj_full, pw_full, n_tasks = build_within_task_pairs(df_tr, pair_mode=self.pair_mode)

        if fixed_lambda1 is not None and fixed_lambda2 is not None:
            self.best_lambda1_ = float(fixed_lambda1)
            self.best_lambda2_ = float(fixed_lambda2)
            res = fit_fe_sparse(
                X_std, E_full, pi_full, pj_full, pw_full,
                lambda1=self.best_lambda1_, lambda2=self.best_lambda2_, eps=self.eps,
                tol=1e-7, max_iter=1500,
            )
            self.w_ = res["w"]
            self.eta_ = res["eta"]
            self.fit_info_ = {k: v for k, v in res.items() if k not in ("w", "eta")}
            self.fit_info_["train_mixed_tasks"] = n_tasks
            self.fit_info_["train_pairs"] = len(pi_full)
            return self

        folds = _make_cv_folds(df_tr, X_train_raw, self.cv_folds, self.use_context_fe, self.pair_mode)
        lmax = compute_lambda_max(X_std, E_full, pi_full, pj_full, pw_full, eps=self.eps)

        if self.ridge_only:
            l1_list = [0.0]
        else:
            # Include 0.0 plus decreasing log-spaced L1 grid
            l1_list = sorted(
                np.geomspace(max(lmax * 0.65, 1e-3), max(lmax * 0.005, 1e-4), self.n_l1_grid).tolist(),
                reverse=True,
            ) + [0.0]

        grid_rows = []
        for l2 in self.lambda2_grid:
            # Warm-start each fold along decreasing l1 for this l2
            f_warm = [(None, None, None) for _ in folds]
            for l1 in l1_list:
                tm_v, th_v, tml_v, thl_v, nnz_v = [], [], [], [], []
                for fi_idx, fd in enumerate(folds):
                    ww, ew, lw = f_warm[fi_idx]
                    res_f = fit_fe_sparse(
                        fd["X_tr"], fd["E_tr"], fd["pi"], fd["pj"], fd["pw"],
                        lambda1=float(l1), lambda2=float(l2), eps=self.eps,
                        w_init=ww if l1 > 0 else None,
                        eta_init=ew if l1 > 0 else None,
                        L_init=lw if l1 > 0 else None,
                        tol=1e-4, max_iter=600,
                    )
                    if l1 > 0:
                        f_warm[fi_idx] = (res_f["w"], res_f["eta"], res_f["L_final"])
                    nnz_v.append(res_f["nnz"])
                    sc_va = fd["X_va"] @ res_f["w"]
                    tm, th, tml, thl = _score_val_fold(fd["d_va"], sc_va)
                    if not np.isnan(tm): tm_v.append(tm)
                    if not np.isnan(th): th_v.append(th)
                    if not np.isnan(tml): tml_v.append(tml)
                    if not np.isnan(thl): thl_v.append(thl)

                cv_tm = float(np.mean(tm_v)) if tm_v else np.nan
                cv_th = float(np.mean(th_v)) if th_v else np.nan
                cv_tml = float(np.mean(tml_v)) if tml_v else np.nan
                cv_thl = float(np.mean(thl_v)) if thl_v else np.nan
                cv_mean = 0.5 * (cv_tm + cv_th)
                grid_rows.append(dict(
                    lambda1=float(l1),
                    lambda2=float(l2),
                    nnz_cv_mean=float(np.mean(nnz_v)),
                    cv_TM=cv_tm,
                    cv_TH=cv_th,
                    cv_mean_TM_TH=cv_mean,
                    cv_TM_len=cv_tml,
                    cv_TH_len=cv_thl,
                ))

        self.cv_grid_ = grid_rows
        valid = [r for r in grid_rows if r["nnz_cv_mean"] >= 1.0 and not np.isnan(r["cv_mean_TM_TH"])]
        best = max(valid, key=lambda r: (r["cv_mean_TM_TH"], -r["nnz_cv_mean"]))
        self.best_lambda1_ = best["lambda1"]
        self.best_lambda2_ = best["lambda2"]

        res = fit_fe_sparse(
            X_std, E_full, pi_full, pj_full, pw_full,
            lambda1=self.best_lambda1_, lambda2=self.best_lambda2_, eps=self.eps,
            tol=1e-7, max_iter=1500,
        )
        self.w_ = res["w"]
        self.eta_ = res["eta"]
        self.fit_info_ = {k: v for k, v in res.items() if k not in ("w", "eta")}
        self.fit_info_["train_mixed_tasks"] = n_tasks
        self.fit_info_["train_pairs"] = len(pi_full)
        self.fit_info_["best_cv_mean"] = best["cv_mean_TM_TH"]
        self.fit_info_["best_cv_TM"] = best["cv_TM"]
        self.fit_info_["best_cv_TH"] = best["cv_TH"]
        return self

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        X_std = (X_raw - self.mean_) / self.std_
        return X_std @ self.w_


class RelaxedFESparseRanker:
    """Two-step debiased sparse FE ranker:
    Step 1: Screen compact active support S (|S| in target_ks) via FE-ElasticNet path.
    Step 2: Debiased FE-Ridge refit (lambda1=0, CV-tuned lambda2_refit) strictly on X[:, S].
    Both steps run inside every CV fold to guarantee zero selection-bias or test leakage.
    """

    def __init__(
        self,
        target_ks=(20, 30, 40),
        lambda2_screen: float = 0.05,
        lambda2_refit_grid=None,
        eps: float = 1e-4,
        use_context_fe: bool = True,
        pair_mode: str = "all_task",
        cv_folds: int = 3,
    ):
        self.target_ks = list(target_ks)
        self.lambda2_screen = float(lambda2_screen)
        self.lambda2_refit_grid = list(lambda2_refit_grid) if lambda2_refit_grid is not None else list(DEFAULT_LAMBDA2_GRID)
        self.eps = eps
        self.use_context_fe = use_context_fe
        self.pair_mode = pair_mode
        self.cv_folds = cv_folds

        self.w_ = None
        self.eta_ = None
        self.support_ = None
        self.mean_ = None
        self.std_ = None
        self.best_k_ = None
        self.best_lambda2_refit_ = None
        self.cv_table_ = []
        self.fit_info_ = {}

    def fit(self, df_train: pd.DataFrame, X_train_raw: np.ndarray):
        df_tr = df_train.reset_index(drop=True)
        d = X_train_raw.shape[1]
        self.mean_ = X_train_raw.mean(axis=0)
        self.std_ = X_train_raw.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        X_std = (X_train_raw - self.mean_) / self.std_

        E_full, _ = build_context_matrix(df_tr) if self.use_context_fe else (np.zeros((len(df_tr), 0)), [])
        pi_full, pj_full, pw_full, n_tasks = build_within_task_pairs(df_tr, pair_mode=self.pair_mode)

        folds = _make_cv_folds(df_tr, X_train_raw, self.cv_folds, self.use_context_fe, self.pair_mode)

        # Precompute fold lmax and fold supports for each target_k (strictly inside each fold's train!)
        fold_supports = {k: [] for k in self.target_ks}
        for fd in folds:
            lmax_f = compute_lambda_max(fd["X_tr"], fd["E_tr"], fd["pi"], fd["pj"], fd["pw"], eps=self.eps)
            for k in self.target_ks:
                k_eff = min(k, d)
                S_f, _ = _select_support_of_size(
                    fd["X_tr"], fd["E_tr"], fd["pi"], fd["pj"], fd["pw"],
                    target_k=k_eff, lambda2_screen=self.lambda2_screen, eps=self.eps, lmax=lmax_f,
                )
                fold_supports[k].append(S_f)

        cv_rows = []
        for k in self.target_ks:
            for l2_refit in self.lambda2_refit_grid:
                tm_v, th_v, tml_v, thl_v = [], [], [], []
                for fi_idx, fd in enumerate(folds):
                    S_f = fold_supports[k][fi_idx]
                    res_ref = fit_fe_sparse(
                        fd["X_tr"][:, S_f], fd["E_tr"], fd["pi"], fd["pj"], fd["pw"],
                        lambda1=0.0, lambda2=float(l2_refit), eps=self.eps,
                    )
                    sc_va = fd["X_va"][:, S_f] @ res_ref["w"]
                    tm, th, tml, thl = _score_val_fold(fd["d_va"], sc_va)
                    if not np.isnan(tm): tm_v.append(tm)
                    if not np.isnan(th): th_v.append(th)
                    if not np.isnan(tml): tml_v.append(tml)
                    if not np.isnan(thl): thl_v.append(thl)
                cv_tm = float(np.mean(tm_v)) if tm_v else np.nan
                cv_th = float(np.mean(th_v)) if th_v else np.nan
                cv_tml = float(np.mean(tml_v)) if tml_v else np.nan
                cv_thl = float(np.mean(thl_v)) if thl_v else np.nan
                cv_rows.append(dict(
                    target_k=int(k),
                    lambda2_refit=float(l2_refit),
                    cv_TM=cv_tm,
                    cv_TH=cv_th,
                    cv_mean_TM_TH=0.5 * (cv_tm + cv_th),
                    cv_TM_len=cv_tml,
                    cv_TH_len=cv_thl,
                ))

        self.cv_table_ = cv_rows
        best = max(cv_rows, key=lambda r: (r["cv_mean_TM_TH"], -r["target_k"]))
        self.best_k_ = best["target_k"]
        self.best_lambda2_refit_ = best["lambda2_refit"]

        # Final 2-step fit on full train: Step 1 screen S, Step 2 debiased ridge refit on S
        lmax_full = compute_lambda_max(X_std, E_full, pi_full, pj_full, pw_full, eps=self.eps)
        S_full, lam1_screen = _select_support_of_size(
            X_std, E_full, pi_full, pj_full, pw_full,
            target_k=min(self.best_k_, d), lambda2_screen=self.lambda2_screen, eps=self.eps, lmax=lmax_full,
        )
        res_ref = fit_fe_sparse(
            X_std[:, S_full], E_full, pi_full, pj_full, pw_full,
            lambda1=0.0, lambda2=self.best_lambda2_refit_, eps=self.eps,
        )
        w_full = np.zeros(d, dtype=np.float64)
        w_full[S_full] = res_ref["w"]
        self.w_ = w_full
        self.eta_ = res_ref["eta"]
        self.support_ = S_full
        self.fit_info_ = dict(
            nnz=int(len(S_full)),
            target_k=int(self.best_k_),
            lambda2_screen=float(self.lambda2_screen),
            lambda1_screen=float(lam1_screen),
            lambda2_refit=float(self.best_lambda2_refit_),
            kkt_res=float(res_ref["kkt_res"]),
            best_cv_mean=float(best["cv_mean_TM_TH"]),
            best_cv_TM=float(best["cv_TM"]),
            best_cv_TH=float(best["cv_TH"]),
            train_mixed_tasks=n_tasks,
            train_pairs=len(pi_full),
        )
        return self

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        X_std = (X_raw - self.mean_) / self.std_
        return X_std @ self.w_
