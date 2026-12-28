"""
GSE65391 SLE final real-data analysis — LongHDM Adaptive-w (BCD)
==========================================
Pipeline:
  Stage 1 : vector GLS screen (w-free, chi2(J))
  BCD     : joint estimation of w and beta (lasso)
  Stage 2 : lasso candidates + unpenalized refit + mediator-residual permutations
  IE      : BH on max(raw alpha p, raw beta p) over lasso candidates
"""
import argparse
import json
import sys
from pathlib import Path
from sklearn.linear_model import RidgeCV, Ridge

from scipy.optimize import minimize
import numpy as np
import pandas as pd
from scipy import linalg, stats
from sklearn.linear_model import LassoCV, LogisticRegressionCV, Lasso

import statsmodels.api as sm
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
from lhimed.permutation import perm_pvals_fixedsel


# ── arguments ─────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--q",           type=float, default=0.05)
    p.add_argument("--seed",        type=int,   default=2)
    p.add_argument("--cv",          type=int,   default=5)

    p.add_argument("--bcd-iters",   type=int,   default=30)
    p.add_argument("--bcd-tol",     type=float, default=1e-4)
    p.add_argument("--bcd-ridge",   type=float, default=1e-5)

    p.add_argument("--y-type",      default="continuous",
                   choices=["continuous"])

    p.add_argument("--logit-c-min", type=float, default=-1.0)
    p.add_argument("--logit-c-max", type=float, default=2.0)
    p.add_argument("--logit-c-num", type=int,   default=10)

    p.add_argument("--perm-B",      dest="perm_B", type=int, default=2000)
    p.add_argument("--perm-stat",   default="t", choices=["t"])
    p.add_argument("--beta-bh-family", default="lasso", choices=["lasso", "stage1"])

    p.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data" / "real_data" / "sle"),
        help="Directory containing the GSE65391 SLE protein-coding analysis arrays.",
    )
    p.add_argument("--outdir", default=None)
    p.add_argument("--K", type=int, default=3000)
    p.add_argument("--J", type=int, default=6)
    p.add_argument("--prescreen", default="variance", choices=["iqr", "variance"])
    p.add_argument(
        "--outcome",
        default="change_last_first",
        choices=["change_last_first", "last", "mean",
                 "Y_change_last_first", "Y_last", "Y_mean"],
        help="Continuous SLEDAI outcome suffix to load.",
    )

    return p.parse_args()


# ── BH correction ─────────────────────────────────────────────
def bh(pvals, q):
    m = len(pvals)
    if m == 0:
        return np.zeros(0, dtype=bool)
    rnk = np.argsort(pvals)
    thr = np.arange(1, m + 1) * q / m
    cum = pvals[rnk] <= thr
    rej = np.zeros(m, dtype=bool)
    if cum.any():
        rej[rnk[: int(np.where(cum)[0][-1]) + 1]] = True
    return rej


def bh_qvalues(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    qvals = np.ones(m, dtype=float)
    if m == 0:
        return qvals

    rnk = np.argsort(pvals)
    ranked = pvals[rnk]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    qvals[rnk] = np.minimum(adj, 1.0)
    return qvals

def make_w_init(J, eps=0.025, seed=0, mode="uniform"):
    if mode == "uniform":
        return floor_and_rescale(np.ones(J) / J, eps=eps)

    if mode == "random":
        rng = np.random.default_rng(seed)
        w0 = rng.dirichlet(np.ones(J))
        return floor_and_rescale(w0, eps=eps)

    raise ValueError(f"Unknown w init mode: {mode}")


# ── simplex projection ────────────────────────────────────────
def floor_and_rescale(u, eps=0.025):
    u = np.asarray(u, dtype=float)
    J = len(u)

    if J * eps >= 1:
        raise ValueError("Need J * eps < 1.")

    v = np.maximum(u, eps)
    extra = v - eps

    if extra.sum() <= 1e-12:
        return np.ones(J) / J

    return eps + (1.0 - J * eps) * extra / extra.sum()

# ── residualization helpers ───────────────────────────────────
def _as_confounder_matrix(C, n):
    C = np.asarray(C)
    if C.ndim == 1:
        return C.astype(float).reshape(n, 1)
    return C.astype(float)


def residualize_on_Z(v, Z):
    v = np.asarray(v, dtype=float)
    Z = np.asarray(Z, dtype=float)
    coef, _, _, _ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ coef


def residualize_matrix_on_Z(G, Z):
    """Residualize all columns of G on Z in one lstsq call."""
    G = np.asarray(G, dtype=float)
    Z = np.asarray(Z, dtype=float)
    coef, _, _, _ = np.linalg.lstsq(Z, G, rcond=None)
    return G - Z @ coef


# ── weighted mediator summary ─────────────────────────────────
def weighted_summary_unequal(M, Ji_star, w):
    """
    Compute weighted mediator summaries using observed visits only.

    The weight vector w is shared across subjects with sum(w)=1, w_j>=0.
    For a subject with Ji observed visits we use the slice w[:Ji] WITHOUT
    per-subject renormalization, consistent with the model
        G_ik = sum_{j<=Ji} w_j * M_ijk .
    Subjects with fewer visits therefore contribute a partial-sum summary,
    which is the intended behavior under a single shared w.
    """
    M       = np.asarray(M,       dtype=float)
    Ji_star = np.asarray(Ji_star, dtype=int)
    w       = np.asarray(w,       dtype=float)

    n, K, J_max = M.shape
    G = np.zeros((n, K), dtype=float)

    for i in range(n):
        Ji      = int(Ji_star[i])
        G[i, :] = M[i, :, :Ji] @ w[:Ji]

    return G


# ── BCD w-update ──────────────────────────────────────────────
def update_w_bcd_unequal(Ys, M, Ji_star, Z, screen_idx, beta_hat,
                         w_prev, eps=0.025, debug=False):
    screen_idx = np.asarray(screen_idx, dtype=int)
    beta_sel = beta_hat[screen_idx]

    if np.sum(np.abs(beta_sel) > 1e-10) < 1:
        return floor_and_rescale(w_prev, eps=eps)

    n, _, J_max = M.shape
    Ji_star = np.asarray(Ji_star, dtype=int)

    T = np.zeros((n, J_max), dtype=float)
    for j in range(J_max):
        mask = Ji_star >= (j + 1)
        t_raw = np.zeros(n, dtype=float)
        t_raw[mask] = M[mask, :, j][:, screen_idx] @ beta_sel
        T[:, j] = residualize_on_Z(t_raw, Z)

    def obj(w):
        r = Ys - T @ w
        return 0.5 * float(r @ r) / n

    def grad(w):
        return -(T.T @ (Ys - T @ w)) / n

    cons = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1.0,
        "jac": lambda w: np.ones_like(w),
    }

    bounds = [(eps, 1.0)] * J_max
    w0 = floor_and_rescale(w_prev, eps=eps)

    if debug:
        print(f"    W_QP prev_loss={obj(w0):.6f}", flush=True)

    opt = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=[cons],
        options={"maxiter": 500, "ftol": 1e-12, "disp": False},
    )

    if not opt.success:
        if debug:
            print("WUPDATE failed:", opt.message, flush=True)
        return w0

    w_new = floor_and_rescale(opt.x, eps=eps)

    if debug:
        print(
            f"    W_QP new_loss={obj(w_new):.6f} "
            f"sum={w_new.sum():.6f} min={w_new.min():.6f}",
            flush=True,
        )

    return w_new


def bcd_loop_unequal(Y, X, C, M, Ji_star, screen_idx,
                     q=0.05, seed=0, n_folds=5,
                     max_iter=20, tol=1e-4):
    """
    BCD for unequal visit counts.

    Weight constraint:
        w_j >= eps, sum_j w_j = 1.

    BCD beta_hat is a nuisance estimate used only to estimate w_hat.
    Final Stage 2 runs separately after w_hat is fixed.
    """
    Y          = np.asarray(Y, dtype=float).ravel()
    X          = np.asarray(X, dtype=float).ravel()
    M          = np.asarray(M, dtype=float)
    Ji_star    = np.asarray(Ji_star, dtype=int)
    screen_idx = np.asarray(screen_idx, dtype=int)

    n, K, J_max = M.shape
    Cmat = _as_confounder_matrix(C, n)
    Z = np.column_stack([np.ones(n), X, Cmat])

    try:
        Ys = residualize_on_Z(Y, Z)
    except Exception:
        return np.zeros(K), np.ones(J_max) / J_max, [], None

    w_eps = 0.025
    w = make_w_init(J_max, eps=w_eps, seed=seed, mode="uniform")
    w_init_mode = "uniform"

    print(
    f"BCD_DIAG init_mode={w_init_mode} "
    f"w_init={np.array2string(w, precision=3, suppress_small=True)}",
    flush=True,
)


    w_prev = w.copy()

    history = []

    if len(screen_idx) == 0:
        return np.zeros(K), w, history, None

    cv = max(2, min(n_folds, n - 1))

    print(f"BCD_DIAG stage1_screen_size: {len(screen_idx)}", flush=True)

    prev_obj = np.inf
    best_obj = np.inf
    best_beta_hat = None
    best_w = None
    prev_nz_global = None

    for it in range(max_iter):
        print(f"  BCD iter {it+1}/{max_iter} ...", flush=True)

        # ── beta step: residualized weighted mediator design ───
        G = weighted_summary_unequal(M[:, screen_idx, :], Ji_star, w)
        Gs = residualize_matrix_on_Z(G, Z)

        g_std_raw = Gs.std(axis=0, ddof=0)
        active_cols = g_std_raw >= 1e-8
        n_active = int(np.sum(active_cols))

        beta_hat = np.zeros(K)
        bcd_alpha_current = np.nan
        bcd_l1_ratio_current = np.nan
        cond_G = np.nan
        g_mean = np.zeros(n_active)
        g_std = np.ones(n_active)

        if n_active == 0:
            print("    BCD lasso skipped: no active mediator columns", flush=True)
        else:
            Gs_active = Gs[:, active_cols]
            g_std = g_std_raw[active_cols]
            g_mean = Gs_active.mean(axis=0)
            Gs_z = (Gs_active - g_mean) / g_std

            try:
                cond_G = float(np.linalg.cond(Gs_z))
            except Exception:
                cond_G = np.nan

            try:
                lasso_cv = LassoCV(
                    cv=cv,
                    fit_intercept=False,
                    max_iter=300000,
                    tol=1e-4,
                    selection="cyclic",
                    n_jobs=1,
                )
                lasso_cv.fit(Gs_z, Ys)

                coef_active = lasso_cv.coef_
                bcd_alpha_current = float(lasso_cv.alpha_)
                bcd_l1_ratio_current = 1.0

                beta_local = np.zeros(len(screen_idx))
                beta_local[active_cols] = coef_active / g_std
                beta_hat[screen_idx] = beta_local

            except Exception as e:
                print(f"  BCD lasso failed at iter {it+1}: {repr(e)}", flush=True)
                beta_hat = np.zeros(K)
                bcd_alpha_current = np.nan
                bcd_l1_ratio_current = np.nan

        # ── beta diagnostics ───────────────────────────────────
        beta_screen = beta_hat[screen_idx]
        beta_abs = np.abs(beta_screen)

        nz_local = np.where(beta_abs > 1e-10)[0]
        nz_global = screen_idx[nz_local]

        bcd_beta_nnz = int(len(nz_global))
        bcd_beta_frac = bcd_beta_nnz / max(len(screen_idx), 1)
        bcd_beta_l1 = float(np.sum(beta_abs))
        bcd_beta_l2 = float(np.sqrt(np.sum(beta_screen ** 2)))
        bcd_beta_max = float(beta_abs.max()) if len(beta_abs) else 0.0

        if prev_nz_global is None:
            beta_jaccard = np.nan
        else:
            a = set(prev_nz_global.tolist())
            b = set(nz_global.tolist())
            beta_jaccard = len(a & b) / max(len(a | b), 1)

        if len(beta_abs):
            top_local = np.argsort(-beta_abs)[:10]
            top_global = screen_idx[top_local]
            top_vals = beta_screen[top_local]
            top_beta_str = ";".join(
                f"{int(k)}:{float(v):.4g}"
                for k, v in zip(top_global, top_vals)
            )
        else:
            top_beta_str = ""

        print(
            f"    BCD_BETA_DIAG nnz={bcd_beta_nnz}/{len(screen_idx)} "
            f"frac={bcd_beta_frac:.3f} l1={bcd_beta_l1:.4g} "
            f"l2={bcd_beta_l2:.4g} max_abs={bcd_beta_max:.4g} "
            f"jaccard_prev={beta_jaccard} active_cols={n_active} "
            f"cond_G={cond_G:.2e} bcd_alpha={bcd_alpha_current:.4g} "
            f"l1_ratio={bcd_l1_ratio_current:.3g}",
            flush=True,
        )

        # ── w step: constrained QP over lower-bounded simplex ───
        w = update_w_bcd_unequal(
            Ys=Ys,
            M=M,
            Ji_star=Ji_star,
            Z=Z,
            screen_idx=screen_idx,
            beta_hat=beta_hat,
            w_prev=w_prev,
            eps=w_eps,
            debug=False,
        )

        # ── convergence / objective diagnostics ────────────────
        G_new = weighted_summary_unequal(M[:, screen_idx, :], Ji_star, w)
        G_new_res = residualize_matrix_on_Z(G_new, Z)
        beta_screen = beta_hat[screen_idx]

        pred_loss = float(np.sum((Ys - G_new_res @ beta_screen) ** 2) / (2 * n))

        try:
            if n_active > 0 and np.isfinite(bcd_alpha_current):
                G_new_active = G_new_res[:, active_cols]
                G_new_z = (G_new_active - g_mean) / g_std
                beta_z = beta_screen[active_cols] * g_std

                enet_rss = float(np.sum((Ys - G_new_z @ beta_z) ** 2) / (2 * n))
                l1_term = float(np.sum(np.abs(beta_z)))
                l2_term = float(np.sum(beta_z ** 2))

                obj = (
                    enet_rss
                    + bcd_alpha_current * bcd_l1_ratio_current * l1_term
                    + 0.5 * bcd_alpha_current * (1.0 - bcd_l1_ratio_current) * l2_term
                )
                lasso_rss = enet_rss
            else:
                lasso_rss = np.nan
                obj = pred_loss
        except Exception:
            lasso_rss = np.nan
            obj = pred_loss

        delta_w = float(np.linalg.norm(w - w_prev))
        delta_obj = abs(prev_obj - obj)

        effective_visits = float(1.0 / np.sum(w ** 2))
        max_w = float(np.max(w))
        dominant_visit = int(np.argmax(w) + 1)
        early_weight = float(np.sum(w[:min(3, J_max)]))
        late_weight = float(np.sum(w[min(3, J_max):]))

        if np.isfinite(obj) and obj < best_obj:
            best_obj = obj
            best_beta_hat = beta_hat.copy()
            best_w = w.copy()

        history.append({
            "iter":                it + 1,
            "delta_w":             delta_w,
            "delta_obj":           delta_obj,
            "pred_loss":           pred_loss,
            "enet_rss":            lasso_rss,
            "obj":                 obj,
            "bcd_alpha":           bcd_alpha_current,
            "bcd_l1_ratio":        bcd_l1_ratio_current,
            "cond_G":              cond_G,
            "stage1_screen_size":  int(len(screen_idx)),
            "active_cols":         int(n_active),
            "bcd_beta_nnz":        bcd_beta_nnz,
            "bcd_beta_frac":       bcd_beta_frac,
            "bcd_beta_l1":         bcd_beta_l1,
            "bcd_beta_l2":         bcd_beta_l2,
            "bcd_beta_max_abs":    bcd_beta_max,
            "bcd_beta_jaccard":    beta_jaccard,
            "bcd_beta_top10":      top_beta_str,
            "w_sum":               float(w.sum()),
            "w_min":               float(w.min()),
            "w_max":               max_w,
            "dominant_visit":      dominant_visit,
            "effective_visits":    effective_visits,
            "early_weight":        early_weight,
            "late_weight":         late_weight,
        })

        print(
            f"    pred_loss={pred_loss:.6f}  obj={obj:.6f}  "
            f"delta_obj={delta_obj:.2e}  delta_w={delta_w:.2e}  "
            f"w_sum={w.sum():.6f}  w_min={w.min():.4f}  "
            f"w_max={max_w:.4f}  effJ={effective_visits:.2f}  "
            f"dom_visit={dominant_visit}  "
            f"early={early_weight:.3f} late={late_weight:.3f}  "
            f"w={np.array2string(w, precision=3, suppress_small=True)}",
            flush=True,
        )

        w_prev = w.copy()
        prev_obj = obj
        prev_nz_global = nz_global.copy()

        if delta_w < tol and delta_obj < tol:
            print(f"  Converged at iter {it+1}", flush=True)
            break

    if best_beta_hat is not None and best_w is not None:
        return best_beta_hat, best_w, history, None

    return beta_hat, w, history, None


# ── Stage 2 ───────────────────────────────────────────────────
#
# For continuous Y, we use the Frisch-Waugh-Lovell (FWL) idea:
# 1. Residualize Y on X and C.
# 2. Residualize each screened mediator G_k on X and C.
# 3. Run LassoCV on the residualized data for candidate selection.
# 4. Refit OLS on the selected mediators to obtain beta estimates,
#    standard errors, and p-values.
#
# For binary Y, FWL does not hold for logistic regression, so:
# 1. Keep X and C explicitly in the logistic model.
# 2. Run penalized logistic regression on [X, C, G].
# 3. Refit ordinary logistic on X, C plus the selected mediators.
# 4. Use logistic Wald p-values for beta inference.
#
def stage2(Y, X, C, G, screen_idx, q=0.05,
           seed=0, n_folds=5, y_type="continuous",
           logit_c_min=-2.0, logit_c_max=2.0, logit_c_num=10):
    """
    Stage 2: penalized selection + OLS/logistic refit with raw beta p-values.

    Returns
    -------
    beta_hat   : length-K coefficient vector
    pvals_beta : length-K p-value vector
    sel_idx    : Lasso candidate indices used by the joint mediation test
    """
    screen_idx = np.asarray(screen_idx).copy()
    K          = G.shape[1]
    beta_hat   = np.zeros(K)
    pvals_beta = np.ones(K)

    if len(screen_idx) == 0:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    if y_type == "continuous":
        return _stage2_continuous(
            Y=Y, X=X, C=C, G=G, screen_idx=screen_idx,
            q=q, seed=seed, n_folds=n_folds,
        )
    elif y_type == "binary":
        return _stage2_binary(
            Y=Y, X=X, C=C, G=G, screen_idx=screen_idx,
            q=q, seed=seed, n_folds=n_folds,
            logit_c_min=logit_c_min,
            logit_c_max=logit_c_max,
            logit_c_num=logit_c_num,
        )
    else:
        raise ValueError(f"Unknown y_type: {y_type}")


def _stage2_continuous(Y, X, C, G, screen_idx, q, seed, n_folds):
    Y = np.asarray(Y, dtype=float).ravel()
    X = np.asarray(X, dtype=float).ravel()

    n          = len(Y)
    K          = G.shape[1]
    beta_hat   = np.zeros(K)
    pvals_beta = np.ones(K)

    Cmat = _as_confounder_matrix(C, n)
    Z    = np.column_stack([np.ones(n), X, Cmat])

    try:
        Ys = residualize_on_Z(Y, Z)
    except Exception:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    d = len(screen_idx)
    Gs = np.zeros((n, d))
    try:
        for j, k in enumerate(screen_idx):
            Gs[:, j] = residualize_on_Z(G[:, k], Z)
    except Exception:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    g_std = Gs.std(axis=0, ddof=0)
    near_const = g_std < 1e-8
    g_std[near_const] = 1.0
    g_mean = Gs.mean(axis=0)
    Gs_z = (Gs - g_mean) / g_std

    cv = max(2, min(n_folds, n - 1))

    try:
        cond_G_stage2 = float(np.linalg.cond(Gs_z))
    except Exception:
        cond_G_stage2 = np.nan

    try:
        lasso_cv = LassoCV(
            cv=cv,
            fit_intercept=False,
            max_iter=100000,
            tol=1e-5,
            selection="cyclic",
            n_jobs=1,
        )
        lasso_cv.fit(Gs_z, Ys)

        alpha_cv = float(lasso_cv.alpha_)
        coef_z = np.asarray(lasso_cv.coef_, dtype=float)
        coef_orig_scale = coef_z / g_std
        abs_coef = np.abs(coef_orig_scale)

        nonzero_raw_local = np.where(abs_coef > 1e-8)[0]
        n_nonzero_raw = int(len(nonzero_raw_local))

        coef_l1 = float(np.sum(abs_coef))
        coef_l2 = float(np.sqrt(np.sum(coef_orig_scale ** 2)))
        coef_max = float(abs_coef.max()) if len(abs_coef) else 0.0

        max_refit = 50
        nonzero_local = nonzero_raw_local.copy()
        if len(nonzero_local) > max_refit:
            order = np.argsort(abs_coef[nonzero_local])[::-1]
            nonzero_local = nonzero_local[order[:max_refit]]

        mse_mean = np.asarray(lasso_cv.mse_path_).mean(axis=1)
        best_i = int(np.argmin(mse_mean))
        alpha_grid_min = float(np.min(lasso_cv.alphas_))
        alpha_grid_max = float(np.max(lasso_cv.alphas_))

        top = np.argsort(-abs_coef)[:50]
        top_items = []
        for j in top:
            if abs_coef[j] <= 1e-8:
                continue
            k = int(screen_idx[j])
            top_items.append(f"{k}:{coef_orig_scale[j]:.4g}")
        top_str = ";".join(top_items)

        print("STAGE2_DIAG lasso_alpha:", alpha_cv, flush=True)
        print("STAGE2_DIAG stage1_screen_size:", int(d), flush=True)
        print("STAGE2_DIAG near_constant_cols:", int(np.sum(near_const)), flush=True)
        print("STAGE2_DIAG cond_G:", cond_G_stage2, flush=True)
        print("STAGE2_DIAG lasso_nonzero_raw:", n_nonzero_raw, flush=True)
        print("STAGE2_DIAG lasso_nonzero_after_cap:", int(len(nonzero_local)), flush=True)
        print(
            f"STAGE2_DIAG coef_l1={coef_l1:.4g} "
            f"coef_l2={coef_l2:.4g} coef_max_abs={coef_max:.4g}",
            flush=True,
        )
        print(
            f"STAGE2_DIAG alpha_grid_min={alpha_grid_min:.4g} "
            f"alpha_grid_max={alpha_grid_max:.4g} "
            f"alpha_best_index={best_i} "
            f"mse_best={float(mse_mean[best_i]):.6g}",
            flush=True,
        )
        print("STAGE2_DIAG top_coef:", top_str, flush=True)

    except Exception as e:
        print("STAGE2_DIAG lasso_failed:", repr(e), flush=True)
        return beta_hat, pvals_beta, np.array([], dtype=int)

    if len(nonzero_local) == 0:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    sel_idx = screen_idx[nonzero_local]
    Gs_sel = Gs[:, nonzero_local]

    dof = max(n - Z.shape[1] - len(nonzero_local), 1)
    try:
        coef, _, _, _ = linalg.lstsq(Gs_sel, Ys)
        res = Ys - Gs_sel @ coef
        mse = float(res @ res) / dof

        XtX_inv = linalg.solve(
            Gs_sel.T @ Gs_sel + 1e-8 * np.eye(len(nonzero_local)),
            np.eye(len(nonzero_local)),
            assume_a="sym",
        )
        se = np.sqrt(np.maximum(mse * np.diag(XtX_inv), 0.0))

        for j, k in enumerate(sel_idx):
            beta_hat[k] = coef[j]
            tval = coef[j] / se[j] if se[j] > 0 else 0.0
            pvals_beta[k] = 2.0 * stats.t.sf(abs(tval), df=dof)

    except Exception as e:
        print("STAGE2_DIAG ols_refit_failed:", repr(e), flush=True)
        return beta_hat, pvals_beta, np.array([], dtype=int)

    print("STAGE2_DIAG ols_refit_size:", int(len(sel_idx)), flush=True)
    print("STAGE2_DIAG beta_nominal_p_lt_0.05:", int(np.sum(pvals_beta[sel_idx] < 0.05)), flush=True)
    return beta_hat, pvals_beta, sel_idx


def _stage2_binary(Y, X, C, G, screen_idx, q, seed, n_folds,
                   logit_c_min, logit_c_max, logit_c_num):
    K          = G.shape[1]
    beta_hat   = np.zeros(K)
    pvals_beta = np.ones(K)

    Gs     = G[:, screen_idx]
    g_mean = Gs.mean(axis=0)
    g_std  = Gs.std(axis=0, ddof=0)
    g_std[g_std < 1e-8] = 1.0
    Gz     = (Gs - g_mean) / g_std

    D_sel = np.column_stack([X, C, Gz])
    Cs    = np.logspace(logit_c_min, logit_c_max, logit_c_num)

    try:
        clf = LogisticRegressionCV(
            Cs=Cs,
            penalty="l1",
            solver="saga",
            cv=n_folds,
            scoring="neg_log_loss",
            fit_intercept=True,
            max_iter=5000,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(D_sel, Y)
        coef_full     = clf.coef_.ravel()
        nonzero_local = np.where(np.abs(coef_full[2:]) > 1e-8)[0]
    except Exception:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    if len(nonzero_local) == 0:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    sel_idx  = screen_idx[nonzero_local]
    Gz_sel   = Gz[:, nonzero_local]
    D_refit  = sm.add_constant(np.column_stack([X, C, Gz_sel]), has_constant="add")

    try:
        fit    = sm.Logit(Y, D_refit).fit(disp=False)
        params = fit.params
        pvals  = fit.pvalues
        for j, k in enumerate(sel_idx):
            beta_hat[k]   = params[j + 3]
            pvals_beta[k] = pvals[j + 3]
    except Exception:
        return beta_hat, pvals_beta, np.array([], dtype=int)

    return beta_hat, pvals_beta, sel_idx


# ── IU IE test (vector p_alpha, w-free) ──────────────────────
def iu_ie_test_vec(pvals_beta, pa_vec, sel_idx, q=0.05):
    sel_idx = np.asarray(sel_idx)
    if len(sel_idx) == 0:
        return np.array([], dtype=int), np.array([])

    pvals_med = np.ones(len(sel_idx))
    for i, k in enumerate(sel_idx):
        pvals_med[i] = max(float(pa_vec[k]), float(pvals_beta[k]))

    ie_idx = sel_idx[bh(pvals_med, q)]
    return ie_idx, pvals_med


def stage1_screen_indices(pvals_alpha, q=0.05, method="bh",
                          max_screen=None, alpha_bonf=None):
    """
    Build the Stage 1 working family from vector alpha p-values.
    """
    pvals_alpha = np.asarray(pvals_alpha, dtype=float)
    K           = len(pvals_alpha)
    method      = str(method).lower()

    if method == "bh":
        si_all  = np.where(bh(pvals_alpha, q))[0]
        si_work = si_all.copy()
        rule    = f"Stage 1 BH q={q}"

    elif method == "bh_top":
        si_all = np.where(bh(pvals_alpha, q))[0]
        if max_screen is not None and len(si_all) > max_screen:
            si_work = si_all[np.argsort(pvals_alpha[si_all])[:max_screen]]
        else:
            si_work = si_all.copy()
        rule = f"Stage 1 BH q={q}, then top {max_screen}"

    elif method == "bonferroni":
        alpha     = q if alpha_bonf is None else alpha_bonf
        threshold = alpha / K
        si_all    = np.where(pvals_alpha <= threshold)[0]
        si_work   = si_all.copy()
        if max_screen is not None and len(si_work) > max_screen:
            si_work = si_work[np.argsort(pvals_alpha[si_work])[:max_screen]]
            rule    = (f"Stage 1 Bonferroni alpha={alpha} over K={K} "
                       f"(threshold={threshold:.3g}), then top {max_screen}")
        else:
            rule    = (f"Stage 1 Bonferroni alpha={alpha} over K={K} "
                       f"(threshold={threshold:.3g})")
    else:
        raise ValueError("method must be one of: 'bh', 'bh_top', 'bonferroni'.")

    meta = {
        "stage1_screen_method":      method,
        "stage1_screen_rule":        rule,
        "stage1_screen_q":           float(q),
        "stage1_screen_alpha_bonf":  None if alpha_bonf is None else float(alpha_bonf),
        "stage1_screen_max_screen":  None if max_screen is None else int(max_screen),
        "stage1_screen_K":           int(K),
        "n_stage1_screen_all":       int(len(si_all)),
        "n_stage1_screen":           int(len(si_work)),
    }

    return si_work.astype(int), si_all.astype(int), meta


# ── AR1 covariance ────────────────────────────────────────────
def ar1_cov(J, rho):
    idx = np.arange(J)
    return rho ** np.abs(idx[:, None] - idx[None, :])


# ── shared theta estimation for UNEQUAL visits ────────────────
def estimate_shared_theta_unequal(M_pilot, X, C, Ji_star, J_max, sa2_init=0.5):
    """
    Profile-likelihood estimate of shared covariance parameters
    (sa2, sb2, su2, rho) under the paper model, adapted for unequal
    visit counts.

    For subject i with Ji observed visits, the mediator mean model is
        M_ik[:Ji] = alpha_k[:Ji] * X_i + delta_k[:Ji] * C_i + error
    and the within-subject covariance is the top-left Ji x Ji block of
        V_i = sa2 * X_i^2 * AR1(rho) + sb2 * 1 1^T + su2 * I .

    M_pilot : (n, n_pilot, J_max), padded after Ji per subject
    """
    n, n_pilot, _ = M_pilot.shape
    X = np.asarray(X, dtype=float).ravel()
    C = np.asarray(C, dtype=float).ravel()
    Ji_star = np.asarray(Ji_star, dtype=int)

    Xc = X - X.mean()
    Cc = C - C.mean()
    # center each visit column using only subjects who reach that visit
    Mc = M_pilot.copy()
    for j in range(J_max):
        present = Ji_star >= (j + 1)
        if present.sum() > 0:
            Mc[present, :, j] -= M_pilot[present, :, j].mean(axis=0, keepdims=True)

    def neg_profile_ll(params):
        sa2 = float(np.exp(params[0]))
        sb2 = float(np.exp(params[1]))
        su2 = float(np.exp(params[2]))
        rho = float(np.clip(1.0 / (1.0 + np.exp(-params[3])), 1e-4, 1 - 1e-4))
        AR1 = ar1_cov(J_max, rho)

        log_det_total = 0.0
        # Normal equations for [alpha, delta], each J_max-dim, but per
        # subject only the first Ji entries are active.
        A = np.zeros((2 * J_max, 2 * J_max))
        Bmat = np.zeros((n_pilot, 2 * J_max))
        Vi_inv_list = [None] * n

        for i in range(n):
            Ji = int(Ji_star[i])
            ones_i = np.ones(Ji)
            Vi = (
                sa2 * Xc[i] ** 2 * AR1[:Ji, :Ji]
                + sb2 * np.outer(ones_i, ones_i)
                + su2 * np.eye(Ji)
            )
            try:
                Vi_inv = linalg.solve(Vi, np.eye(Ji), assume_a="pos")
                _, ld = np.linalg.slogdet(Vi)
            except Exception:
                return 1e10
            if not np.isfinite(ld):
                return 1e10
            Vi_inv_list[i] = Vi_inv
            log_det_total += ld

            # design for this subject: maps [alpha[:Ji], delta[:Ji]]
            Zi = np.hstack([Xc[i] * np.eye(Ji), Cc[i] * np.eye(Ji)])  # Ji x 2Ji
            # scatter into the J_max-sized system
            cols = np.r_[np.arange(Ji), J_max + np.arange(Ji)]
            ZtVi = Zi.T @ Vi_inv
            A[np.ix_(cols, cols)] += ZtVi @ Zi
            Bmat[:, cols] += Mc[i, :, :Ji] @ Vi_inv @ Zi

        try:
            A_inv = linalg.solve(A, np.eye(2 * J_max), assume_a="sym")
        except Exception:
            return 1e10

        coef_hat  = Bmat @ A_inv.T
        alpha_hat = coef_hat[:, :J_max]
        delta_hat = coef_hat[:, J_max:]

        qf = 0.0
        for i in range(n):
            Ji = int(Ji_star[i])
            R_i = (
                Mc[i, :, :Ji]
                - Xc[i] * alpha_hat[:, :Ji]
                - Cc[i] * delta_hat[:, :Ji]
            )
            qf += np.einsum("kj,jl,kl->", R_i, Vi_inv_list[i], R_i)

        return float(0.5 * n_pilot * log_det_total + 0.5 * qf)

    x0  = [np.log(max(sa2_init, 1e-6)), np.log(0.5), np.log(0.3), 0.0]
    bds = [(-6, 4)] * 3 + [(-4, 4)]
    res = minimize(
        neg_profile_ll, x0, method="L-BFGS-B", bounds=bds,
        options={"maxiter": 500, "ftol": 1e-9, "gtol": 1e-6},
    )

    sa2 = float(np.exp(res.x[0]))
    sb2 = float(np.exp(res.x[1]))
    su2 = float(np.exp(res.x[2]))
    rho = float(np.clip(1.0 / (1.0 + np.exp(-res.x[3])), 1e-4, 1 - 1e-4))
    return sa2, sb2, su2, rho


# ── GLS Stage 1 alpha screening for UNEQUAL visits ────────────
def stage1_unequal_gls(M, X, C, Ji_star, J_max=None, n_pilot=50,
                       seed=0, test="vector", w=None):
    """
    Stage 1 alpha screening under the paper model, via GLS with shared
    covariance parameters, adapted for unequal visit counts.

    Model (per subject i, over observed visits j = 1..Ji):
        M_ijk = mu_kj + alpha_0kj X_i + delta_kj C_i
              + b_ik + eta_ikj X_i + u_ikj
        eta_ik ~ N(0, sa2 AR1(rho)),  b_ik ~ N(0, sb2),  u_ik ~ N(0, su2 I)

    Returns
    -------
    alpha_hat : (K, J_max)   GLS estimate of alpha_0k (padded with 0 at
                             visits no subject reaches)
    pvals     : (K,)         chi2(df) vector-test p-values
    alpha_cov : (J_max,J_max) GLS covariance of alpha_hat[k] (shared)
    theta     : (sa2, sb2, su2, rho)
    meta      : dict
    """
    M       = np.asarray(M,       dtype=float)
    X       = np.asarray(X,       dtype=float).ravel()
    C       = np.asarray(C,       dtype=float).ravel()
    Ji_star = np.asarray(Ji_star, dtype=int)

    n, K, Jm = M.shape
    if J_max is None:
        J_max = Jm
    if J_max != Jm:
        raise ValueError(f"J_max={J_max} but M.shape[2]={Jm}")



    Xc = X - X.mean()
    Cc = C - C.mean()
    # center each visit column over subjects reaching that visit
    Mc = M.copy()
    for j in range(J_max):
        present = Ji_star >= (j + 1)
        if present.sum() > 0:
            Mc[present, :, j] -= M[present, :, j].mean(axis=0, keepdims=True)

    # 1) shared theta from pilot mediators
    sa2_init  = float(np.var(Mc[Mc != 0])) if np.any(Mc != 0) else 0.5
    sa2, sb2, su2, rho = estimate_shared_theta_unequal(
        Mc, Xc, Cc, Ji_star, J_max, sa2_init
    )
    AR1 = ar1_cov(J_max, rho)

    # 2) per-subject inverse covariance and GLS normal equations
    A    = np.zeros((2 * J_max, 2 * J_max))
    Bmat = np.zeros((K, 2 * J_max))
    Vi_inv_list = [None] * n
    n_at_visit  = np.zeros(J_max, dtype=int)

    for i in range(n):
        Ji = int(Ji_star[i])
        n_at_visit[:Ji] += 1
        ones_i = np.ones(Ji)
        Vi = (
            sa2 * Xc[i] ** 2 * AR1[:Ji, :Ji]
            + sb2 * np.outer(ones_i, ones_i)
            + su2 * np.eye(Ji)
        )
        try:
            Vi_inv = linalg.solve(Vi, np.eye(Ji), assume_a="pos")
        except Exception:
            Vi_inv = np.linalg.pinv(Vi)
        Vi_inv_list[i] = Vi_inv

        Zi   = np.hstack([Xc[i] * np.eye(Ji), Cc[i] * np.eye(Ji)])  # Ji x 2Ji
        cols = np.r_[np.arange(Ji), J_max + np.arange(Ji)]
        ZtVi = Zi.T @ Vi_inv
        A[np.ix_(cols, cols)] += ZtVi @ Zi
        Bmat[:, cols]         += Mc[i, :, :Ji] @ Vi_inv @ Zi

    # 3) solve GLS for [alpha, delta]
    # Some later-visit columns may be weakly identified; ridge-stabilize.
    A_reg = A + 1e-8 * np.eye(2 * J_max)
    try:
        A_inv = linalg.solve(A_reg, np.eye(2 * J_max), assume_a="sym")
    except Exception:
        A_inv = np.linalg.pinv(A_reg)

    coef_hat  = Bmat @ A_inv.T
    alpha_hat = coef_hat[:, :J_max]      # (K, J_max)
    # delta_hat = coef_hat[:, J_max:]    # available if needed

    alpha_cov = A_inv[:J_max, :J_max]    # shared covariance of alpha_hat[k]

    # 4) vector chi2 test on alpha_0k
    # Only test visits that at least one subject reaches.
    active = n_at_visit > 0
    df     = int(active.sum())

    a_act   = alpha_hat[:, active]              # (K, df)
    cov_act = alpha_cov[np.ix_(active, active)] # (df, df)
    try:
        prec_act = linalg.solve(cov_act, np.eye(df), assume_a="sym")
    except Exception:
        prec_act = np.linalg.pinv(cov_act)

    if test == "vector":
        T_vec = np.einsum("kj,jl,kl->k", a_act, prec_act, a_act)
        pvals = stats.chi2.sf(T_vec, df=df)
    elif test == "scalar":
        if w is None:
            raise ValueError("Scalar Stage 1 test requires w.")
        w = np.asarray(w, dtype=float).ravel()[active]
        var_wt = float(w @ cov_act @ w)
        if var_wt > 0:
            T = (a_act @ w) / np.sqrt(var_wt)
            pvals = 2.0 * stats.norm.sf(np.abs(T))
        else:
            pvals = np.ones(K)
    else:
        raise ValueError(f"Unknown test type: {test}")

    meta = {
        "n_at_visit": n_at_visit.tolist(),
        "df_vector":  df,
        "theta_sa2":  sa2,
        "theta_sb2":  sb2,
        "theta_su2":  su2,
        "theta_rho":  rho,
    }
    return alpha_hat, pvals, alpha_cov, (sa2, sb2, su2, rho), meta









# ── main real-data runner ─────────────────────────────────────
def run_realdata_unequal(X, C, M, Y, Ji_star, args):
    X       = np.asarray(X,       dtype=float).ravel()
    Y       = np.asarray(Y,       dtype=float).ravel()
    M       = np.asarray(M,       dtype=float)
    Ji_star = np.asarray(Ji_star, dtype=int)

    n, K, J_max = M.shape
    Cmat        = _as_confounder_matrix(C, n)

    if len(X) != n or len(Y) != n or len(Ji_star) != n:
        raise ValueError("X, Y, Ji_star, and M must have the same subject dimension.")
    if Cmat.shape[0] != n:
        raise ValueError("C and M must have the same subject dimension.")
    if np.any(Ji_star < 1) or np.any(Ji_star > J_max):
        raise ValueError("Ji_star must be between 1 and J_max.")

    # ── Step 1: Stage 1 alpha screening (GLS, paper model) ────
    alpha_hat, pa_stage1, alpha_cov, theta_hat, stage1_meta = stage1_unequal_gls(
        M=M, X=X, C=Cmat, Ji_star=Ji_star, J_max=J_max,
        n_pilot=min(50, M.shape[1]), seed=int(args.seed), test="vector",
    )

    si_broad, si_broad_all, stage1_screen_meta = stage1_screen_indices(
        pvals_alpha=pa_stage1,
        q=args.q,
        method="bonferroni",
        max_screen=None,
        alpha_bonf=args.q,
    )

    # ── Step 2: BCD weight estimation ─────────────────────────
    _, w_hat, hist, _ = bcd_loop_unequal(
        Y=Y,
        X=X,
        C=Cmat,
        M=M,
        Ji_star=Ji_star,
        screen_idx=si_broad,
        q=args.q,
        seed=int(args.seed),
        n_folds=args.cv,
        max_iter=args.bcd_iters,
        tol=args.bcd_tol,
    )

    print(f"w_hat: {w_hat}")
    print(f"min(w): {w_hat.min():.6f}")

    # ── Step 3: Stage 2 beta selection/refit ──────────────────
    G = weighted_summary_unequal(M, Ji_star, w_hat)

    beta_hat_wald, pvals_beta_wald, lasso_cand = stage2(
        Y=Y, X=X, C=Cmat, G=G,
        screen_idx=np.array(si_broad),
        q=args.q,
        y_type=args.y_type,
        seed=int(args.seed) + 9999,
        logit_c_min=args.logit_c_min,
        logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
    )

    # ── Step 4: Raw Stage 2 beta inference ────────────────────
    if len(lasso_cand) > 0 and args.perm_B > 0:
        beta_hat, pvals_beta, stat_obs = perm_pvals_fixedsel(
            Y=Y, X=X, C=Cmat, G=G,
            sel_idx=np.array(lasso_cand, dtype=int),
            B=args.perm_B,
            seed=int(args.seed) + 2024,
            stat=args.perm_stat,
            y_type=args.y_type,
        )
    else:
        beta_hat   = beta_hat_wald
        pvals_beta = pvals_beta_wald
        stat_obs   = np.zeros(K)

    stage2_selected = np.asarray(lasso_cand, dtype=int)

    # The permutation refit uses standardized G. Convert its coefficient back
    # to the unstandardized G = M @ w scale used by the manuscript IE formula.
    G_sd = np.ones(K)
    if len(lasso_cand) > 0:
        G_sd[stage2_selected] = G[:, stage2_selected].std(axis=0, ddof=0)
        G_sd[G_sd < 1e-8] = 1.0
        if args.perm_B > 0 or args.y_type == "binary":
            beta_hat[stage2_selected] /= G_sd[stage2_selected]

    # ── Step 5: Final vector IU mediation test ────────────────
    ie_idx, pvals_med_selected = iu_ie_test_vec(
        pvals_beta=pvals_beta,
        pa_vec=pa_stage1,
        sel_idx=stage2_selected,
        q=args.q,
    )

    alpha_weighted = alpha_hat @ w_hat
    IE_hat         = alpha_weighted * beta_hat

    p_med = np.ones(K)
    for k in stage2_selected:
        p_med[k] = max(float(pa_stage1[k]), float(pvals_beta[k]))
    p_ie_q = np.ones(K)
    if len(stage2_selected) > 0:
        p_ie_q[stage2_selected] = bh_qvalues(p_med[stage2_selected])

    return {
        "alpha_hat":          alpha_hat,
        "p_alpha_stage1":     pa_stage1,
        "alpha_cov":          alpha_cov,
        "theta_hat":          theta_hat,
        "stage1_meta":        stage1_meta,
        "stage1_screen":      si_broad,

        "w_hat":              w_hat,
        "bcd_history":        hist,
        "G":                  G,

        "beta_hat":           beta_hat,
        "G_sd":               G_sd,
        "p_beta":             pvals_beta,
        "beta_stat_obs":      stat_obs,
        "stage2_lasso_candidate": np.array(lasso_cand, dtype=int),
        "stage2_selected":    np.array(stage2_selected, dtype=int),
        "beta_tested":        np.asarray(lasso_cand, dtype=int),
        "n_stage1_screen_all": int(len(si_broad_all)),
        "n_stage1_screen":    int(len(si_broad)),
        "stage1_screen_rule": stage1_screen_meta["stage1_screen_rule"],

        "alpha_weighted":     alpha_weighted,
        "p_alpha_weighted":   pa_stage1,
        "p_alpha_IE_vec":     pa_stage1,
        "IE_hat":             IE_hat,
        "p_med":              p_med,
        "p_ie_q":             p_ie_q,
        "ie_selected":        ie_idx,

        "summary": {
            "dataset":              "GSE65391",
            "n":                    int(n),
            "K":                    int(K),
            "J_max":                int(J_max),
            "q":                    float(args.q),
            "n_stage1_screen_all":  int(len(si_broad_all)),
            "n_stage1_screen":      int(len(si_broad)),
            "stage1_screen_rule":   stage1_screen_meta["stage1_screen_rule"],
            "n_beta_tested":        int(len(lasso_cand)),
            "perm_B":               int(args.perm_B),
            "perm_stat":            args.perm_stat,
            "ie_selection_rule":   "BH_on_max_raw_alpha_beta_p_over_lasso_candidates",
            "ie_bh_family":      "stage2_lasso_candidates",
            "n_ie_bh_family":    int(len(stage2_selected)),
            "n_stage2_selected":    int(len(stage2_selected)),
            "n_ie_selected":        int(len(ie_idx)),
            "Ji_star_counts": {
                int(j): int(np.sum(Ji_star == j))
                for j in sorted(np.unique(Ji_star))
            },
            "n_at_visit": stage1_meta.get("n_at_visit", None),
        },
    }


def main():
    args = parse_args()

    base_dir = Path(args.data_dir)
    outcome = args.outcome[2:] if args.outcome.startswith("Y_") else args.outcome

    if args.outdir is None:
        outdir = REPO_ROOT / "res" / "real_data" / "sle" / "reproduced"
    else:
        outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    paths = {
        "X":       base_dir / "X.npy",
        "C":       base_dir / "C.npy",
        "Y":       base_dir / "Y.npy",
        "M":       base_dir / "M.npy",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input file(s):\n" + "\n".join(missing))

    X       = np.load(paths["X"])
    C       = np.load(paths["C"])
    Y       = np.load(paths["Y"])
    M       = np.load(paths["M"])

    # Missing visits are stored as all-zero trailing slices in M. Infer each
    # subject's observed visit count from that marker, as in the public API.
    all_nan = np.isnan(M).all(axis=1)
    all_zero = np.all(M == 0, axis=1)
    missing_visit = all_nan | all_zero
    partial_nan = np.isnan(M).any(axis=1) & ~all_nan
    if np.any(partial_nan):
        raise ValueError("NaNs in M must cover every mediator at a visit.")
    if np.any(missing_visit[:, :-1] & ~missing_visit[:, 1:]):
        raise ValueError("Missing visits in M must be trailing visits for each subject.")
    Ji_star = M.shape[2] - missing_visit.sum(axis=1)
    if np.any(Ji_star < 1) or not np.any(Ji_star == M.shape[2]):
        raise ValueError("M must contain 1..J trailing-padded visits and at least one full record.")

    feature_path = base_dir / "mediator_features.csv"
    feature_info = pd.read_csv(feature_path) if feature_path.exists() else None

    result = run_realdata_unequal(X=X, C=C, M=M, Y=Y, Ji_star=Ji_star, args=args)

    K = len(result["p_alpha_stage1"])
    if feature_info is None:
        feature_info = pd.DataFrame({"mediator_index": np.arange(K)})

    # Exploratory labels
    stage2_lasso_candidate = np.zeros(K, dtype=bool)
    stage2_lasso_candidate[result["stage2_lasso_candidate"]] = True
    stage2_nominal         = stage2_lasso_candidate & (result["p_beta"] < 0.05)

    p_med_exploratory = np.ones(K)
    for k in np.where(stage2_lasso_candidate)[0]:
        p_med_exploratory[k] = max(
            float(result["p_alpha_weighted"][k]),
            float(result["p_beta"][k]),
        )

    ie_nominal = stage2_lasso_candidate & (p_med_exploratory < 0.05)

    result["summary"]["n_stage2_lasso_candidate"] = int(stage2_lasso_candidate.sum())
    result["summary"]["n_stage2_nominal"]          = int(stage2_nominal.sum())
    result["summary"]["n_ie_nominal"]              = int(ie_nominal.sum())
    result["summary"]["data_dir"]                  = str(base_dir)
    result["summary"]["prescreen"]                 = args.prescreen
    result["summary"]["outcome"]                   = f"Y_{outcome}"
    result["summary"]["M_version"]                 = f"K{args.K}"
    result["summary"]["input_files"]               = {
        key: str(path) for key, path in paths.items()
    }
    result["summary"]["feature_path"]              = str(feature_path)
    result["summary"]["analysis_type"]             = "GSE65391_SLE_mediator_residual_final"
    result["summary"]["beta_coefficient_scale"]     = "original_weighted_mediator_summary"
    result["summary"]["permutation_scheme"]         = "covariate_adjusted_mediator_residual_fixed_selection"

    with open(outdir / "run_summary.json", "w") as f:
        json.dump(result["summary"], f, indent=2)

    pd.DataFrame({
        "j_star": np.arange(1, len(result["w_hat"]) + 1),
        "w_hat":  result["w_hat"],
    }).to_csv(outdir / "estimated_weight.csv", index=False)

    pd.DataFrame(result["bcd_history"]).to_csv(outdir / "bcd_history.csv", index=False)

    alpha_cols = {
        f"alpha_v{j+1}": result["alpha_hat"][:, j]
        for j in range(result["alpha_hat"].shape[1])
    }
    stage1_df = pd.concat([
        feature_info.reset_index(drop=True),
        pd.DataFrame(alpha_cols),
        pd.DataFrame({
            "p_alpha_stage1": result["p_alpha_stage1"],
            "alpha_screen":   False,
        }),
    ], axis=1)
    stage1_df.loc[result["stage1_screen"], "alpha_screen"] = True
    stage1_df.to_csv(outdir / "stage1_alpha_screen.csv", index=False)

    stage2_df = pd.concat([
        feature_info.reset_index(drop=True),
        pd.DataFrame({
            "beta_hat":              result["beta_hat"],
            "G_sd":                  result["G_sd"],
            "p_beta":                result["p_beta"],
            "beta_stat_obs":         result["beta_stat_obs"],
            "stage2_lasso_candidate": stage2_lasso_candidate,
            "stage2_nominal":        stage2_nominal,
            "stage2_selected":       False,
        }),
    ], axis=1)
    stage2_df.loc[result["stage2_selected"], "stage2_selected"] = True
    stage2_df = stage2_df.sort_values(
        ["stage2_selected", "stage2_nominal", "p_beta"],
        ascending=[False, False, True],
    )
    stage2_df.to_csv(outdir / "stage2_beta_results.csv", index=False)

    ie_df = pd.concat([
        feature_info.reset_index(drop=True),
        pd.DataFrame({
            "alpha_weighted":         result["alpha_weighted"],
            "p_alpha_weighted":       result["p_alpha_weighted"],
            "beta_hat":               result["beta_hat"],
            "G_sd":                   result["G_sd"],
            "p_beta":                 result["p_beta"],
            "IE_hat":                 result["IE_hat"],
            "p_med":                  result["p_med"],
            "p_ie_q":                 result["p_ie_q"],
            "p_med_exploratory":      p_med_exploratory,
            "alpha_screen":           False,
            "stage2_lasso_candidate": stage2_lasso_candidate,
            "stage2_nominal":         stage2_nominal,
            "ie_nominal":             ie_nominal,
            "stage2_selected":        False,
            "ie_selected":            False,
        }),
    ], axis=1)
    ie_df.loc[result["stage1_screen"],    "alpha_screen"]    = True
    ie_df.loc[result["stage2_selected"],  "stage2_selected"] = True
    ie_df.loc[result["ie_selected"],      "ie_selected"]     = True
    ie_df = ie_df.sort_values(
        ["ie_selected", "ie_nominal", "p_med_exploratory"],
        ascending=[False, False, True],
    )
    ie_df.to_csv(outdir / "indirect_effect_results.csv", index=False)
    ie_df.loc[ie_df["ie_selected"]].to_csv(outdir / "selected_mediators.csv", index=False)

    print(json.dumps(result["summary"], indent=2))
    print(f"Saved outputs to {outdir}")


if __name__ == "__main__":
    main()
