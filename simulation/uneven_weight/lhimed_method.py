"""LHiMed estimator used by the uneven-weight simulation settings.

Pipeline:
  Stage 1 : theta-estimated vector GLS screen + Bonferroni
  BCD     : estimate adaptive longitudinal weight w
  Stage 2 : Lasso candidates + covariate-adjusted mediator-residual test
  IE      : BH on max(raw vector p_alpha, raw p_beta) over all candidates
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.optimize import minimize
from scipy.special import expit

from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV, LassoCV
from penalized_logistic import logistic_l1_cv_mediators_only

import simulation_dgp as base
import statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lhimed.permutation import perm_pvals_fixedsel


# ── arguments ─────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n",            type=int,   default=300)
    p.add_argument("--J",            type=int,   default=4)
    p.add_argument("--K",            type=int,   default=1000)
    p.add_argument("--n_true",       type=int,   default=20)
    p.add_argument("--n_alpha_only", type=int,   default=10)
    p.add_argument("--n_beta_only",  type=int,   default=10)
    p.add_argument("--cv",  type=int,   default=5)
    p.add_argument("--alpha_min",    type=float, default=0.2)
    p.add_argument("--alpha_max",    type=float, default=0.5)
    p.add_argument("--sigma_a",      type=float, default=1.0)
    p.add_argument("--sigma_b",      type=float, default=0.3)
    p.add_argument("--sigma_u",      type=float, default=0.3)
    p.add_argument("--sigma_e",      type=float, default=1.0)
    p.add_argument("--rho",          type=float, default=0.5)
    p.add_argument("--beta_min",     type=float, default=0.5)
    p.add_argument("--beta_max",     type=float, default=1.0)
    p.add_argument("--delta_min", type=float, default=0.1) # confounder C: M|C
    p.add_argument("--delta_max", type=float, default=0.3) # confounder C: M|C
    p.add_argument("--gamma-c", type=float, default=0.5)    # confounder C: Y|C
    p.add_argument("--R",            type=int,   default=10)
    p.add_argument("--q",            type=float, default=0.1)
    p.add_argument("--n_pilot",      type=int,   default=50)
    p.add_argument("--n_cores",      type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--outdir",       type=str,   default=".")
    p.add_argument("--dgp_weight",   type=str,   default="manual")
    p.add_argument("--w_c", type=float, default=1.5)
    p.add_argument("--bcd_iters",    type=int,   default=30)
    p.add_argument("--bcd_tol",      type=float, default=1e-4)
    p.add_argument("--y_type",      type=str,   default="continuous", choices=["continuous", "binary"])
    p.add_argument("--gamma_0", type=float, default=0.0)
    p.add_argument("--gamma_x", type=float, default=0.5)
    p.add_argument("--mu_m", type=float, default=0.0)
    p.add_argument("--logit_c_min", type=float, default=-1.)
    p.add_argument("--logit_c_max", type=float, default=2.)
    p.add_argument("--logit_c_num", type=int, default=10)
    p.add_argument("--perm_B", type=int, default=500)
    p.add_argument("--stage1_method",
               type=str,
               default="bonferroni",
               choices=["bh", "bh_top", "bonferroni"])

    p.add_argument("--stage1_max_screen",
               type=int,
               default=None)

    p.add_argument("--stage1_alpha_bonf",
               type=float,
               default=None)


    return p.parse_known_args()[0]


# ── helpers ───────────────────────────────────────────────────
def residualize(Y, X):
    """FWL residualize Y on X. Returns (Y_tilde, Xc, Xv)."""
    Xc = X - X.mean()
    Xv = float(Xc @ Xc)
    if Xv < 1e-10:
        return None, None, None
    return Y - Y.mean() - (float(Xc @ Y) / Xv) * Xc, Xc, Xv

def w_similarity(w_hat, w_true):
    w_hat = np.asarray(w_hat, dtype=float)
    w_true = np.asarray(w_true, dtype=float)

    denom = np.linalg.norm(w_hat) * np.linalg.norm(w_true)
    if denom < 1e-12:
        return np.nan

    return float(w_hat @ w_true / denom)

def bh(pvals, q):
    pvals = np.asarray(pvals, dtype=float)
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




# ── w initialization from alpha_hat ──────────────────────────
WEIGHT_FLOOR = 0.025


def floor_and_rescale(u, eps=WEIGHT_FLOOR):
    """Fix weights below eps, rescaling only the mass above eps."""
    u = np.asarray(u, dtype=float).ravel()
    J = len(u)

    if J * eps >= 1:
        raise ValueError("Need J * eps < 1.")

    v = np.maximum(u, eps)
    extra = v - eps
    if extra.sum() <= 1e-12:
        return np.ones(J) / J
    return eps + (1.0 - J * eps) * extra / extra.sum()



def logistic_nll(Y, eta):
    p = expit(eta)
    eps = 1e-12
    return -float(np.sum(Y * np.log(p + eps) + (1.0 - Y) * np.log(1.0 - p + eps)))


def update_w_bcd_logistic(Y, X, C, M, screen_idx, beta_hat, base_eta,
                          w_prev):
    """
    Logistic BCD w update with beta fixed and a lower-bounded simplex.
    """
    beta_sel = beta_hat[screen_idx]

    if np.sum(np.abs(beta_sel) > 1e-10) < 1:
        return w_prev

    w0 = floor_and_rescale(w_prev)

    def obj(w):
        G = M[:, screen_idx, :] @ w
        eta = base_eta + G @ beta_sel
        return logistic_nll(Y, eta) / len(Y)

    cons = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1.0,
        "jac": lambda w: np.ones_like(w),
    }

    try:
        opt = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=[(WEIGHT_FLOOR, 1.0)] * len(w0),
            constraints=[cons],
            options={"maxiter": 200, "ftol": 1e-8},
        )
    except Exception:
        return w_prev

    if not opt.success:
        return w_prev

    return floor_and_rescale(opt.x)

# ── BCD w update ─────────────────────────────────────────────
def bcd_loop_binary(Y, X, C, M, alpha_hat, screen_idx,
                    q=0.05, seed=0, n_folds=5,
                    max_iter=10, tol=1e-4,
                    w_true=None,
                    logit_c_min=-1.0, logit_c_max=2.0, logit_c_num=10):
    """
    BCD for binary Y using logistic likelihood.

    Beta step: logistic L1 regression penalizing G(w) only.
    w step: minimize logistic negative log-likelihood with beta fixed.
    """
    Y = np.asarray(Y, dtype=float).ravel()
    X = np.asarray(X, dtype=float).ravel()
    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        Cmat = C.reshape(len(Y), 1)
    else:
        Cmat = C

    K = M.shape[1]
    J = M.shape[2]
    n = len(Y)

    w = np.ones(J) / J

    history = []
    w_prev = w.copy()
    loss = np.inf
    w_err_init = float(np.linalg.norm(w - w_true)) if w_true is not None else None
    Cs = np.logspace(logit_c_min, logit_c_max, logit_c_num)

    if len(screen_idx) == 0:
        return np.zeros(K), w, history, w_err_init

    for it in range(max_iter):
        G = M[:, screen_idx, :] @ w

        g_mean = G.mean(axis=0)
        g_std = G.std(axis=0, ddof=0)
        g_std[g_std < 1e-8] = 1.0
        Gz = (G - g_mean) / g_std

        try:
            Z = np.column_stack([np.ones(n), X, Cmat])
            nuisance, beta_z, _ = logistic_l1_cv_mediators_only(
                Y.astype(int), Z, Gz, Cs,
                cv=max(2, min(n_folds, n - 1)),
            )
            beta_orig = beta_z / g_std

            beta_hat = np.zeros(K)
            beta_hat[screen_idx] = beta_orig

            base_eta = (
                Z @ nuisance
                - np.sum(beta_z * g_mean / g_std)
            )

        except Exception:
            beta_hat = np.zeros(K)
            break

        w = update_w_bcd_logistic(
    Y=Y,
    X=X,
    C=Cmat,
    M=M,
    screen_idx=screen_idx,
    beta_hat=beta_hat,
    base_eta=base_eta,
    w_prev=w_prev,
)


        G_new = M[:, screen_idx, :] @ w
        eta_new = base_eta + G_new @ beta_hat[screen_idx]

        loss_prev = loss
        loss = logistic_nll(Y, eta_new) / n
        delta = float(np.linalg.norm(w - w_prev))
        delta_loss = abs(loss_prev - loss)
        w_err = float(np.linalg.norm(w - w_true)) if w_true is not None else None

        history.append((it + 1, delta, w_err, loss))
        w_prev = w.copy()

        if delta < tol and delta_loss < tol:
            break

    return beta_hat, w, history, w_err_init


def update_w_bcd(Ys, M, Z, screen_idx, beta_hat, w_prev):
    """
    BCD w update with beta fixed and a lower-bounded simplex.
    """
    beta_sel = beta_hat[screen_idx]

    if np.sum(np.abs(beta_sel) > 1e-10) < 1:
        return w_prev

    S = np.einsum("k,nkj->nj", beta_sel, M[:, screen_idx, :])
    S = residualize_on_Z(S, Z)
    n = len(Ys)

    def obj(w):
        r = Ys - S @ w
        return 0.5 * float(r @ r) / n

    def grad(w):
        return -(S.T @ (Ys - S @ w)) / n

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0,
            "jac": lambda w: np.ones_like(w)}

    w0 = floor_and_rescale(w_prev)


    try:
        opt = minimize(
            obj,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=[(WEIGHT_FLOOR, 1.0)] * len(w0),
            constraints=[cons],
            options={"maxiter": 200, "ftol": 1e-8},
        )
    except Exception:
        return w_prev

    if not opt.success:
        return w_prev

    return floor_and_rescale(opt.x)

def residualize_on_Z(v, Z):
    coef, _, _, _ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ coef


def bcd_loop(Y, X, C, M, alpha_hat, screen_idx,
             q=0.05, seed=0, n_folds=5,
             max_iter=10, tol=1e-4,
             w_true=None):
    """
    BCD for continuous Y with a lower-bounded simplex weight constraint.
    """
    K = M.shape[1]
    J = M.shape[2]
    n = len(Y)

    w = np.ones(J) / J

    if len(screen_idx) == 0:
        w_err_init = float(np.linalg.norm(w - w_true)) if w_true is not None else None
        return np.zeros(K), w, [], w_err_init

    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        Cmat = C.reshape(n, 1)
    else:
        Cmat = C

    Z = np.column_stack([np.ones(n), X, Cmat])

    try:
        Ys = residualize_on_Z(Y, Z)
    except Exception:
        return np.zeros(K), w, [], None

    history = []
    w_prev = w.copy()
    loss = np.inf
    w_err_init = float(np.linalg.norm(w - w_true)) if w_true is not None else None

    for it in range(max_iter):
        G = M[:, screen_idx, :] @ w
        d = len(screen_idx)
        Gs = np.zeros((n, d))

        for j in range(d):
            Gs[:, j] = residualize_on_Z(G[:, j], Z)

        try:
            lasso = LassoCV(
                cv=max(2, min(n_folds, n - 1)),
                fit_intercept=False,
                max_iter=5000,
                random_state=seed + it,
                n_jobs=1,
            )
            lasso.fit(Gs, Ys)

            beta_hat = np.zeros(K)
            beta_hat[screen_idx] = lasso.coef_

        except Exception:
            beta_hat = np.zeros(K)

        w = update_w_bcd(
            Ys=Ys,
            M=M,
            Z=Z,
            screen_idx=screen_idx,
            beta_hat=beta_hat,
            w_prev=w_prev,
        )

        G_new = M @ w
        G_new_res = np.zeros((n, K))

        for k in range(K):
            G_new_res[:, k] = residualize_on_Z(G_new[:, k], Z)

        loss_prev = loss
        loss = float(np.sum((Ys - G_new_res @ beta_hat) ** 2) / (2 * n))

        delta = float(np.linalg.norm(w - w_prev))
        delta_loss = abs(loss_prev - loss)
        w_err = float(np.linalg.norm(w - w_true)) if w_true is not None else None

        history.append((it + 1, delta, w_err, loss))
        w_prev = w.copy()

        if delta < tol and delta_loss < tol:
            break

    return beta_hat, w, history, w_err_init

# Stage 2 depends on the outcome family.
#
# For continuous Y, we use the Frisch-Waugh-Lovell (FWL) idea:
# 1. Residualize Y on X.
# 2. Residualize each screened mediator G_k on X.
# 3. Run ElasticNet on the residualized data.
# 4. Refit OLS on the selected mediators to obtain beta estimates,
#    standard errors, and p-values.
#
# This works because in the linear model, residualizing on X is equivalent
# to adjusting for X directly in the regression.
#
# For binary Y, we cannot do that. FWL does not hold for logistic regression,
# so Y should not be residualized first. Instead:
# 1. Keep X explicitly in the logistic model.
# 2. Run penalized logistic regression on [X, G].
# 3. Refit an ordinary logistic regression on X plus the selected mediators.
# 4. Use logistic Wald p-values for beta inference.
#
# In both cases, lasso first defines a candidate family. BH is then applied over
# that lasso-retained family, not over the full Stage 1 screen.
# ── Stage 2: continuous or binary Y ─────────────────────────────────────────
def stage2(Y, X, C, G, screen_idx, q=0.05,
           seed=0, n_folds=5, y_type="continuous",
           logit_c_min=-2.0, logit_c_max=2.0, logit_c_num=10):
    """
    Stage 2 with scalar confounder C.

    Returns
    -------
    beta_hat   : length-K vector of Stage 2 coefficients for mediator terms
    pvals_beta : length-K vector of p-values for mediator terms
    sel_idx    : lasso candidate indices
    """
    screen_idx = np.asarray(screen_idx).copy()
    K = G.shape[1]
    beta_hat = np.zeros(K)
    pvals_beta = np.ones(K)

    if len(screen_idx) == 0:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    if y_type == "continuous":
        return _stage2_continuous(
            Y=Y, X=X, C=C, G=G, screen_idx=screen_idx, q=q,
             seed=seed, n_folds=n_folds
        )
    elif y_type == "binary":
        return _stage2_binary(
            Y=Y, X=X, C=C, G=G, screen_idx=screen_idx, q=q,
           seed=seed, n_folds=n_folds,
            logit_c_min=logit_c_min,
            logit_c_max=logit_c_max,
            logit_c_num=logit_c_num,
        )
    else:
        raise ValueError(f"Unknown y_type: {y_type}")





def _stage2_continuous(Y, X, C, G, screen_idx, q, seed, n_folds):
    n = len(Y)
    K = G.shape[1]
    beta_hat = np.zeros(K)
    pvals_beta = np.ones(K)

    # FWL on both X and confounder C
    Z = np.column_stack([np.ones(n), X, C])

    try:
        Ys = residualize_on_Z(Y, Z)
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    d = len(screen_idx)
    Gs = np.zeros((n, d))
    try:
        for j, k in enumerate(screen_idx):
            Gs[:, j] = residualize_on_Z(G[:, k], Z)
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    # Penalized selection on residualized mediators
    try:
        lasso = LassoCV(
    cv=n_folds,
    fit_intercept=False,
    max_iter=5000,
    random_state=seed,
    n_jobs=1,
)

        lasso.fit(Gs, Ys)
        nonzero_local = np.where(np.abs(lasso.coef_) > 1e-8)[0]
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    if len(nonzero_local) == 0:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    sel_idx = screen_idx[nonzero_local]
    Gs_sel = Gs[:, nonzero_local]

    # OLS refit on residualized scale
    dof = max(n - len(nonzero_local), 1)
    try:
        coef, _, _, _ = linalg.lstsq(Gs_sel, Ys)
        res = Ys - Gs_sel @ coef
        mse = float(res @ res) / dof
        XtX_inv = linalg.solve(
            Gs_sel.T @ Gs_sel + 1e-8 * np.eye(len(nonzero_local)),
            np.eye(len(nonzero_local))
        )
        se = np.sqrt(mse * np.diag(XtX_inv))
        for j, k in enumerate(sel_idx):
            beta_hat[k] = coef[j]
            tval = coef[j] / se[j] if se[j] > 0 else 0.0
            pvals_beta[k] = 2.0 * stats.t.sf(abs(tval), df=dof)
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    return beta_hat, pvals_beta, sel_idx


def _stage2_binary(Y, X, C, G, screen_idx, q, seed, n_folds,
                   logit_c_min, logit_c_max, logit_c_num):
    K = G.shape[1]
    beta_hat = np.zeros(K)
    pvals_beta = np.ones(K)

    Gs = G[:, screen_idx]

    # Standardize screened mediators
    g_mean = Gs.mean(axis=0)
    g_std = Gs.std(axis=0, ddof=0)
    g_std[g_std < 1e-8] = 1.0
    Gz = (Gs - g_mean) / g_std

    # Penalized logistic model includes both X and C
    D_sel = np.column_stack([X, C, Gz])
    Cs = np.logspace(logit_c_min, logit_c_max, logit_c_num)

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
        coef_full = clf.coef_.ravel()

        # coef_full[0] = X, coef_full[1] = C, coef_full[2:] = mediators
        nonzero_local = np.where(np.abs(coef_full[2:]) > 1e-8)[0]
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    if len(nonzero_local) == 0:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    sel_idx = screen_idx[nonzero_local]

    # Refit unpenalized logistic with X and C always included
    Gz_sel = Gz[:, nonzero_local]
    D_refit = sm.add_constant(np.column_stack([X, C, Gz_sel]), has_constant="add")

    try:
        fit = sm.Logit(Y, D_refit).fit(disp=False)
        params = fit.params
        pvals = fit.pvalues

        # params[0] intercept, params[1] X, params[2] C, params[3:] mediators
        for j, k in enumerate(sel_idx):
            beta_hat[k] = params[j + 3]
            pvals_beta[k] = pvals[j + 3]
    except Exception:
        empty = np.array([], dtype=int)
        return beta_hat, pvals_beta, empty

    return beta_hat, pvals_beta, sel_idx


# ── IU IE test (vector p_alpha, w-free) ──────────────────────
def iu_ie_test_vec(alpha_hat, pvals_beta, pa_vec,
                   sel_idx, si_broad, q=0.05):
    """
    IU IE test: p_k^med = max(p_k^alpha_vec, p_k^beta)
    BH over the selected IE candidate family.

    p_k^alpha_vec: Stage 1 vector p-value, w-free, reused at no cost.
    p_k^beta:      Raw post-selection beta p-value.

    Tests composite null: H0: alpha_k=0 OR beta_k=0.
    """
    sel_idx  = np.asarray(sel_idx)
    si_broad = np.asarray(si_broad)

    if len(sel_idx) == 0:
        return np.array([], dtype=int), np.array([])

    pvals_med = np.ones(len(sel_idx))
    for i, k in enumerate(sel_idx):
        pvals_med[i] = max(float(pa_vec[k]), float(pvals_beta[k]))

    rej = bh(pvals_med, q)
    ie_idx = sel_idx[rej]
    return ie_idx, pvals_med

def stage1(M, X, C, J, n_pilot, rng, test="vector", w=None, w_c=0.75,
           ridge_A=1e-8):
    """
    Stage 1 screening with scalar confounder adjustment.

    Mediator model:
        M_ikj = alpha_kj X_i + delta_kj C_i + error_ikj.

    Default test is vector and w-free:
        H0: alpha_k = 0 in R^J.

    Optional scalar test:
        H0: w^T alpha_k = 0,
    where w should satisfy sum(w)=1 and ||w||_inf <= w_c.
    """
    n, K, Jm = M.shape
    if Jm != J:
        raise ValueError(f"Expected M.shape[2] == J, got {Jm} and {J}")

    X = np.asarray(X, dtype=float).ravel()
    C = np.asarray(C, dtype=float).ravel()
    M = np.asarray(M, dtype=float)

    if len(X) != n or len(C) != n:
        raise ValueError("X and C must have length n.")

    if not hasattr(rng, "choice"):
        rng = np.random.default_rng(rng)

    Xc = X - X.mean()
    Cc = C - C.mean()
    Mc = M - M.mean(axis=0, keepdims=True)

    ones = np.ones(J)

    pilot_size = min(int(n_pilot), K)
    pilot_idx = rng.choice(K, size=pilot_size, replace=False)
    M_pilot = Mc[:, pilot_idx, :]

    sa2_init = float(np.var(M_pilot))
    if not np.isfinite(sa2_init) or sa2_init <= 1e-10:
        sa2_init = 1.0

    try:
        sa2, sb2, su2, rho = base.estimate_shared_theta(
            M_pilot, Xc, Cc, J, sa2_init
        )
    except TypeError:
        # fallback if old helper does not yet accept C
        sa2, sb2, su2, rho = base.estimate_shared_theta(
            M_pilot, Xc, J, sa2_init
        )

    sa2 = max(float(sa2), 1e-10)
    sb2 = max(float(sb2), 1e-10)
    su2 = max(float(su2), 1e-10)
    rho = float(np.clip(rho, -0.95, 0.95))

    AR1_hat = base.ar1_cov(J, rho)

    Vi_inv_arr = np.zeros((n, J, J))

    for i in range(n):
        Vi = (
            sa2 * (Xc[i] ** 2) * AR1_hat
            + sb2 * np.outer(ones, ones)
            + su2 * np.eye(J)
        )

        Vi = 0.5 * (Vi + Vi.T) + 1e-8 * np.eye(J)

        try:
            Vi_inv_arr[i] = linalg.solve(Vi, np.eye(J), assume_a="pos")
        except Exception:
            Vi_inv_arr[i] = np.linalg.pinv(Vi)

    A = np.zeros((2 * J, 2 * J))
    B = np.zeros((K, 2 * J))

    for i in range(n):
        Zi = np.hstack([
            Xc[i] * np.eye(J),
            Cc[i] * np.eye(J),
        ])

        Vi_inv = Vi_inv_arr[i]

        A += Zi.T @ Vi_inv @ Zi
        B += Mc[i] @ Vi_inv @ Zi

    A = 0.5 * (A + A.T) + ridge_A * np.eye(2 * J)

    try:
        A_inv = linalg.solve(A, np.eye(2 * J), assume_a="pos")
    except Exception:
        A_inv = np.linalg.pinv(A)

    coef_hat = B @ A_inv.T

    alpha_hat = coef_hat[:, :J]
    delta_hat = coef_hat[:, J:]  # not returned, but useful for debugging

    alpha_cov = 0.5 * (A_inv[:J, :J] + A_inv[:J, :J].T)

    try:
        alpha_prec = linalg.solve(
            alpha_cov + 1e-10 * np.eye(J),
            np.eye(J),
            assume_a="pos",
        )
    except Exception:
        alpha_prec = np.linalg.pinv(alpha_cov)

    test = str(test).lower()

    if test == "vector":
        T_vec = np.einsum("kj,jl,kl->k", alpha_hat, alpha_prec, alpha_hat)
        T_vec = np.maximum(T_vec, 0.0)
        pvals = stats.chi2.sf(T_vec, df=J)

    elif test == "scalar":
        if w is None:
            raise ValueError("Scalar Stage 1 test requires w.")

        w = np.asarray(w, dtype=float).ravel()

        if len(w) != J:
            raise ValueError("w must have length J.")

        if abs(w.sum() - 1.0) > 1e-6:
            raise ValueError("For scalar Stage 1, w must satisfy sum(w)=1.")

        if np.max(np.abs(w)) > w_c + 1e-6:
            raise ValueError("For scalar Stage 1, w must satisfy ||w||_inf <= w_c.")

        var_wt = float(w @ alpha_cov @ w)

        if np.isfinite(var_wt) and var_wt > 1e-12:
            T_stats = (alpha_hat @ w) / np.sqrt(var_wt)
            pvals = 2.0 * stats.norm.sf(np.abs(T_stats))
        else:
            pvals = np.ones(K)

    else:
        raise ValueError("test must be one of: 'vector', 'scalar'.")

    pvals = np.asarray(pvals, dtype=float)
    pvals = np.where(np.isfinite(pvals), pvals, 1.0)
    pvals = np.clip(pvals, 0.0, 1.0)

    return alpha_hat, pvals, (sa2, sb2, su2, rho), alpha_cov

def stage1_screen_indices(pvals_alpha, q=0.05, method="bh",
                          max_screen=None, alpha_bonf=None):
    """
    Build the Stage 1 working family from vector alpha p-values.

    Parameters
    ----------
    pvals_alpha : array, shape (K,)
        Stage 1 vector alpha p-values.
    q : float
        BH FDR level when method="bh".
    method : {"bh", "bh_top", "bonferroni"}
        Stage 1 screening rule.
    max_screen : int or None
        Optional top-m cap after initial screening. Use only for method="bh_top"
        or exploratory sensitivity.
    alpha_bonf : float or None
        Familywise alpha for Bonferroni. If None, uses q.

    Returns
    -------
    si_work : array
        Final Stage 1 working indices.
    si_all : array
        All indices passing the initial Stage 1 rule before top-m truncation.
    meta : dict
        Screening metadata.
    """
    pvals_alpha = np.asarray(pvals_alpha, dtype=float)
    K = len(pvals_alpha)

    method = str(method).lower()

    if method == "bh":
        si_all = np.where(bh(pvals_alpha, q))[0]
        si_work = si_all.copy()
        rule = f"Stage 1 BH q={q}"

    elif method == "bh_top":
        si_all = np.where(bh(pvals_alpha, q))[0]

        if max_screen is not None and len(si_all) > max_screen:
            si_work = si_all[np.argsort(pvals_alpha[si_all])[:max_screen]]
        else:
            si_work = si_all.copy()

        rule = f"Stage 1 BH q={q}, then top {max_screen}"

    elif method == "bonferroni":
        alpha = q if alpha_bonf is None else alpha_bonf
        threshold = alpha / K

        si_all = np.where(pvals_alpha <= threshold)[0]
        si_work = si_all.copy()

        # Optional safety cap, usually not needed for Bonferroni.
        if max_screen is not None and len(si_work) > max_screen:
            si_work = si_work[np.argsort(pvals_alpha[si_work])[:max_screen]]
            rule = (
                f"Stage 1 Bonferroni alpha={alpha} over K={K} "
                f"(threshold={threshold:.3g}), then top {max_screen}"
            )
        else:
            rule = (
                f"Stage 1 Bonferroni alpha={alpha} over K={K} "
                f"(threshold={threshold:.3g})"
            )

    else:
        raise ValueError("method must be one of: 'bh', 'bh_top', 'bonferroni'.")

    meta = {
        "stage1_screen_method": method,
        "stage1_screen_rule": rule,
        "stage1_screen_q": float(q),
        "stage1_screen_alpha_bonf": None if alpha_bonf is None else float(alpha_bonf),
        "stage1_screen_max_screen": None if max_screen is None else int(max_screen),
        "stage1_screen_K": int(K),
        "n_stage1_screen_all": int(len(si_all)),
        "n_stage1_screen": int(len(si_work)),
    }

    return si_work.astype(int), si_all.astype(int), meta


def iu_ie_test_weighted(alpha_hat, H_inv, w_hat, pvals_beta,
                        sel_idx, si_broad, q=0.10):
    """
    IU IE test with weighted alpha-side inference.

    Screening can be vector-based, but the final mediation test uses
    the weighted alpha null aligned with the estimated longitudinal weight:
        H0: w_hat^T alpha_k = 0  OR  beta_k = 0

    p_k^med = max(p_k^(alpha, w_hat), p_k^beta)

    BH is applied over the Stage 1 screened family si_broad.
    """
    sel_idx = np.asarray(sel_idx)
    si_broad = np.asarray(si_broad)

    if len(sel_idx) == 0:
        return np.array([], dtype=int), np.array([]), np.array([])

    var_wt = float(w_hat @ H_inv @ w_hat)
    if var_wt > 0:
        t_alpha = (alpha_hat @ w_hat) / np.sqrt(var_wt)
        pvals_alpha = 2.0 * stats.norm.sf(np.abs(t_alpha))
    else:
        pvals_alpha = np.ones(alpha_hat.shape[0])

    pvals_med = np.ones(len(sel_idx))
    for i, k in enumerate(sel_idx):
        pvals_med[i] = max(float(pvals_alpha[k]), float(pvals_beta[k]))

    pvals_broad = np.ones(len(si_broad))
    broad_pos = {k: i for i, k in enumerate(si_broad)}
    for i, k in enumerate(sel_idx):
        if k in broad_pos:
            pvals_broad[broad_pos[k]] = pvals_med[i]

    rej = base.bh(pvals_broad, q)
    ie_idx = si_broad[rej]
    return ie_idx, pvals_med, pvals_alpha



def _save_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)
    os.replace(temporary, path)


def _replicate_dataset(args, dgp, seed, rng):
    root = getattr(args, "dataset_dir", None)
    if root is None:
        return (*base.generate_replicate(args, dgp, rng), None)
    folder = Path(root) / f"seed_{seed}"
    marker = folder / "dataset_complete.json"
    expected = dict(seed=int(seed), n=int(args.n), K=int(args.K),
                    J=int(args.J), y_type=args.y_type,
                    dgp_seed=int(args.dgp_seed))
    if marker.exists():
        with marker.open() as handle:
            recorded = json.load(handle)
        if any(recorded.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Saved dataset metadata differs: {marker}")
        X, C, M, Y = (np.load(folder / f"{name}.npy", allow_pickle=False)
                      for name in ("X", "C", "M", "Y"))
        if X.shape != (args.n,) or C.shape != (args.n,) or M.shape != (args.n, args.K, args.J) or Y.shape != (args.n,):
            raise ValueError(f"Saved dataset dimensions differ: {folder}")
        rng.bit_generator.state = recorded["rng_state_after_generation"]
    else:
        X, C, M, Y = base.generate_replicate(args, dgp, rng)
        for name, values in (("X", X), ("C", C), ("M", M), ("Y", Y)):
            _save_npy(folder / f"{name}.npy", values)
        temporary = marker.with_name(marker.name + ".tmp")
        with temporary.open("w") as handle:
            json.dump({**expected, "rng_state_after_generation": rng.bit_generator.state},
                      handle, sort_keys=True)
        os.replace(temporary, marker)
    return X, C, M, Y, folder


def _raw_pvalues(values, selected, K):
    result = np.full(K, np.nan)
    selected = np.asarray(selected, dtype=int)
    if selected.size:
        result[selected] = np.asarray(values)[selected]
    return result


def run_one_replicate(task):
    args, dgp, seed = task
    if args.perm_B <= 0:
        raise ValueError("Final simulation method requires perm_B > 0")
    rng = np.random.default_rng(seed)

    X, C, M, Y, saved_folder = _replicate_dataset(args, dgp, seed, rng)

    A_true  = dgp["A_true_eff"]
    A_alpha = dgp["A_alpha"]
    w_dgp   = dgp["w_dgp"]

    # ------------------------------------------------------------
    # Step 1: Stage 1 vector screening (w-free), then working family
    # ------------------------------------------------------------
    alpha_hat, pa_stage1, theta, H_inv = stage1(
        M, X, C, args.J, args.n_pilot, rng,
        test="vector", w_c=args.w_c,
    )

    si_broad, si_all, screen_meta = stage1_screen_indices(
        pvals_alpha=pa_stage1,
        q=args.q,
        method=args.stage1_method,
        max_screen=args.stage1_max_screen,
        alpha_bonf=args.stage1_alpha_bonf,
    )

    tp1  = len(np.intersect1d(si_broad, A_alpha))
    tpr1 = tp1 / max(len(A_alpha), 1)
    fdr1 = (len(si_broad) - tp1) / max(len(si_broad), 1)

    # ------------------------------------------------------------
    # Step 2: BCD adaptive weight estimation
    # ------------------------------------------------------------
    if args.y_type == "binary":
        _, w_hat, hist, w_err_init = bcd_loop_binary(
            Y, X, C, M, alpha_hat, si_broad,
            q=args.q, seed=int(seed), n_folds=args.cv,
            max_iter=args.bcd_iters, tol=args.bcd_tol,
            w_true=w_dgp,
            logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
            logit_c_num=args.logit_c_num,
        )
    else:
        _, w_hat, hist, w_err_init = bcd_loop(
            Y, X, C, M, alpha_hat, si_broad,
            q=args.q, seed=int(seed), n_folds=args.cv,
            max_iter=args.bcd_iters, tol=args.bcd_tol,
            w_true=w_dgp,
        )

    if (not np.all(np.isfinite(w_hat))
            or np.min(w_hat) < WEIGHT_FLOOR - 1e-9
            or abs(np.sum(w_hat) - 1.0) > 1e-9):
        raise RuntimeError(f"BCD returned infeasible weights: {w_hat}")

    # ============================================================
    #  ADAPTIVE-WEIGHT ARM
    # ============================================================
    G = M @ w_hat

    # Step 3: Stage 2 lasso candidate selection
    beta_refit, pvals_beta_refit, lasso_cand = stage2(
        Y, X, C, G, np.array(si_broad),
        q=args.q, y_type=args.y_type, seed=int(seed) + 9999,
        logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
    )

    # Step 4: Adjusted mediator-residual beta p-values. No beta-BH filter.
    sel = np.asarray(lasso_cand, dtype=int)
    if len(sel) > 0:
        beta_perm, pvals_beta_perm, stat_perm = perm_pvals_fixedsel(
            Y=Y, X=X, C=C, G=G, sel_idx=np.array(lasso_cand),
            B=args.perm_B, seed=int(seed) + 2024,
            stat="lr" if args.y_type == "binary" else "t",
            y_type=args.y_type,
        )
    else:
        pvals_beta_perm = np.ones(G.shape[1])
        beta_perm = np.zeros(G.shape[1])
        stat_perm = np.zeros(G.shape[1])

    tpr2, fdr2 = base.metrics(sel, A_true)

    # Step 5a: scalar weighted-alpha IU, kept only as a diagnostic comparator.
    ie_idx_sca, pvals_med_sca, pvals_alpha_sca = iu_ie_test_weighted(
        alpha_hat=alpha_hat, H_inv=H_inv, w_hat=w_hat,
        pvals_beta=pvals_beta_perm,
        sel_idx=np.array(sel), si_broad=si_broad, q=args.q,
    )
    tpr_ie_sca, fdr_ie_sca = base.metrics(ie_idx_sca, A_true)

    # Step 5b: final method, vector-alpha IU pmax test.
    ie_idx, pvals_med = iu_ie_test_vec(
        alpha_hat=alpha_hat, pvals_beta=pvals_beta_perm,
        pa_vec=pa_stage1, sel_idx=np.array(sel),
        si_broad=si_broad, q=args.q,
    )
    tpr_ie, fdr_ie = base.metrics(ie_idx, A_true)

    # Compatibility aliases for older scripts that read ie_*_v columns.
    ie_idx_v = ie_idx
    pvals_med_v = pvals_med
    tpr_ie_v, fdr_ie_v = tpr_ie, fdr_ie

    # ============================================================
    #  MEAN-WEIGHT ARM  (everything identical except the weight)
    #  Uses the SAME si_broad and the w-free vector IU test so the
    #  only difference vs the adaptive arm is uniform w instead of w_hat.
    # ============================================================
    w_mean = base.build_weight(args.J, "mean")
    G_mean = M @ w_mean

    beta_refit_mean, pvals_beta_refit_mean, lasso_cand_mean = stage2(
        Y, X, C, G_mean, np.array(si_broad),
        q=args.q, y_type=args.y_type, seed=int(seed) + 9999,
        logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
    )

    sel_mean = np.asarray(lasso_cand_mean, dtype=int)
    if len(sel_mean) > 0:
        beta_perm_mean, pvals_beta_perm_mean, stat_perm_mean = perm_pvals_fixedsel(
            Y=Y, X=X, C=C, G=G_mean, sel_idx=np.array(lasso_cand_mean),
            B=args.perm_B, seed=int(seed) + 2024,
            stat="lr" if args.y_type == "binary" else "t",
            y_type=args.y_type,
        )
    else:
        pvals_beta_perm_mean = np.ones(G_mean.shape[1])
        beta_perm_mean = np.zeros(G_mean.shape[1])
        stat_perm_mean = np.zeros(G_mean.shape[1])

    tpr2_mean, fdr2_mean = base.metrics(sel_mean, A_true)

    ie_idx_mean, pvals_med_mean = iu_ie_test_vec(
        alpha_hat=alpha_hat, pvals_beta=pvals_beta_perm_mean,
        pa_vec=pa_stage1, sel_idx=np.array(sel_mean),
        si_broad=si_broad, q=args.q,
    )
    tpr_ie_mean, fdr_ie_mean = base.metrics(ie_idx_mean, A_true)

    if saved_folder is not None:
        K = args.K
        alpha_var_weighted = float(w_hat @ H_inv @ w_hat)
        alpha_weighted_raw = (
            2.0 * stats.norm.sf(np.abs(alpha_hat @ w_hat) / np.sqrt(alpha_var_weighted))
            if alpha_var_weighted > 0 else np.ones(K)
        )
        raw_arrays = {
            "stage1_alpha_vector_p_raw": pa_stage1,
            "stage1_alpha_weighted_p_raw": alpha_weighted_raw,
            "stage2_beta_refit_p_raw": _raw_pvalues(pvals_beta_refit, sel, K),
            "stage2_beta_permutation_p_raw": _raw_pvalues(pvals_beta_perm, sel, K),
            "stage2_joint_p_raw": _raw_pvalues(np.maximum(pa_stage1, pvals_beta_perm), sel, K),
            "stage2_joint_scalar_p_raw": _raw_pvalues(np.maximum(alpha_weighted_raw, pvals_beta_perm), sel, K),
            "stage2_beta_refit_mean_p_raw": _raw_pvalues(pvals_beta_refit_mean, sel_mean, K),
            "stage2_beta_permutation_mean_p_raw": _raw_pvalues(pvals_beta_perm_mean, sel_mean, K),
            "stage2_joint_mean_p_raw": _raw_pvalues(np.maximum(pa_stage1, pvals_beta_perm_mean), sel_mean, K),
            "stage1_alpha_hat": alpha_hat,
            "stage1_alpha_cov": H_inv,
            "stage1_theta": theta,
            "stage1_screen_indices": si_broad,
            "stage2_lasso_indices": sel,
            "stage2_ie_indices": ie_idx,
            "stage2_lasso_mean_indices": sel_mean,
            "stage2_ie_mean_indices": ie_idx_mean,
            "stage2_beta_refit": beta_refit,
            "stage2_beta_permutation": beta_perm,
            "stage2_beta_permutation_stat": stat_perm,
            "stage2_beta_refit_mean": beta_refit_mean,
            "stage2_beta_permutation_mean": beta_perm_mean,
            "stage2_beta_permutation_mean_stat": stat_perm_mean,
            "weight_adaptive": w_hat,
            "weight_mean": w_mean,
        }
        for name, values in raw_arrays.items():
            _save_npy(saved_folder / f"{name}.npy", values)
        marker = saved_folder / "inference_complete.json"
        temporary = marker.with_name(marker.name + ".tmp")
        with temporary.open("w") as handle:
            json.dump({"seed": int(seed), "perm_B": int(args.perm_B),
                       "raw_p_unselected": "NaN", "index_base": 0},
                      handle, sort_keys=True)
        os.replace(temporary, marker)

    # ------------------------------------------------------------
    # Weight recovery summary
    # ------------------------------------------------------------
    w_err_traj  = [h[2] for h in hist if h[2] is not None]
    w_err_final = w_err_traj[-1] if w_err_traj else None
    w_improved = (
        w_err_final < w_err_init
        if (w_err_final is not None and w_err_init is not None)
        else None
    )

    result = dict(
        s1_tpr=tpr1, s1_fdr=fdr1, s1_n=len(si_broad), s1_n_all=len(si_all),

        # ---- adaptive arm ----
        s2_tpr=tpr2, s2_fdr=fdr2, s2_n=len(sel),
        ie_tpr=tpr_ie, ie_fdr=fdr_ie, ie_n=len(ie_idx),
        ie_tpr_v=tpr_ie_v, ie_fdr_v=fdr_ie_v, ie_n_v=len(ie_idx_v),
        ie_sca_tpr=tpr_ie_sca, ie_sca_fdr=fdr_ie_sca, ie_sca_n=len(ie_idx_sca),

        # ---- mean-weight arm (direct comparator) ----
        mean_s2_tpr=tpr2_mean, mean_s2_fdr=fdr2_mean, mean_s2_n=len(sel_mean),
        mean_ie_tpr_v=tpr_ie_mean, mean_ie_fdr_v=fdr_ie_mean,
        mean_ie_n_v=len(ie_idx_mean),

        # ---- per-rep adaptive-minus-mean deltas ----
        d_s2_tpr=tpr2 - tpr2_mean,
        d_s2_fdr=fdr2 - fdr2_mean,
        d_ie_tpr_v=tpr_ie_v - tpr_ie_mean,
        d_ie_fdr_v=fdr_ie_v - fdr_ie_mean,

        # ---- compatibility aliases for sensitivity summary columns ----
        # The selected Stage 2 set is exactly the lasso candidate set.
        # Keep these aliases populated for the summary and plotting code.
        lasso_tpr=tpr2, lasso_fdr=fdr2, lasso_n=len(sel),
        s2_lasso_tpr=tpr2, s2_lasso_fdr=fdr2, s2_lasso_n=len(sel),
        ie_lasso_tpr=tpr_ie, ie_lasso_fdr=fdr_ie, ie_lasso_n=len(ie_idx),
        ie_v_lasso_tpr=tpr_ie_v, ie_v_lasso_fdr=fdr_ie_v, ie_v_lasso_n=len(ie_idx_v),

        # The older screen-wide BH family is not computed in this revised run.
        # These explicit NaNs make that intentional instead of silently missing.
        s2_screen_tpr=np.nan, s2_screen_fdr=np.nan, s2_screen_n=np.nan,
        ie_screen_tpr=np.nan, ie_screen_fdr=np.nan, ie_screen_n=np.nan,
        ie_v_screen_tpr=np.nan, ie_v_screen_fdr=np.nan, ie_v_screen_n=np.nan,

        theta_sa2=theta[0], theta_sb2=theta[1],
        theta_su2=theta[2], theta_rho=theta[3],

        w_corr=w_similarity(w_hat, w_dgp),
        w_l1=float(np.abs(w_hat - w_dgp).sum()),
        w_mse=float(np.mean((w_hat - w_dgp) ** 2)),
        w_sum=float(np.sum(w_hat)),
        w_min=float(np.min(w_hat)),
        w_maxabs=float(np.max(np.abs(w_hat))),
        w_eps=WEIGHT_FLOOR,
        w_c=float(args.w_c),
        w_hat="[" + ", ".join(f"{x:.3f}" for x in w_hat) + "]",

        n_bcd=len(hist),
        last_delta=hist[-1][1] if hist else 0.0,
        w_err_init=w_err_init, w_err_final=w_err_final,
        w_improved=int(w_improved) if w_improved is not None else 0,
        w_err_traj=str([f"{e:.3f}" for e in w_err_traj]),
    )

    result.update(screen_meta)
    return result

def run_simulation(args):
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dgp = base.setup_dgp(args, rng)
    print("=" * 60)
    print("LongHDM Adaptive-w (BCD)")
    print("=" * 60)
    print(f"n={args.n}, J={args.J}, K={args.K}, R={args.R}")
    print(f"dgp_weight={args.dgp_weight}")
    print(f"bcd_iters={args.bcd_iters}, weight_ridge=none")
    print(f"true w={np.array2string(dgp['w_dgp'], precision=3)}")
    print(f"A_true={len(dgp['A_true'])}, "
          f"A_true_eff={len(dgp['A_true_eff'])}, "
          f"A_alpha={len(dgp['A_alpha'])}")
    print(
        "Pipeline: theta-GLS vector Stage 1 + Bonferroni -> "
        "BCD(w) -> Stage 2 Lasso candidates (raw beta p-values) -> vector IU pmax"
    )
    print("=" * 60)
    seeds = rng.integers(0, 2**31, size=args.R)
    tasks = [(args, dgp, int(s)) for s in seeds]
    all_results = []
    t0 = time.time()

    def print_rep(r, res, elapsed):
        eta = elapsed / r * (args.R - r)
        # adaptive-minus-mean TPR delta on the IE-vec arm (None-safe)
        d = res.get("d_ie_tpr_v", None)
        d_str = f"{d:+.3f}" if d is not None else "  n/a"
        print(
            f"w_hat={res['w_hat']} "
            f"Rep {r:>3}/{args.R} "
            f"| S1 TPR={res['s1_tpr']:.3f} FDR={res['s1_fdr']:.3f} n={res['s1_n']:>3} "
            f"| S2 TPR={res['s2_tpr']:.3f} FDR={res['s2_fdr']:.3f} n={res['s2_n']:>3} "
            f"| IE TPR={res['ie_tpr']:.3f} FDR={res['ie_fdr']:.3f} n={res['ie_n']:>3} "
            f"| adaptive-mean(IEv TPR)={d_str} "
            f"| sim={res['w_corr']:+.3f} "
            f"err={res['w_err_init']:.3f}->{res['w_err_final']:.3f}"
            f"({'↓' if res['w_improved'] else '↑'}) "
            f"| iter={res['n_bcd']} delta={res['last_delta']:.2e} "
            f"| {elapsed:.0f}s ETA={eta:.0f}s",
            flush=True,
        )

    if args.n_cores > 1:
        with Pool(args.n_cores) as pool:
            for r, res in enumerate(
                pool.imap(run_one_replicate, tasks), start=1
            ):
                all_results.append(res)
                print_rep(r, res, time.time() - t0)
    else:
        for r, task in enumerate(tasks, start=1):
            res = run_one_replicate(task)
            all_results.append(res)
            print_rep(r, res, time.time() - t0)

    df = pd.DataFrame(all_results)

    def _m(col):
        return df[col].mean() if col in df.columns else float("nan")

    summary = (
        f"{'Method':<20} {'TPR':>8} {'FDR':>8} {'n':>8}\n"
        f"{'-'*48}\n"
        f"{'Stage 1 GLS+BF':<20} {_m('s1_tpr'):>8.3f} "
        f"{_m('s1_fdr'):>8.3f} {_m('s1_n'):>8.1f}\n"
        f"{'Stage 2 (adaptive)':<20} {_m('s2_tpr'):>8.3f} "
        f"{_m('s2_fdr'):>8.3f} {_m('s2_n'):>8.1f}\n"
        f"{'Stage 2 (mean w)':<20} {_m('mean_s2_tpr'):>8.3f} "
        f"{_m('mean_s2_fdr'):>8.3f} {_m('mean_s2_n'):>8.1f}\n"
        f"{'IE pmax (adaptive)':<20} {_m('ie_tpr'):>8.3f} "
        f"{_m('ie_fdr'):>8.3f} {_m('ie_n'):>8.1f}\n"
        f"{'IE vec (mean w)':<20} {_m('mean_ie_tpr_v'):>8.3f} "
        f"{_m('mean_ie_fdr_v'):>8.3f} {_m('mean_ie_n_v'):>8.1f}\n"
        f"{'IE sca diagnostic':<20} {_m('ie_sca_tpr'):>8.3f} "
        f"{_m('ie_sca_fdr'):>8.3f} {_m('ie_sca_n'):>8.1f}\n"
        f"\nAdaptive vs mean weight (per-rep deltas, adaptive - mean):\n"
        f"  Stage 2  : TPR {_m('d_s2_tpr'):+.3f}   FDR {_m('d_s2_fdr'):+.3f}\n"
        f"  IE vec   : TPR {_m('d_ie_tpr_v'):+.3f}   FDR {_m('d_ie_fdr_v'):+.3f}\n"
        f"  (positive TPR delta = adaptive weight helps detection)\n"
        f"\nWeight recovery:\n"
        f"  mean sim(w_hat, w_true): {_m('w_corr'):.3f}\n"
        f"  mean L1(w_hat - w_true): {_m('w_l1'):.3f}\n"
        f"  mean MSE(w_hat, w_true): {_m('w_mse'):.4f}\n"
        f"  mean w_err_init:         {_m('w_err_init'):.3f}\n"
        f"  mean w_err_final:        {_m('w_err_final'):.3f}\n"
        f"  loop improved w (%):     {_m('w_improved')*100:.1f}%\n"
        f"  mean BCD iterations:     {_m('n_bcd'):.2f}\n"
        f"\nTheta recovery:\n"
        f"  sa2: {_m('theta_sa2'):.3f} (true={args.sigma_a**2:.3f})\n"
        f"  sb2: {_m('theta_sb2'):.3f} (true={args.sigma_b**2:.3f})\n"
        f"  su2: {_m('theta_su2'):.3f} (true={args.sigma_u**2:.3f})\n"
        f"  rho: {_m('theta_rho'):.3f} (true={args.rho:.3f})\n"
    )

    # Per-condition adaptive-vs-mean table, if a 'label' column is present.
    if "label" in df.columns and "d_ie_tpr_v" in df.columns:
        per = (
            df.groupby("label")[
                ["s2_tpr", "mean_s2_tpr", "d_s2_tpr",
                 "ie_tpr_v", "mean_ie_tpr_v", "d_ie_tpr_v",
                 "ie_fdr_v", "mean_ie_fdr_v"]
            ]
            .mean()
            .round(3)
        )
        summary += "\nPer-condition adaptive vs mean (IE vec):\n"
        summary += per.to_string() + "\n"

    print(summary)

    csv_path = os.path.join(args.outdir, "adaptive_w_results.csv")
    txt_path = os.path.join(args.outdir, "adaptive_w_summary.txt")
    df.to_csv(csv_path, index=False)
    with open(txt_path, "w") as f:
        f.write(summary)
    print(f"Saved: {csv_path}")
    print(f"Saved: {txt_path}")
    return df, summary

def main():
    args = parse_args()
    run_simulation(args)


if __name__ == "__main__":
    main()
