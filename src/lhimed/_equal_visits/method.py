"""Selected estimator functions from the original simulation code."""

import numpy as np
import statsmodels.api as sm
from scipy import linalg, stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from . import covariance as base
from .logistic import logistic_l1_cv_mediators_only

WEIGHT_FLOOR = 0.025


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


def iu_ie_test_vec(alpha_hat, pvals_beta, pa_vec,
                   sel_idx, si_broad, q=0.05):
    """
    IU IE test: p_k^med = max(p_k^alpha_vec, p_k^beta)
    BH over the selected IE candidate family.

    p_k^alpha_vec: Stage 1 vector p-value, w-free, reused at no cost.
    p_k^beta:      Post-selection beta p-value on the Stage 2 BH family.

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
