"""COVID GSE212041 full-case method: GLS screen, adaptive weights, binary IE test.

Source: real_data/covid/realdata_GSE212041_COVID_FINAL.py in the
LHiMed_final_20261212 archive. Only the executed binary method path is kept.
"""
import numpy as np
from scipy import linalg, stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegressionCV
import statsmodels.api as sm

from .partial_penalty_logistic import logistic_l1_cv_mediators_only
from .mediator_residual_permutation import perm_pvals_fixedsel

def logistic_nll(y, eta):
    p = expit(eta)
    eps = 1e-12
    return -float(np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))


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


def floor_and_rescale(u, eps=0.025):
 
    u = np.asarray(u, dtype=float).copy()

    # Only negative entries are lifted to eps.
    u[u < 0] = eps

    s = float(u.sum())
    if s <= 1e-12:
        return np.ones(len(u), dtype=float) / len(u)

    return u / s


def _as_confounder_matrix(C, n):
    C = np.asarray(C)
    if C.ndim == 1:
        return C.astype(float).reshape(n, 1)
    return C.astype(float)


def weighted_summary_unequal(M, Ji_star, w):
    """
    G[i,k] = sum_{j=0}^{Ji_star[i]-1} w[j] * M[i,k,j]
    No per-subject renormalization.
    Consistent with global sum=1 constraint on w.
    """
    M       = np.asarray(M,       dtype=float)
    Ji_star = np.asarray(Ji_star, dtype=int)
    w       = np.asarray(w,       dtype=float)
 
    n, K, J_max = M.shape
    G = np.zeros((n, K), dtype=float)
    for i in range(n):
        Ji      = int(Ji_star[i])
        G[i, :] = M[i, :, :Ji] @ w[:Ji]   # no division
    return G


def update_w_bcd_unequal_binary(
    Y, M, Ji_star, screen_idx, beta_hat, base_eta,
    w_prev, eps=0.025, debug=False
):
    """
    Binary/logistic BCD w-update for unequal visit counts.

    Objective:
        minimize logistic_nll(Y, base_eta + S @ w)

    Constraint:
        w_j >= eps, sum_j w_j = 1.

    Positive simplex version.
    """

    Y = np.asarray(Y, dtype=float).ravel()
    M = np.asarray(M, dtype=float)
    Ji_star = np.asarray(Ji_star, dtype=int)
    screen_idx = np.asarray(screen_idx, dtype=int)

    beta_sel = beta_hat[screen_idx]
    n, _, J_max = M.shape

    # Safe previous iterate on the lower-bounded simplex
    w0 = floor_and_rescale(w_prev, eps=eps)

    if np.sum(np.abs(beta_sel) > 1e-10) < 1:
        return w0

    # S[:, j] is the visit-j contribution to the logistic linear predictor.
    # Missing visits contribute 0.
    S = np.zeros((n, J_max), dtype=float)

    for j in range(J_max):
        mask = Ji_star >= (j + 1)
        if np.any(mask):
            S[mask, j] = M[mask, :, j][:, screen_idx] @ beta_sel

    def obj(w):
        eta = base_eta + S @ w
        return (
            logistic_nll(Y, eta)
        )

    def grad(w):
        eta = base_eta + S @ w
        p = 1.0 / (1.0 + np.exp(-eta))
        return S.T @ (p - Y)

    cons = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1.0,
        "jac": lambda w: np.ones_like(w),
    }

    bounds = [(eps, 1.0)] * J_max

    if debug:
        print(
            f"    W_LOGIT prev_obj={obj(w0):.6f} "
            f"sum={w0.sum():.6f} min={w0.min():.4f} max={w0.max():.4f}",
            flush=True,
        )

    try:
        opt = minimize(
            obj,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=[cons],
            options={"maxiter": 500, "ftol": 1e-10, "disp": False},
        )
    except Exception as e:
        if debug:
            print(f"    W_LOGIT exception: {repr(e)}", flush=True)
        return w0

    if not opt.success:
        if debug:
            print(f"    W_LOGIT failed: {opt.message}", flush=True)
        return w0

    w_new = floor_and_rescale(opt.x, eps=eps)

    if debug:
        print(
            f"    W_LOGIT new_obj={obj(w_new):.6f} "
            f"sum={w_new.sum():.6f} min={w_new.min():.4f} max={w_new.max():.4f}",
            flush=True,
        )

    return w_new


def bcd_loop_unequal_binary(
    Y, X, C, M, Ji_star, screen_idx,
    seed=0, n_folds=5, max_iter=20,
    tol=1e-4,
    logit_c_min=-1.0, logit_c_max=2.0, logit_c_num=10
):
    """
    BCD for unequal visit counts, binary outcome.

    Beta step:
        logistic LASSO on G(w), with intercept, X, and C unpenalized.

    W step:
        logistic likelihood update with beta fixed.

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
    n_c = Cmat.shape[1]

    w_eps = 0.025

    # Random initialization once, then BCD updates from previous iterate.
    w = make_w_init(J_max, eps=w_eps, seed=seed, mode="uniform")
    w = floor_and_rescale(w, eps=w_eps)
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
    Cs = np.logspace(logit_c_min, logit_c_max, logit_c_num)

    print(f"BCD_DIAG stage1_screen_size: {len(screen_idx)}", flush=True)

    prev_loss = np.inf
    best_loss = np.inf
    best_beta_hat = None
    best_w = None
    beta_hat = np.zeros(K)

    for it in range(max_iter):
        print(f"  BCD iter {it+1}/{max_iter} ...", flush=True)

        # ── beta step: logistic LASSO ─────────────────────────
        G = weighted_summary_unequal(M[:, screen_idx, :], Ji_star, w)

        g_mean = G.mean(axis=0)
        g_std  = G.std(axis=0, ddof=0)
        g_std[g_std < 1e-8] = 1.0
        Gz = (G - g_mean) / g_std

        Z = np.column_stack([np.ones(n), X, Cmat])

        try:
            nuisance, beta_z, bcd_c = logistic_l1_cv_mediators_only(
                Y.astype(int), Z, Gz, Cs, cv=cv,
            )
            beta_orig = beta_z / g_std

            beta_hat             = np.zeros(K)
            beta_hat[screen_idx] = beta_orig

            # base_eta excludes mediator contribution on original G scale.
            base_eta = (
                Z @ nuisance
                - np.sum(beta_z * g_mean / g_std)
            )
            print(f"    BCD mediator-only logistic L1 C={bcd_c:.6g}", flush=True)

        except Exception as e:
            print(f"  BCD beta step failed: {repr(e)}", flush=True)
            break

        # ── w step: constrained logistic likelihood update ─────
        w = update_w_bcd_unequal_binary(
            Y=Y,
            M=M,
            Ji_star=Ji_star,
            screen_idx=screen_idx,
            beta_hat=beta_hat,
            base_eta=base_eta,
            w_prev=w_prev,
            eps=w_eps,
            debug=False,
        )

        # ── convergence diagnostics ────────────────────────────
        G_new   = weighted_summary_unequal(M[:, screen_idx, :], Ji_star, w)
        eta_new = base_eta + G_new @ beta_hat[screen_idx]

        loss = logistic_nll(Y, eta_new) / n
        delta_w = float(np.linalg.norm(w - w_prev))

        if np.isfinite(prev_loss):
            delta_loss = abs(prev_loss - loss)
        else:
            delta_loss = np.nan

        effective_visits = float(1.0 / np.sum(w ** 2))
        max_w = float(np.max(w))
        dominant_visit = int(np.argmax(w) + 1)
        early_weight = float(np.sum(w[:min(3, J_max)]))
        late_weight = float(np.sum(w[min(3, J_max):]))

        n_nonzero_beta = int(np.sum(np.abs(beta_hat[screen_idx]) > 1e-10))

        if np.isfinite(loss) and loss < best_loss:
            best_loss = loss
            best_beta_hat = beta_hat.copy()
            best_w = w.copy()

        history.append({
            "iter":           it + 1,
            "delta_w":        delta_w,
            "delta_loss":     delta_loss,
            "loss_logit":     loss,
            "n_nonzero_beta": n_nonzero_beta,
            "w_sum":          float(w.sum()),
            "w_min":          float(w.min()),
            "w_max":          max_w,
            "dominant_visit": dominant_visit,
            "effective_visits": effective_visits,
            "early_weight":   early_weight,
            "late_weight":    late_weight,
        })

        print(
            f"    loss_logit={loss:.6f}  delta_w={delta_w:.2e}  "
            f"delta_loss={delta_loss:.2e}  "
            f"nnz_beta={n_nonzero_beta}  "
            f"w_sum={w.sum():.6f}  w_min={w.min():.4f}  "
            f"w_max={max_w:.4f}  effJ={effective_visits:.2f}  "
            f"dom_visit={dominant_visit}  "
            f"early={early_weight:.3f} late={late_weight:.3f}  "
            f"w={np.array2string(w, precision=3, suppress_small=True)}",
            flush=True,
        )

        w_prev = w.copy()
        prev_loss = loss

        if (
            it > 0
            and delta_w < tol
            and np.isfinite(delta_loss)
            and delta_loss < tol
        ):
            print(f"  Converged at iter {it+1}", flush=True)
            break

    if best_beta_hat is not None and best_w is not None:
        return best_beta_hat, best_w, history, None

    return beta_hat, w, history, None


def ar1_cov(J, rho):
    idx = np.arange(J)
    return rho ** np.abs(idx[:, None] - idx[None, :])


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


def _stage2_binary(Y, X, C, G, screen_idx, q, seed, n_folds,
                   logit_c_min, logit_c_max, logit_c_num, max_refit):
    K = G.shape[1]
    n = len(Y)
    beta_hat = np.zeros(K)
    pvals_beta = np.ones(K)
    Cmat = _as_confounder_matrix(C, len(Y))
    n_c = Cmat.shape[1]
    Gs = G[:, screen_idx]

    # Standardize screened mediators
    g_mean = Gs.mean(axis=0)
    g_std = Gs.std(axis=0, ddof=0)
    g_std[g_std < 1e-8] = 1.0
    Gz = (Gs - g_mean) / g_std

    # Penalized logistic model includes both X and C
    D_sel = np.column_stack([X, Cmat, Gz])
    Cs = np.logspace(logit_c_min, logit_c_max, logit_c_num)
    cv = max(2, min(n_folds, n - 1))
    try:
        clf = LogisticRegressionCV(
    Cs=Cs,
    solver="saga",
    penalty="l1",
    cv=cv,
    scoring="neg_log_loss",
    fit_intercept=True,
    max_iter=10000,
    random_state=seed,
    n_jobs=1,
)
        clf.fit(D_sel, Y.astype(int))
        coef_full = clf.coef_.ravel()

        # coef_full layout: X, confounders, mediators
        nonzero_local = np.where(np.abs(coef_full[1+n_c:]) > 1e-8)[0]
        if len(nonzero_local) > max_refit:
            med_coef = coef_full[1 + n_c:]
            order = np.argsort(np.abs(med_coef[nonzero_local]))[::-1]
            nonzero_local = nonzero_local[order[:max_refit]]

        print(
            "STAGE2_DIAG logistic_lasso_C:",
            np.asarray(clf.C_).ravel().tolist(),
            "n_lasso_nonzero_after_cap:",
            int(len(nonzero_local)),
            "max_refit:",
            int(max_refit),
            flush=True,
        )
    except Exception as e:
        print("STAGE2_DIAG logistic_lasso_failed:", repr(e), flush=True)
        return beta_hat, pvals_beta, np.array([], dtype=int), np.array([], dtype=int)

    if len(nonzero_local) == 0:
        return beta_hat, pvals_beta, np.array([], dtype=int), np.array([], dtype=int)

    sel_idx = screen_idx[nonzero_local]

    # Refit unpenalized logistic with X and C always included
    Gz_sel = Gz[:, nonzero_local]
    D_refit = sm.add_constant(np.column_stack([X, Cmat, Gz_sel]), has_constant="add")
    offset = 1 + 1 + n_c  # intercept + X + confounders
    
    try:
        fit = sm.Logit(Y, D_refit).fit(disp=False)
        params = fit.params
        pvals = fit.pvalues

        # params[0] intercept, params[1] X, params[2] C, params[3:] mediators
        for j, k in enumerate(sel_idx):
            beta_hat[k] = params[j + offset]
            pvals_beta[k] = pvals[j + offset]
    except Exception as e:
        print("STAGE2_DIAG logistic_refit_failed:", repr(e), flush=True)
        return beta_hat, pvals_beta, np.array([], dtype=int), np.array([], dtype=int)
    
    #New add-ons
    if len(sel_idx) == 0:
        return beta_hat, pvals_beta, np.array([], dtype=int), np.array([], dtype=int)
        
    p_sel = pvals_beta[sel_idx]   # length 14, all real p-values
    rej = bh(p_sel, q)            # BH over 14 meaningful candidates
    bh_idx = sel_idx[rej]
    
    #p_screen = pvals_beta[screen_idx]
    #rej = bh(p_screen, q)
    #bh_idx = screen_idx[rej]
    
    return beta_hat, pvals_beta, bh_idx, sel_idx


def iu_ie_test_vec(alpha_hat, pvals_beta, pa_vec, sel_idx, si_broad, q=0.05):
    sel_idx = np.asarray(sel_idx, dtype=int)
    if len(sel_idx) == 0:
        return np.array([], dtype=int), np.array([])

    pvals_med = np.ones(len(sel_idx))
    for i, k in enumerate(sel_idx):
        pvals_med[i] = max(float(pa_vec[k]), float(pvals_beta[k]))

    # Final IE BH uses raw component p-values:
    # raw vector-alpha p-value and raw beta p-value, not adjusted values.
    rej = bh(pvals_med, q)
    ie_idx = sel_idx[rej]
    return ie_idx, pvals_med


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

    alpha = 0.05
    threshold = alpha / K
    si_all = np.where(pvals_alpha <= threshold)[0]
    si_work = si_all.copy()
    rule = (f"Stage 1 Bonferroni alpha={alpha} over K={K} "
            f"(threshold={threshold:.3g})")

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
    # Same for continuous and binary outcomes because this screens X -> M.
    alpha_hat, pa_stage1, alpha_cov, theta_hat, stage1_meta = stage1_unequal_gls(
        M=M,
        X=X,
        C=Cmat,
        Ji_star=Ji_star,
        J_max=J_max,
        n_pilot=min(50, M.shape[1]),
        seed=int(args.seed),
        test="vector",
    )

    si_broad, si_broad_all, stage1_screen_meta = stage1_screen_indices(
        pvals_alpha=pa_stage1,
        q=args.q,
        method="bonferroni",
        max_screen=None,
        alpha_bonf=0.05,
    )

    # ── Step 2: BCD weight estimation ─────────────────────────
    # Only this step changes with y_type.
    # Continuous: Gaussian likelihood / squared-error BCD.
    # Binary: logistic likelihood BCD.
    
    _, w_hat, hist, _ = bcd_loop_unequal_binary(
            Y=Y,
            X=X,
            C=Cmat,
            M=M,
            Ji_star=Ji_star,
            screen_idx=si_broad,
            seed=int(args.seed),
            n_folds=args.cv,
            max_iter=args.bcd_iters,
            tol=args.bcd_tol,
            logit_c_min=args.logit_c_min,
            logit_c_max=args.logit_c_max,
            logit_c_num=args.logit_c_num,
        )
   
    print(f"w_hat: {w_hat}")
    print(f"min(w): {w_hat.min():.6f}")
    print(f"sum(w): {w_hat.sum():.6f}")

    # ── Step 3: Stage 2 beta selection/refit ──────────────────
    G = weighted_summary_unequal(M, Ji_star, w_hat)

    beta_hat_wald, pvals_beta_wald, sel_bh, lasso_cand = _stage2_binary(
        Y=Y,
        X=X,
        C=Cmat,
        G=G,
        screen_idx=np.array(si_broad),
        q=args.q,
        seed=int(args.seed) + 9999,
        n_folds=args.cv,
        logit_c_min=args.logit_c_min,
        logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
        max_refit=args.stage2_max_refit,
    )

    # ── Step 4: Beta inference ────────────────────────────────
    # Beta BH is diagnostic only. The joint test uses every lasso candidate.
    p_beta_q = np.ones(K)

    if len(lasso_cand) > 0 and args.perm_B > 0:
        beta_hat, pvals_beta, stat_obs = perm_pvals_fixedsel(
            Y=Y,
            X=X,
            C=Cmat,
            G=G,
            sel_idx=np.asarray(lasso_cand, dtype=int),
            B=args.perm_B,
            seed=int(args.seed) + 2024,
            stat=args.perm_stat,
            y_type=args.y_type,
        )
        beta_bh_idx = np.asarray(lasso_cand, dtype=int)
        p_beta_q[beta_bh_idx] = bh_qvalues(pvals_beta[beta_bh_idx])
    else:
        beta_hat   = beta_hat_wald
        pvals_beta = pvals_beta_wald
        stat_obs   = np.zeros(K)
        beta_bh_idx = np.asarray(lasso_cand, dtype=int)
        if len(beta_bh_idx) > 0:
            p_beta_q[beta_bh_idx] = bh_qvalues(pvals_beta[beta_bh_idx])

    stage2_selected = np.asarray(lasso_cand, dtype=int)

    # The logistic refit uses standardized G. Express beta on the original
    # G = M @ w scale before computing the indirect effect.
    G_sd = np.ones(K)
    if len(lasso_cand) > 0:
        G_sd[stage2_selected] = G[:, stage2_selected].std(axis=0, ddof=0)
        G_sd[G_sd < 1e-8] = 1.0
        beta_hat[stage2_selected] /= G_sd[stage2_selected]

    # ── Step 5: Final vector IU mediation test ────────────────
    ie_idx, pvals_med_selected = iu_ie_test_vec(
        alpha_hat=alpha_hat,
        pvals_beta=pvals_beta,
        pa_vec=pa_stage1,
        sel_idx=stage2_selected,
        si_broad=si_broad,
        q=args.q,
    )

    alpha_weighted = alpha_hat @ w_hat
    IE_hat         = alpha_weighted * beta_hat

    p_med = np.ones(K)
    p_med_q = np.ones(K)
    for k in stage2_selected:
        p_med[k] = max(float(pa_stage1[k]), float(pvals_beta[k]))
        p_med_q[k] = max(float(pa_stage1[k]), float(p_beta_q[k]))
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
        "p_beta_q":           p_beta_q,
        "beta_stat_obs":      stat_obs,
        "stage2_lasso_candidate": np.array(lasso_cand, dtype=int),
        "stage2_bh_diagnostic": np.array(sel_bh, dtype=int),
        "stage2_selected":    stage2_selected,
        "beta_tested":        np.asarray(lasso_cand, dtype=int),
        "n_stage1_screen_all": int(len(si_broad_all)),
        "n_stage1_screen":    int(len(si_broad)),
        "stage1_screen_rule": stage1_screen_meta["stage1_screen_rule"],

        "alpha_weighted":     alpha_weighted,
        "p_alpha_weighted":   pa_stage1,
        "p_alpha_IE_vec":     pa_stage1,
        "IE_hat":             IE_hat,
        "p_med":              p_med,
        "p_med_q":            p_med_q,
        "p_ie_q":             p_ie_q,
        "ie_selected":        ie_idx,

        "summary": {
            "dataset":              getattr(args, "dataset", "realdata"),
            "n":                    int(n),
            "K":                    int(K),
            "J_max":                int(J_max),
            "q":                    float(args.q),
            "y_type":               args.y_type,
            "n_stage1_screen_all":  int(len(si_broad_all)),
            "n_stage1_screen":      int(len(si_broad)),
            "stage1_screen_rule":   stage1_screen_meta["stage1_screen_rule"],
            "stage2_selection_used": True,
            "n_beta_tested":        int(len(lasso_cand)),
            "perm_B":               int(args.perm_B),
            "perm_stat":            args.perm_stat,
            "beta_bh_family":       "lasso",
            "ie_bh_family":         "stage2_lasso_candidates",
            "ie_selection_rule":     "BH_on_max_raw_alpha_beta_p_over_lasso_candidates",
            "n_beta_bh_family":     int(len(lasso_cand)),
            "n_ie_bh_family":       int(len(lasso_cand)),
            "n_stage2_lasso_candidate": int(len(lasso_cand)),
            "n_stage2_bh_diagnostic": int(len(sel_bh)),
            "n_stage2_selected":    int(len(stage2_selected)),
            "n_ie_selected":        int(len(ie_idx)),
            "Ji_star_counts": {
                int(j): int(np.sum(Ji_star == j))
                for j in sorted(np.unique(Ji_star))
            },
            "n_at_visit": stage1_meta.get("n_at_visit", None),
            "w_hat": [float(x) for x in w_hat],
            "w_min": float(w_hat.min()),
            "w_sum": float(w_hat.sum()),
        },
    }


