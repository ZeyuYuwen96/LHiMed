"""Shared covariance estimation extracted verbatim from the research helper."""

import numpy as np
from scipy import linalg
from scipy.optimize import minimize


def ar1_cov(J, rho):
    idx = np.arange(J)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def estimate_shared_theta(M_pilot, X, C, J, sa2_init=0.5):
    """
    Estimate shared covariance parameters after adjusting the mediator mean
    for both X and scalar confounder C.

    Mean model for each pilot mediator:
        M_ik = alpha_k * X_i + delta_k * C_i + error
    """
    n, n_pilot, _ = M_pilot.shape
    ones = np.ones(J)

    X = np.asarray(X, dtype=float).ravel()
    C = np.asarray(C, dtype=float).ravel()

    # center to absorb intercept
    Xc = X - X.mean()
    Cc = C - C.mean()
    Mc = M_pilot - M_pilot.mean(axis=0, keepdims=True)
    use_c = float(Cc @ Cc) > 1e-10

    def neg_profile_ll(params):
        sa2 = float(np.exp(params[0]))
        sb2 = float(np.exp(params[1]))
        su2 = float(np.exp(params[2]))
        rho = float(np.clip(1.0 / (1.0 + np.exp(-params[3])), 1e-4, 1 - 1e-4))
        AR1 = ar1_cov(J, rho)

        Vi_inv_arr = np.zeros((n, J, J))
        log_det_total = 0.0

        for i in range(n):
            Vi = (
                sa2 * Xc[i] ** 2 * AR1
                + sb2 * np.outer(ones, ones)
                + su2 * np.eye(J)
            )
            try:
                Vi_inv = linalg.solve(Vi, np.eye(J), assume_a="pos")
                _, ld = np.linalg.slogdet(Vi)
            except Exception:
                return 1e10
            if not np.isfinite(ld):
                return 1e10
            Vi_inv_arr[i] = Vi_inv
            log_det_total += ld

        # Full GLS normal equations for alpha_k, and delta_k only when C varies.
        dim = 2 * J if use_c else J
        A = np.zeros((dim, dim))
        B = np.zeros((n_pilot, dim))

        for i in range(n):
            if use_c:
                Zi = np.hstack([Xc[i] * np.eye(J), Cc[i] * np.eye(J)])  # J x 2J
            else:
                Zi = Xc[i] * np.eye(J)
            Vi_inv = Vi_inv_arr[i]
            A += Zi.T @ Vi_inv @ Zi
            B += Mc[i] @ Vi_inv @ Zi

        try:
            A_inv = linalg.solve(A, np.eye(2 * J), assume_a="sym")
        except Exception:
            return 1e10

        coef_hat = B @ A_inv.T
        alpha_hat = coef_hat[:, :J]
        delta_hat = coef_hat[:, J:] if use_c else np.zeros_like(alpha_hat)

        R = (
            Mc
            - Xc[:, None, None] * alpha_hat[None, :, :]
            - Cc[:, None, None] * delta_hat[None, :, :]
        )

        qf = np.einsum("ikj,ijl,ikl->", R, Vi_inv_arr, R)
        return float(0.5 * n_pilot * log_det_total + 0.5 * qf)

    x0 = [np.log(max(sa2_init, 1e-6)), np.log(0.5), np.log(0.3), 0.0]
    bds = [(-6, 4)] * 3 + [(-4, 4)]
    res = minimize(
        neg_profile_ll,
        x0,
        method="L-BFGS-B",
        bounds=bds,
        options={"maxiter": 500, "ftol": 1e-9, "gtol": 1e-6},
    )

    sa2 = float(np.exp(res.x[0]))
    sb2 = float(np.exp(res.x[1]))
    su2 = float(np.exp(res.x[2]))
    rho = float(np.clip(1.0 / (1.0 + np.exp(-res.x[3])), 1e-4, 1 - 1e-4))
    return sa2, sb2, su2, rho
