"""One-dataset generator copied from baseline_examples, without its estimator."""

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.special import expit

WEIGHT_FLOOR = 0.025


def ar1_cov(J, rho):
    idx = np.arange(J)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def floor_and_rescale(u, eps=WEIGHT_FLOOR):
    """
    Replace negative raw weights with eps, then rescale all weights to sum one.
    """
    u = np.asarray(u, dtype=float)
    J = len(u)

    if J * eps >= 1:
        raise ValueError("Need J * eps < 1.")

    v = np.where(u < 0.0, eps, u)

    if v.sum() <= 1e-12:
        return np.ones(J) / J

    return v / v.sum()


def build_weight(J, name, c=None, eps=WEIGHT_FLOOR):
    """Build a DGP weight and map it to the floored simplex."""
    name = str(name).lower()
    J = int(J)

    t = np.arange(1, J + 1, dtype=float)

    if name in {"mean", "avg", "average"}:
        w = np.ones(J, dtype=float) / J

    elif name in {"change", "diff", "last_first", "ej_minus_e1"}:
        # Late-vs-early raw contrast, then mapped to the floored simplex.
        w = np.zeros(J, dtype=float)
        w[0] = -0.5
        w[-1] = 1.5

    elif name in {"slope", "centered_slope", "t_centered"}:
        # mean + centered slope component
        z = t - t.mean()
        z = z / max(np.max(np.abs(z)), 1e-12)
        w = np.ones(J, dtype=float) / J + 0.5 * z

    elif name in {"time", "raw_time", "t"}:
        w = t / t.sum()

    elif name in {"first", "e1"}:
        w = np.zeros(J, dtype=float)
        w[0] = 1.0

    elif name in {"last", "ej"}:
        w = np.zeros(J, dtype=float)
        w[-1] = 1.0

    elif name in {"manual", "positive", "pos", "uneven"}:
        if J == 2:
            w = np.array([0.2, 0.8], dtype=float)
        elif J == 4:
            w = np.array([0.1, 0.2, 0.2, 0.5], dtype=float)
        elif J == 6:
            w = np.array([0.05, 0.10, 0.15, 0.20, 0.20, 0.30], dtype=float)
        elif J == 10:
            # Preserve the uneven DGP used for the August supplementary results.
            w = np.array([0.05, 0.06, 0.07, 0.08, 0.09,
                          0.10, 0.11, 0.13, 0.14, 0.17], dtype=float)
        else:
            w = t / t.sum()

    else:
        raise ValueError(
            "Unknown weight. Use one of: mean, change, slope, time, first, last, manual, uneven."
        )

    return floor_and_rescale(w, eps=eps)


def metrics(selected, A_true):
    tp  = len(np.intersect1d(selected, A_true))
    fp  = len(selected) - tp
    tpr = tp / max(len(A_true), 1)
    fdr = fp / max(len(selected), 1)
    return tpr, fdr


def setup_dgp(args, rng):
    K, J = args.K, args.J

    all_idx      = np.arange(K)
    A_true       = rng.choice(all_idx, size=args.n_true, replace=False)
    remaining    = np.setdiff1d(all_idx, A_true)
    A_alpha_only = rng.choice(remaining, size=args.n_alpha_only, replace=False)
    remaining    = np.setdiff1d(remaining, A_alpha_only)
    A_beta_only  = rng.choice(remaining, size=args.n_beta_only, replace=False)

    A_alpha = np.union1d(A_true, A_alpha_only)
    A_beta  = np.union1d(A_true, A_beta_only)

    w_dgp = build_weight(J, args.dgp_weight)

    # Exposure effect alpha_0k
    alpha_0 = np.zeros((K, J))
    for k in A_alpha:
        sign_k = rng.choice([-1.0, 1.0])
        alpha_0[k] = sign_k * rng.uniform(args.alpha_min, args.alpha_max, size=J)

    # One shared confounder effect vector for all mediators
    delta_sign = rng.choice([-1.0, 1.0])
    delta_common = delta_sign * rng.uniform(args.delta_min, args.delta_max, size=J)
    delta = np.tile(delta_common, (K, 1))

    # Outcome coefficients
    beta = np.zeros(K)
    for k in A_beta:
        beta[k] = (
            rng.choice([-1.0, 1.0])
            * rng.uniform(args.beta_min, args.beta_max)
        )

    ie_proj = np.abs(alpha_0 @ w_dgp)
    A_true_eff = np.where(
        (ie_proj > 0.1 * args.alpha_min) & (np.abs(beta) > 1e-10)
    )[0]

    AR1_true = ar1_cov(J, args.rho)
    L_true = linalg.cholesky(AR1_true, lower=True)

    return dict(
        A_true=A_true,
        A_alpha=A_alpha,
        A_beta=A_beta,
        A_true_eff=A_true_eff,
        alpha_0=alpha_0,
        delta=delta,
        delta_common=delta_common,
        beta=beta,
        w_dgp=w_dgp,
        AR1_true=AR1_true,
        L_true=L_true,
    )


def generate_replicate(args, dgp, rng):
    n, J, K = args.n, args.J, args.K
    L       = dgp["L_true"]
    alpha_0 = dgp["alpha_0"]   # (K, J)
    delta   = dgp["delta"]     # (K, J)
    beta    = dgp["beta"]      # (K,)
    w_dgp   = dgp["w_dgp"]     # (J,)

    # exposure and scalar confounder
    X = rng.standard_normal(n)
    C = rng.standard_normal(n)

    # random effects and noise
    B = rng.standard_normal((n, K)) * args.sigma_b
    U = rng.standard_normal((n, K, J)) * args.sigma_u
    Z = rng.standard_normal((n, K, J))
    ETA = args.sigma_a * np.einsum("jl,ikl->ikj", L, Z)

    # longitudinal mediators
    # M_{ik} = mu_k + X_i(alpha_{0k} + eta_{ik}) + C_i delta_k + b_{ik}1 + u_{ik}
    M = (
        args.mu_m
        + X[:, None, None] * (alpha_0[None, :, :] + ETA)
        + C[:, None, None] * delta[None, :, :]
        + B[:, :, None]
        + U
    )

    # weighted mediator summaries
    G_true = M @ w_dgp   # (n, K)

    # outcome mean / linear predictor
    eta_y = (
        args.gamma_0
        + args.gamma_x * X
        + args.gamma_c * C
        + G_true @ beta
    )

    if args.y_type == "continuous":
        Y = eta_y + rng.standard_normal(n) * args.sigma_e
    elif args.y_type == "binary":
        p = expit(eta_y)
        Y = rng.binomial(1, p, size=n)
    else:
        raise ValueError(f"Unknown y_type: {args.y_type}")

    return X, C, M, Y
