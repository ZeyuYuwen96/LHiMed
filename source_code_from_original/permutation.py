# Adapted from the original mediator-residual permutation helper.
"""Fixed-selection beta tests using covariate-adjusted mediator residuals.

The selected mediator set and its weighted summaries are treated as fixed.
For each mediator, the nuisance design contains exposure, confounders, and
all other selected summaries. The same nuisance design is used for every
permutation of that mediator's least-squares residuals.
"""

import warnings

import numpy as np
import statsmodels.api as sm
from scipy import linalg


def perm_pvals_fixedsel(Y, X, C, G, sel_idx, B=500, seed=123,
                        stat="t", y_type="continuous"):
    rng = np.random.default_rng(seed)
    selected = np.asarray(sel_idx, dtype=int)
    y = np.asarray(Y, dtype=float).ravel()
    x = np.asarray(X, dtype=float).ravel()
    c = np.asarray(C, dtype=float)
    g = np.asarray(G, dtype=float)
    n, K = g.shape
    if c.ndim == 1:
        c = c[:, None]
    if y.size != n or x.size != n or c.shape[0] != n:
        raise ValueError("Y, X, C, and G must have compatible dimensions")
    if y_type == "continuous" and stat not in {"t", "z"}:
        raise ValueError("Use absolute t statistic for continuous outcome")
    if y_type == "binary" and stat != "lr":
        raise ValueError("Use likelihood-ratio statistic for binary outcome")

    beta = np.zeros(K)
    pval = np.ones(K)
    observed = np.zeros(K)
    if selected.size == 0:
        return beta, pval, observed

    gs = g[:, selected]
    sd = gs.std(axis=0, ddof=0)
    sd[sd < 1e-8] = 1.0
    gz = (gs - gs.mean(axis=0)) / sd
    base = np.column_stack([np.ones(n), x, c])
    d = selected.size
    full = np.column_stack([base, gz])

    if y_type == "continuous":
        coef_full, _, _, _ = linalg.lstsq(full, y)
        beta[selected] = coef_full[base.shape[1]:]
        dof = max(n - np.linalg.matrix_rank(full), 1)
        for j, k in enumerate(selected):
            nuisance = np.delete(full, base.shape[1] + j, axis=1)
            # Reconstructing nuisance @ delta + permuted residual gives the
            # same partial t statistic as fitting permuted residual directly.
            residual = gz[:, j] - nuisance @ linalg.lstsq(nuisance, gz[:, j])[0]
            yy = y - nuisance @ linalg.lstsq(nuisance, y)[0]
            ss_y = float(yy @ yy)

            def t_stat(r):
                rr = r - nuisance @ linalg.lstsq(nuisance, r)[0]
                ss_r = float(rr @ rr)
                if ss_r <= 1e-14:
                    return 0.0
                cross = float(rr @ yy)
                rss = max(ss_y - cross * cross / ss_r, 0.0)
                return abs(cross) / np.sqrt(max(rss * ss_r / dof, 1e-300))

            observed[k] = t_stat(residual)
            exceed = sum(t_stat(rng.permutation(residual)) >= observed[k]
                         for _ in range(B))
            pval[k] = (1 + exceed) / (B + 1)

    elif y_type == "binary":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_full = sm.Logit(y, full).fit(disp=False, maxiter=100)
        beta[selected] = np.asarray(fit_full.params)[base.shape[1]:]
        for j, k in enumerate(selected):
            nuisance = np.delete(full, base.shape[1] + j, axis=1)
            residual = gz[:, j] - nuisance @ linalg.lstsq(nuisance, gz[:, j])[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_reduced = sm.Logit(y, nuisance).fit(disp=False, maxiter=100)
            lr_obs = max(0.0, 2.0 * (fit_full.llf - fit_reduced.llf))
            observed[k] = lr_obs
            exceed = 0
            failed = 0
            for _ in range(B):
                # Replacing G_k by permuted residual is exactly equivalent to
                # reconstructing G_k from nuisance fit plus permuted residual:
                # both have the same full-model column space.
                design = np.column_stack([nuisance, rng.permutation(residual)])
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = sm.Logit(y, design).fit(disp=False, maxiter=100)
                    if not fit.mle_retvals.get("converged", True) or not np.isfinite(fit.llf):
                        failed += 1
                    elif 2.0 * (fit.llf - fit_reduced.llf) >= lr_obs - 1e-10:
                        exceed += 1
                except (ValueError, np.linalg.LinAlgError):
                    failed += 1
            # Invalid refits count as exceedances, giving a conservative p.
            pval[k] = (1 + exceed + failed) / (B + 1)
            if failed:
                print(f"MEDIATOR_RESIDUAL_PERM k={k} failed={failed}/{B}", flush=True)
    else:
        raise ValueError("y_type must be continuous or binary")
    return beta, pval, observed
