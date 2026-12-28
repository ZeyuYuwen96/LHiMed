# Adapted from the original simulation's logistic helper.
"""Cross-validated logistic L1 fit penalizing mediator columns only.

The first columns of Z (including the intercept) are unpenalized.  G contains
standardized mediator summaries.  C uses the scikit-learn convention:
mean negative log likelihood + ||beta||_1 / (n_train * C).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold


def _fit_at_c(y, z, g, c, start=None, maxiter=500):
    y = np.asarray(y, dtype=float).ravel()
    z = np.asarray(z, dtype=float)
    g = np.asarray(g, dtype=float)
    n, q = z.shape
    d = g.shape[1]
    lam = 1.0 / (n * float(c))
    if start is None:
        start = np.zeros(q + 2 * d)
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        start[0] = np.log(p / (1 - p))

    def objective(v):
        nuisance = v[:q]
        beta = v[q:q + d] - v[q + d:]
        eta = z @ nuisance + g @ beta
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        resid = (expit(eta) - y) / n
        grad_z = z.T @ resid
        grad_g = g.T @ resid
        grad = np.concatenate((grad_z, grad_g + lam, -grad_g + lam))
        return loss + lam * (v[q:].sum()), grad

    bounds = [(None, None)] * q + [(0.0, None)] * (2 * d)
    opt = minimize(objective, start, jac=True, method="L-BFGS-B",
                   bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-10})
    if not np.all(np.isfinite(opt.x)):
        raise RuntimeError("Nonfinite partially penalized logistic coefficients")
    v = opt.x
    return v[:q], v[q:q + d] - v[q + d:]


def logistic_l1_cv_mediators_only(y, z, g, cs, cv=5, maxiter=500):
    """Return (unpenalized nuisance, penalized mediators, best C)."""
    y = np.asarray(y, dtype=int).ravel()
    z = np.asarray(z, dtype=float)
    g = np.asarray(g, dtype=float)
    cs = np.asarray(cs, dtype=float)
    if z.shape[0] != len(y) or g.shape[0] != len(y):
        raise ValueError("Input row counts differ")
    if len(np.unique(y)) != 2:
        raise ValueError("Binary outcome requires both classes")
    n_splits = min(int(cv), int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("Too few subjects in one outcome class for CV")
    folds = list(StratifiedKFold(n_splits=n_splits).split(z, y))
    scores = []
    for c in cs:
        fold_loss = []
        for train, test in folds:
            a, b = _fit_at_c(y[train], z[train], g[train], c, maxiter=maxiter)
            eta = z[test] @ a + g[test] @ b
            fold_loss.append(np.mean(np.logaddexp(0.0, eta) - y[test] * eta))
        scores.append(np.mean(fold_loss))
    best_c = float(cs[int(np.argmin(scores))])
    nuisance, beta = _fit_at_c(y, z, g, best_c, maxiter=maxiter)
    return nuisance, beta, best_c
