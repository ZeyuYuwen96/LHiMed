"""Array-based interface to the unchanged LHiMed research estimators."""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np

from ._equal_visits import method as equal
from ._equal_visits.permutation import perm_pvals_fixedsel as perm_equal
from ._unequal_binary import covid_method as unequal
from ._unequal_continuous import method as unequal_continuous


def _bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values on the supplied candidate family."""
    p = np.asarray(p, dtype=float)
    if not len(p):
        return p.copy()
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p), dtype=float)
    out[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def _infer_visit_counts(M):
    """Infer counts from all-zero or all-NaN trailing visit slices."""
    all_nan = np.isnan(M).all(axis=1)
    all_zero = np.all(M == 0, axis=1)
    missing = all_nan | all_zero
    partial_nan = np.isnan(M).any(axis=1) & ~all_nan
    if np.any(partial_nan):
        raise ValueError("Without Ji_star, NaN padding must cover all mediators at a visit")
    if np.any(missing[:, :-1] & ~missing[:, 1:]):
        raise ValueError("Missing visits must be trailing visits for each subject")
    return M.shape[2] - missing.sum(axis=1)


def _validate(Y, X, M, C, Ji_star, family, mediator_names, cv, permutations):
    if family not in ("continuous", "binary"):
        raise ValueError("family must be 'continuous' or 'binary'")
    M = np.asarray(M, dtype=float)
    if M.ndim != 3:
        raise ValueError("M must have shape (subjects, mediators, visits)")
    n, K, J = M.shape
    if n < 4 or K < 1 or J < 2:
        raise ValueError("M requires at least 4 subjects, 1 mediator, and 2 visits")
    Y = np.asarray(Y, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float).reshape(-1)
    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        C = C[:, None]
    if len(Y) != n or len(X) != n or C.shape != (n, 1):
        raise ValueError("Y and X must have length n; C must have shape (n,) or (n, 1)")
    if Ji_star is None:
        Ji_star = np.full(n, J, dtype=int)
    else:
        counts = np.asarray(Ji_star)
        if counts.shape != (n,) or not np.all(np.isfinite(counts)) or not np.all(counts == np.floor(counts)):
            raise ValueError("Ji_star must be an integer visit count for each subject")
        Ji_star = counts.astype(int)
    if np.any(Ji_star < 1) or np.any(Ji_star > J) or not np.any(Ji_star == J):
        raise ValueError("Ji_star must lie in 1..J and at least one subject must reach J")
    observed = np.arange(J)[None, :] < Ji_star[:, None]
    if not (np.all(np.isfinite(Y)) and np.all(np.isfinite(X)) and np.all(np.isfinite(C))
            and np.all(np.isfinite(M[np.broadcast_to(observed[:, None, :], M.shape)]))):
        raise ValueError("Observed Y, X, C, and M values must be finite")
    M = M.copy()
    M[~np.broadcast_to(observed[:, None, :], M.shape)] = 0.0
    if family == "binary" and not np.all(np.isin(Y, (0, 1))):
        raise ValueError("Binary Y must contain only 0 and 1")
    if cv < 2 or cv > n or permutations < 1:
        raise ValueError("cv must be 2..n and permutations must be positive")
    if mediator_names is None:
        names = [f"M{k}" for k in range(K)]
    else:
        names = list(mediator_names)
        if len(names) != K or len(set(names)) != K:
            raise ValueError("mediator_names must contain K unique values")
    return Y, X, M, C[:, 0], Ji_star, names


def LHiMed(Y, X, M, C, Ji_star=None, *, family="continuous",
           mediator_names=None, q=0.05, seed=None, cv=5, permutations=None,
           n_pilot=50, bcd_iters=30, bcd_tol=None,
           logit_c_min=None, logit_c_max=None, logit_c_num=None,
           stage2_max_refit=10, verbose=False):
    """Fit LHiMed to subject-aligned longitudinal mediation data.

    M has shape (n, K, J). Without Ji_star, all-zero or all-NaN trailing
    visit slices are treated as missing. Supply Ji_star explicitly if a
    real observed visit has all-zero mediator values.
    Original research paths support both families for complete and unequal
    visits. See README for path-specific defaults and result interpretation.
    """
    # The original complete-visit runner defaults to seed 42 and 2,000
    # permutations. Unequal-visit runners default to seed 2; the SLE
    # continuous runner defaults to 500 permutations.
    raw_M = np.asarray(M)
    if raw_M.ndim != 3:
        raise ValueError("M must have shape (subjects, mediators, visits)")
    if Ji_star is None:
        Ji_star = _infer_visit_counts(raw_M)
    counts = np.asarray(Ji_star)
    requested_unequal = counts.shape == (raw_M.shape[0],) and np.any(counts != raw_M.shape[2])
    if seed is None:
        seed = 2 if requested_unequal else 42
    if permutations is None:
        permutations = 500 if requested_unequal and family == "continuous" else 2000
    Y, X, M, C, Ji_star, names = _validate(
        Y, X, M, C, Ji_star, family, mediator_names, cv, permutations)
    if not 0 < q < 1 or n_pilot < 1 or bcd_iters < 1 or stage2_max_refit < 1:
        raise ValueError("q must be in (0,1); iteration and pilot counts must be positive")
    n, K, J = M.shape
    unequal_visits = np.any(Ji_star != J)
    if J * 0.025 >= 1:
        raise ValueError("The original weight floor requires J < 40")

    if unequal_visits:
        # Unequal-visit research paths fix their Stage 1 pilot and screen
        # internally. Binary uses the COVID code; continuous uses the SLE code.
        if n_pilot != 50:
            raise ValueError("n_pilot is unavailable in the unequal-visit path")
        if family == "binary":
            args = SimpleNamespace(
                q=q, seed=seed, cv=cv, bcd_iters=bcd_iters,
                bcd_tol=1e-3 if bcd_tol is None else bcd_tol,
                logit_c_min=-2.0 if logit_c_min is None else logit_c_min,
                logit_c_max=4.0 if logit_c_max is None else logit_c_max,
                logit_c_num=25 if logit_c_num is None else logit_c_num,
                stage2_max_refit=stage2_max_refit, perm_B=permutations,
                perm_stat="lr", y_type="binary",
            )
            runner = unequal.run_realdata_unequal
        else:
            args = SimpleNamespace(
                q=q, seed=seed, cv=cv, bcd_iters=bcd_iters,
                bcd_tol=1e-4 if bcd_tol is None else bcd_tol,
                logit_c_min=-1.0 if logit_c_min is None else logit_c_min,
                logit_c_max=2.0 if logit_c_max is None else logit_c_max,
                logit_c_num=10 if logit_c_num is None else logit_c_num,
                stage2_max_refit=stage2_max_refit, perm_B=permutations,
                perm_stat="t", y_type="continuous", beta_bh_family="lasso",
            )
            runner = unequal_continuous.run_realdata_unequal
        if verbose:
            raw = runner(X, C, M, Y, Ji_star, args)
        else:
            with redirect_stdout(StringIO()):
                raw = runner(X, C, M, Y, Ji_star, args)
        alpha, pa, screen = raw["alpha_hat"], raw["p_alpha_stage1"], raw["stage1_screen"]
        weights, candidates, selected = raw["w_hat"], raw["stage2_lasso_candidate"], raw["ie_selected"]
        beta, pb, pb_q = raw["beta_hat"], raw["p_beta"], raw["p_beta_q"]
        p_ie, p_ie_q = raw["p_med"], raw["p_ie_q"]
        history = raw["bcd_history"]
    else:
        # Calls mirror source_code_from_original/runner.py one_replicate.
        rng = np.random.default_rng(seed)
        alpha, pa, _, _ = equal.stage1(M, X, C, J, n_pilot, rng,
                                      test="vector")
        screen, _, _ = equal.stage1_screen_indices(pa, q=q, method="bonferroni")
        tol = 1e-4 if bcd_tol is None else bcd_tol
        c_min = 0.0 if logit_c_min is None else logit_c_min
        c_max = 2.0 if logit_c_max is None else logit_c_max
        c_num = 10 if logit_c_num is None else logit_c_num
        if family == "binary":
            _, weights, history, _ = equal.bcd_loop_binary(
                Y, X, C, M, alpha, screen, q=q, seed=seed, n_folds=cv,
                max_iter=bcd_iters, tol=tol, logit_c_min=c_min,
                logit_c_max=c_max, logit_c_num=c_num)
        else:
            _, weights, history, _ = equal.bcd_loop(
                Y, X, C, M, alpha, screen, q=q, seed=seed, n_folds=cv,
                max_iter=bcd_iters, tol=tol)
        G = M @ weights
        _, _, candidates = equal.stage2(
            Y, X, C, G, screen, q=q, y_type=family, seed=seed + 9999,
            n_folds=cv, logit_c_min=c_min, logit_c_max=c_max,
            logit_c_num=c_num)
        beta_z, pb, _ = perm_equal(
            Y, X, C, G, candidates, B=permutations, seed=seed + 2024,
            stat="lr" if family == "binary" else "t", y_type=family)
        selected, _ = equal.iu_ie_test_vec(alpha, pb, pa, candidates, screen, q=q)
        beta = beta_z.copy()
        if len(candidates):
            sd = G[:, candidates].std(axis=0, ddof=0)
            sd[sd < 1e-8] = 1.0
            beta[candidates] /= sd
        pb_q = np.ones(K)
        p_ie = np.ones(K)
        p_ie_q = np.ones(K)
        if len(candidates):
            pb_q[candidates] = _bh_qvalues(pb[candidates])
            p_ie[candidates] = np.maximum(pa[candidates], pb[candidates])
            p_ie_q[candidates] = _bh_qvalues(p_ie[candidates])

    candidates = np.asarray(candidates, dtype=int)
    selected = np.asarray(selected, dtype=int)
    screen = np.asarray(screen, dtype=int)
    alpha_weighted = alpha @ weights
    return {
        "family": family, "mediator_names": names,
        "selected_indices": selected, "selected_mediators": [names[k] for k in selected],
        "screened_indices": screen, "candidate_indices": candidates,
        "temporal_weights": weights, "alpha": alpha,
        "alpha_weighted": alpha_weighted, "beta": beta,
        "indirect_effect": alpha_weighted * beta,
        "p_alpha": pa, "p_beta": pb, "p_indirect": p_ie,
        "p_beta_adjusted": pb_q, "p_indirect_adjusted": p_ie_q,
        "bcd_history": history,
        "settings": {"q": q, "seed": seed, "cv": cv,
                     "permutations": permutations, "unequal_visits": bool(unequal_visits)},
    }
