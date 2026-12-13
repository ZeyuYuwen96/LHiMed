"""One-seed baseline pipeline using only the copied source in this package."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import dgp, method
from .permutation import perm_pvals_fixedsel

def stable_seed(*parts, base=42):
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + base) % (2**31 - 1)


def baseline_args(outcome, beta, weight_design, permutations):
    return SimpleNamespace(
        n=300, K=1000, J=4, n_true=10, n_alpha_only=6, n_beta_only=6,
        alpha_min=0.2, alpha_max=0.2, beta_min=beta, beta_max=beta,
        sigma_a=0.5, sigma_b=0.3, sigma_u=0.3, sigma_e=0.5,
        rho=0.5, mu_m=0.0, delta_min=0.1, delta_max=0.3,
        gamma_0=0.0, gamma_x=0.5, gamma_c=0.5,
        y_type=outcome, dgp_weight=weight_design, w_c=1.5,
        q=0.05, cv=5, n_pilot=50, bcd_iters=30, bcd_tol=1e-4,
        logit_c_min=0.0, logit_c_max=2.0, logit_c_num=10,
        perm_B=permutations,
    )


def one_replicate(args, truth, seed):
    rng = np.random.default_rng(seed)
    X, C, M, Y = dgp.generate_replicate(args, truth, rng)
    alpha_hat, p_alpha, _, _ = method.stage1(
        M, X, C, args.J, args.n_pilot, rng, test="vector", w_c=args.w_c,
    )
    screen, _, _ = method.stage1_screen_indices(
        p_alpha, q=args.q, method="bonferroni",
    )
    if args.y_type == "binary":
        _, w_hat, _, _ = method.bcd_loop_binary(
            Y, X, C, M, alpha_hat, screen,
            q=args.q, seed=seed, n_folds=args.cv,
            max_iter=args.bcd_iters, tol=args.bcd_tol,
            w_true=truth["w_dgp"],
            logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
            logit_c_num=args.logit_c_num,
        )
    else:
        _, w_hat, _, _ = method.bcd_loop(
            Y, X, C, M, alpha_hat, screen,
            q=args.q, seed=seed, n_folds=args.cv,
            max_iter=args.bcd_iters, tol=args.bcd_tol,
            w_true=truth["w_dgp"],
        )
    G = M @ w_hat
    _, _, candidates = method.stage2(
        Y, X, C, G, screen, q=args.q, y_type=args.y_type,
        seed=seed + 9999, n_folds=args.cv,
        logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
    )
    _, p_beta, _ = perm_pvals_fixedsel(
        Y, X, C, G, candidates, B=args.perm_B, seed=seed + 2024,
        stat="lr" if args.y_type == "binary" else "t",
        y_type=args.y_type,
    )
    selected, _ = method.iu_ie_test_vec(
        alpha_hat, p_beta, p_alpha, candidates, screen, q=args.q,
    )
    true = truth["A_true_eff"]
    s1_tpr, s1_fdp = dgp.metrics(screen, truth["A_alpha"])
    s2_tpr, s2_fdp = dgp.metrics(candidates, true)
    ie_tpr, ie_fdp = dgp.metrics(selected, true)
    return {
        "seed": seed,
        "s1_tpr": s1_tpr, "s1_fdr": s1_fdp, "s1_n": len(screen),
        "s2_tpr": s2_tpr, "s2_fdr": s2_fdp, "s2_n": len(candidates),
        "ie_tpr_v": ie_tpr, "ie_fdr_v": ie_fdp, "ie_n_v": len(selected),
        "w_mse": float(np.mean((w_hat - truth["w_dgp"]) ** 2)),
        "w_hat": "[" + ", ".join(f"{x:.3f}" for x in w_hat) + "]",
    }


def print_results(row):
    print(f"Final indirect effect: TPR={row['ie_tpr_v']:.3f}, "
          f"FDP={row['ie_fdr_v']:.3f}, selected={int(row['ie_n_v'])}")
    print(f"Stage 1: TPR={row['s1_tpr']:.3f}, "
          f"FDP={row['s1_fdr']:.3f}, selected={int(row['s1_n'])}")
    print(f"Stage 2 lasso candidates: TPR={row['s2_tpr']:.3f}, "
          f"FDP={row['s2_fdr']:.3f}, selected={int(row['s2_n'])}")
    print(f"Estimated weights: {row['w_hat']}")


def main(outcome, beta):
    parser = argparse.ArgumentParser(description=f"Run one {outcome} J=4 baseline")
    parser.add_argument("--weight-design", choices=("uneven", "mean"), default="uneven")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-results", action="store_true",
                        help="print saved metrics without rerunning")
    cli = parser.parse_args()
    if cli.permutations < 1:
        parser.error("permutations must be positive")

    output = cli.outdir / cli.weight_design / outcome
    if cli.show_results:
        frame = pd.read_csv(output / "metrics.csv")
        if len(frame) != 1:
            raise ValueError("Expected exactly one result row")
        print_results(frame.iloc[0])
        return

    args = baseline_args(outcome, beta, cli.weight_design, cli.permutations)
    seed_key = (outcome, args.n_true, args.n_alpha_only,
                args.n_beta_only, args.alpha_min, args.alpha_max)
    dgp_seed = stable_seed("dgp", *seed_key, base=cli.seed)
    rep_seed = stable_seed("rep_chain", *seed_key,
                           "independent_withC_20261212", base=cli.seed)
    seed = int(np.random.default_rng(rep_seed).integers(0, 2**31))
    truth = dgp.setup_dgp(args, np.random.default_rng(dgp_seed))
    config = {
        "outcome": outcome, "weight_design": cli.weight_design,
        "n": args.n, "K": args.K, "J": args.J,
        "n_true": args.n_true, "n_alpha_only": args.n_alpha_only,
        "n_beta_only": args.n_beta_only,
        "alpha": args.alpha_min, "beta": beta, "gamma_c": args.gamma_c,
        "q": args.q, "permutations": args.perm_B,
        "seed": seed, "dgp_seed": dgp_seed,
        "true_weights": truth["w_dgp"].tolist(),
    }
    if cli.dry_run:
        print(json.dumps(config, indent=2))
        return

    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    result = one_replicate(args, truth, seed)
    pd.DataFrame([result]).to_csv(output / "metrics.csv", index=False)
    print_results(result)
    print(f"{outcome} done: {output / 'metrics.csv'}", flush=True)
