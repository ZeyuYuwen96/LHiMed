"""One J=4 baseline dataset fitted through the user-facing LHiMed() API."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lhimed import LHiMed

import baseline_dgp as dgp


def stable_seed(*parts, base=42):
    """Use the same one-replicate seed rule as baseline_examples."""
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(),
                             digest_size=8).digest()
    return (int.from_bytes(digest, "little") + base) % (2**31 - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("continuous", "binary"),
                        default="continuous")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--res-dir", type=Path,
                        default=ROOT / "res" / "simulation" / "example",
                        help="Directory for this example's CSV and summary files")
    cli = parser.parse_args()
    if cli.permutations < 1:
        parser.error("--permutations must be positive")

    beta = 0.3 if cli.family == "continuous" else 1.0
    args = SimpleNamespace(
        n=300, K=1000, J=4, n_true=10, n_alpha_only=6, n_beta_only=6,
        alpha_min=0.2, alpha_max=0.2, beta_min=beta, beta_max=beta,
        sigma_a=0.5, sigma_b=0.3, sigma_u=0.3, sigma_e=0.5,
        rho=0.5, mu_m=0.0, delta_min=0.1, delta_max=0.3,
        gamma_0=0.0, gamma_x=0.5, gamma_c=0.5,
        y_type=cli.family, dgp_weight="mean",
    )
    seed_key = (cli.family, args.n_true, args.n_alpha_only,
                args.n_beta_only, args.alpha_min, args.alpha_max)
    dgp_seed = stable_seed("dgp", *seed_key, base=cli.seed)
    rep_seed = stable_seed("rep_chain", *seed_key,
                           "independent_withC_20261212", base=cli.seed)
    fit_seed = int(np.random.default_rng(rep_seed).integers(0, 2**31))

    truth = dgp.setup_dgp(args, np.random.default_rng(dgp_seed))
    X, C, M, Y = dgp.generate_replicate(args, truth,
                                          np.random.default_rng(fit_seed))
    fit = LHiMed(Y=Y, X=X, M=M, C=C, family=cli.family,
                 seed=fit_seed, q=0.05, cv=5, n_pilot=50,
                 bcd_iters=30, bcd_tol=1e-4,
                 permutations=cli.permutations)

    tpr, fdp = dgp.metrics(fit["selected_indices"], truth["A_true_eff"])
    cli.res_dir.mkdir(parents=True, exist_ok=True)
    with (cli.res_dir / "selected_mediators.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mediator", "true_mediator", "p_indirect",
                         "p_indirect_adjusted"])
        for k in fit["selected_indices"]:
            writer.writerow([fit["mediator_names"][k],
                             bool(k in truth["A_true_eff"]),
                             fit["p_indirect"][k], fit["p_indirect_adjusted"][k]])
    with (cli.res_dir / "temporal_weights.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["visit", "true_weight", "estimated_weight"])
        for j, (true_w, estimated_w) in enumerate(
                zip(truth["w_dgp"], fit["temporal_weights"]), start=1):
            writer.writerow([j, true_w, estimated_w])
    summary = {
        "family": cli.family, "seed": cli.seed, "fit_seed": fit_seed,
        "permutations": cli.permutations,
        "n": args.n, "K": args.K, "J": args.J,
        "n_selected": len(fit["selected_indices"]),
        "power_tpr": float(tpr), "realized_fdp": float(fdp),
    }
    (cli.res_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Input shapes: Y={Y.shape}, X={X.shape}, M={M.shape}, C={C.shape}")
    print("Visits per subject:", M.shape[2])
    print("Outcome family:", cli.family)
    print("True temporal weights:", truth["w_dgp"])
    print("Estimated temporal weights:", fit["temporal_weights"])
    print("Selected mediators:", fit["selected_mediators"])
    print("Number of discoveries:", len(fit["selected_indices"]))
    for k in fit["selected_indices"]:
        print(f"M{k}: raw joint p={fit['p_indirect'][k]:.6g}, "
              f"BH p={fit['p_indirect_adjusted'][k]:.6g}")
    print(f"One-dataset TPR={tpr:.3f}, FDP={fdp:.3f}")


if __name__ == "__main__":
    main()
