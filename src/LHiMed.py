#!/usr/bin/env python3
"""Run LHiMed on a directory of subject-aligned NumPy arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lhimed import LHiMed


def main():
    parser = argparse.ArgumentParser(
        description="Longitudinal high-dimensional mediation analysis")
    parser.add_argument("--input", required=True, type=Path,
                        help="Directory containing Y.npy, X.npy, M.npy, C.npy")
    parser.add_argument("--family", choices=("continuous", "binary"), required=True)
    parser.add_argument("--res_dir", required=True, type=Path,
                        help="Directory for output CSV and JSON files")
    parser.add_argument("--visits", type=Path, default=None,
                        help="Optional visit-count .npy file (default: INPUT/Ji_star.npy if present)")
    parser.add_argument("--q", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=None,
                        help="Default: 42 for equal visits, 2 for unequal visits")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=None,
                        help="Default: 500 for unequal continuous, 2000 otherwise")
    parser.add_argument("--n-pilot", type=int, default=50)
    parser.add_argument("--bcd-iters", type=int, default=30)
    parser.add_argument("--bcd-tol", type=float, default=None)
    parser.add_argument("--logit-c-min", type=float, default=None)
    parser.add_argument("--logit-c-max", type=float, default=None)
    parser.add_argument("--logit-c-num", type=int, default=None)
    parser.add_argument("--stage2-max-refit", type=int, default=10)
    args = parser.parse_args()

    d = args.input
    Y, X, M, C = (np.load(d / f"{name}.npy", allow_pickle=False)
                   for name in ("Y", "X", "M", "C"))
    visit_file = args.visits if args.visits is not None else d / "Ji_star.npy"
    Ji_star = np.load(visit_file, allow_pickle=False) if visit_file.exists() else None
    names_file = d / "mediator_names.csv"
    names = None
    if names_file.exists():
        names_frame = pd.read_csv(names_file)
        if "mediator" not in names_frame:
            parser.error("mediator_names.csv needs a 'mediator' column")
        names = names_frame["mediator"].astype(str).tolist()

    fit = LHiMed(
        Y=Y, X=X, M=M, C=C, Ji_star=Ji_star,
        family=args.family,
        mediator_names=names, q=args.q, seed=args.seed, cv=args.cv,
        permutations=args.permutations, n_pilot=args.n_pilot,
        bcd_iters=args.bcd_iters, bcd_tol=args.bcd_tol,
        logit_c_min=args.logit_c_min, logit_c_max=args.logit_c_max,
        logit_c_num=args.logit_c_num,
        stage2_max_refit=args.stage2_max_refit,
    )
    K, J = fit["alpha"].shape
    screened = np.zeros(K, dtype=bool)
    candidates = np.zeros(K, dtype=bool)
    selected = np.zeros(K, dtype=bool)
    screened[fit["screened_indices"]] = True
    candidates[fit["candidate_indices"]] = True
    selected[fit["selected_indices"]] = True
    table = pd.DataFrame({
        "mediator": fit["mediator_names"],
        "screened": screened, "candidate": candidates, "selected": selected,
        "alpha_weighted": fit["alpha_weighted"],
        "beta": fit["beta"], "indirect_effect": fit["indirect_effect"],
        "p_alpha": fit["p_alpha"], "p_beta": fit["p_beta"],
        "p_beta_adjusted": fit["p_beta_adjusted"],
        "p_indirect": fit["p_indirect"],
        "p_indirect_adjusted": fit["p_indirect_adjusted"],
    })
    for j in range(J):
        table[f"alpha_visit_{j+1}"] = fit["alpha"][:, j]

    args.res_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.res_dir / "mediator_results.csv", index=False)
    table.loc[selected].to_csv(args.res_dir / "selected_mediators.csv", index=False)
    pd.DataFrame({"visit": np.arange(1, J+1),
                  "weight": fit["temporal_weights"]}).to_csv(
                      args.res_dir / "temporal_weights.csv", index=False)
    summary = dict(fit["settings"], family=args.family, n=int(len(Y)), K=int(K), J=int(J),
                   n_screened=int(screened.sum()), n_candidates=int(candidates.sum()),
                   n_selected=int(selected.sum()))
    (args.res_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Selected {summary['n_selected']} of {K} mediators. Results: {args.res_dir}")


if __name__ == "__main__":
    main()
