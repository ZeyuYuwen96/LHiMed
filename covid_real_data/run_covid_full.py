"""Run the full-case GSE212041 COVID binary method on prepared arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from source_code_from_original.covid_method import run_realdata_unequal


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parent / "data" / "processed"),
        help="Directory with prepared full-case arrays (default: bundled data/processed)",
    )
    p.add_argument("--outdir", default=".", help="Output directory (default: current directory)")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--bcd-iters", type=int, default=30)
    p.add_argument("--bcd-tol", type=float, default=1e-3)
    p.add_argument("--logit-c-min", type=float, default=-2.0)
    p.add_argument("--logit-c-max", type=float, default=4.0)
    p.add_argument("--logit-c-num", type=int, default=25)
    p.add_argument("--stage2-max-refit", type=int, default=10)
    p.add_argument("--perm-B", dest="perm_B", type=int, default=2000)
    args = p.parse_args()
    args.y_type = "binary"
    args.perm_stat = "lr"
    return args


def main():
    args = parse_args()

    base_dir = Path(args.data_dir)

    X       = np.load(base_dir / "X.npy")
    C       = np.load(base_dir / "C.npy")
    Y       = np.load(base_dir / "Y_binary_severe_J3.npy")
    M       = np.load(base_dir / "M_K3000_J3.npy")
    Ji_star = np.load(base_dir / "Ji_star_J3.npy")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    feature_path = base_dir / "M_K3000_features.csv"
    feature_info = pd.read_csv(feature_path) if feature_path.exists() else None


    result = run_realdata_unequal(
        X=X,
        C=C,
        M=M,
        Y=Y,
        Ji_star=Ji_star,
        args=args,
    )

    K = len(result["p_alpha_stage1"])

    if feature_info is None:
        feature_info = pd.DataFrame({"mediator_index": np.arange(K)})

    # ------------------------------------------------------------
    # Exploratory Stage 2 / IE labels
    # ------------------------------------------------------------
    stage2_lasso_candidate = np.zeros(K, dtype=bool)
    stage2_lasso_candidate[result["stage2_lasso_candidate"]] = True

    stage2_nominal = np.zeros(K, dtype=bool)
    stage2_nominal[result["stage2_bh_diagnostic"]] = True

    p_med_exploratory = np.ones(K)
    for k in result["stage2_lasso_candidate"]:
        p_med_exploratory[k] = max(
            float(result["p_alpha_weighted"][k]),
            float(result["p_beta"][k]),
        )

    ie_nominal = np.zeros(K, dtype=bool)
    ie_nominal[result["stage2_lasso_candidate"]] = (
        p_med_exploratory[result["stage2_lasso_candidate"]] < 0.05
    )

    # Add exploratory counts into summary
    result["summary"]["n_stage2_lasso_candidate"] = int(stage2_lasso_candidate.sum())
    result["summary"]["n_stage2_nominal"] = int(stage2_nominal.sum())
    result["summary"]["n_ie_nominal"] = int(ie_nominal.sum())
    result["summary"]["outcome"] = "Y_binary_severe_J3"
    result["summary"]["M_version"] = "K3000"
    result["summary"]["analysis_type"] = "GSE212041_COVID_mediator_residual_final"
    result["summary"]["beta_coefficient_scale"] = "original_weighted_mediator_summary"
    result["summary"]["permutation_scheme"] = "covariate_adjusted_mediator_residual_fixed_selection"

    # Save summary
    with open(outdir / "run_summary.json", "w") as f:
        json.dump(result["summary"], f, indent=2)

    # Save weight
    pd.DataFrame({
        "j_star": np.arange(1, len(result["w_hat"]) + 1),
        "w_hat": result["w_hat"],
    }).to_csv(outdir / "estimated_weight.csv", index=False)

    # Save BCD history
    pd.DataFrame(result["bcd_history"]).to_csv(
        outdir / "bcd_history.csv", index=False
    )

    # Stage 1 output
    alpha_cols = {
        f"alpha_v{j + 1}": result["alpha_hat"][:, j]
        for j in range(result["alpha_hat"].shape[1])
    }

    stage1_df = pd.concat(
        [
            feature_info.reset_index(drop=True),
            pd.DataFrame(alpha_cols),
            pd.DataFrame({
                "p_alpha_stage1": result["p_alpha_stage1"],
                "alpha_screen": False,
            }),
        ],
        axis=1,
    )
    stage1_df.loc[result["stage1_screen"], "alpha_screen"] = True
    stage1_df.to_csv(outdir / "stage1_alpha_screen.csv", index=False)

    # Stage 2 output: rigorous + exploratory labels
    stage2_df = pd.concat(
        [
            feature_info.reset_index(drop=True),
            pd.DataFrame({
                "beta_hat": result["beta_hat"],
                "G_sd": result["G_sd"],
                "p_beta": result["p_beta"],
                "p_beta_q": result["p_beta_q"],
                "beta_stat_obs": result["beta_stat_obs"],
                "beta_tested": False,
                "stage2_lasso_candidate": stage2_lasso_candidate,
                "stage2_nominal": stage2_nominal,
                "stage2_selected": False,
            }),
        ],
        axis=1,
    )
    stage2_df.loc[result["beta_tested"], "beta_tested"] = True
    stage2_df.loc[result["stage2_selected"], "stage2_selected"] = True

    stage2_df = stage2_df.sort_values(
        ["stage2_selected", "beta_tested", "stage2_nominal", "p_beta"],
        ascending=[False, False, False, True],
    )
    stage2_df.to_csv(outdir / "stage2_beta_results.csv", index=False)

    # IE output: rigorous + exploratory labels
    ie_df = pd.concat(
        [
            feature_info.reset_index(drop=True),
            pd.DataFrame({
                "alpha_weighted": result["alpha_weighted"],
                "p_alpha_weighted": result["p_alpha_weighted"],
                "beta_hat": result["beta_hat"],
                "G_sd": result["G_sd"],
                "p_beta": result["p_beta"],
                "p_beta_q": result["p_beta_q"],
                "IE_hat": result["IE_hat"],
                "p_med": result["p_med"],
                "p_med_q": result["p_med_q"],
                "p_ie_q": result["p_ie_q"],
                "p_med_exploratory": p_med_exploratory,
                "alpha_screen": False,
                "beta_tested": False,
                "stage2_lasso_candidate": stage2_lasso_candidate,
                "stage2_nominal": stage2_nominal,
                "ie_nominal": ie_nominal,
                "stage2_selected": False,
                "ie_selected": False,
            }),
        ],
        axis=1,
    )
    ie_df.loc[result["stage1_screen"], "alpha_screen"] = True
    ie_df.loc[result["beta_tested"], "beta_tested"] = True
    ie_df.loc[result["stage2_selected"], "stage2_selected"] = True
    ie_df.loc[result["ie_selected"], "ie_selected"] = True

    ie_df = ie_df.sort_values(
        ["ie_selected", "ie_nominal", "p_med_exploratory"],
        ascending=[False, False, True],
    )
    ie_df.to_csv(outdir / "indirect_effect_results.csv", index=False)

    print(json.dumps(result["summary"], indent=2))
    selected = ie_df.loc[ie_df["ie_selected"]].copy()
    print("\nSelected indirect-effect genes (BH q < {:.3g}):".format(args.q))
    if selected.empty:
        print("None")
    else:
        selected["p_alpha_vector_raw"] = result["p_alpha_stage1"][selected.index]
        selected["p_beta_permutation_raw"] = selected["p_beta"]
        selected["p_IE_raw_max"] = selected["p_med"]
        selected["q_IE_BH"] = selected["p_ie_q"]
        label_cols = [c for c in ("gene_id", "symbol") if c in selected.columns]
        result_cols = [
            "alpha_weighted", "beta_hat", "IE_hat", "p_alpha_vector_raw",
            "p_beta_permutation_raw", "p_IE_raw_max", "q_IE_BH",
        ]
        print(selected[label_cols + result_cols].to_string(
            index=False, float_format=lambda value: f"{value:.6g}"
        ))
    print(f"Saved outputs to {outdir}")


if __name__ == "__main__":
    main()
