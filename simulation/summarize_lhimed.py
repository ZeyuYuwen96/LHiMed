#!/usr/bin/env python3
"""Build one nine-setting LHiMed metric table per simulation scenario."""

import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SCENARIOS = ("binary_noC", "binary_withC", "continuous_noC", "continuous_withC")
GROUPS = {
    "sparsity": ("t1_scale_5_3_3", "t1_scale_10_6_6", "t1_scale_20_12_12"),
    "beta_binary": ("t2_beta_0.6_0.6", "t2_beta_0.8_0.8", "t2_beta_1.0_1.0"),
    "beta_continuous": ("t2_beta_0.1_0.1", "t2_beta_0.2_0.2", "t2_beta_0.3_0.3"),
    "visits": ("t3_visit_2", "t3_visit_4", "t3_visit_10"),
}
METRICS = ("ie_tpr_v", "ie_fdr_v", "ie_n_v")
FIXED_MEAN_WEIGHT_METRICS = ("mean_ie_tpr_v", "mean_ie_fdr_v")
SENSITIVITY = {
    **{label: "n_true" for label in GROUPS["sparsity"]},
    **{label: "beta_signal" for label in GROUPS["beta_binary"] + GROUPS["beta_continuous"]},
    **{label: "J" for label in GROUPS["visits"]},
}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    count = 0
    for design in ("equal_weight", "uneven_weight"):
        base = REPO / "res" / "simulation" / "reproduced_results" / design
        for scenario in SCENARIOS:
            groups = ("sparsity", "beta_binary" if scenario.startswith("binary") else "beta_continuous", "visits")
            outdir = (REPO / "res" / "simulation" / "reproduced_results"
                      / "summaries" / design / scenario)
            outdir.mkdir(parents=True, exist_ok=True)
            output = []
            metrics = METRICS + (FIXED_MEAN_WEIGHT_METRICS if design == "uneven_weight" else ())
            for group in groups:
                for label in GROUPS[group]:
                    replicates = read_csv(base / scenario / label / "results.csv")
                    if len(replicates) != 50:
                        raise ValueError(f"Expected 50 replicates for {design}/{scenario}/{label}")
                    row = {"sensitivity": SENSITIVITY[label], "setting": label, "replicates": 50}
                    for metric in metrics:
                        values = np.array([float(rep[metric]) for rep in replicates])
                        row[metric + "_mean"] = float(values.mean())
                        row[metric + "_sd"] = float(values.std(ddof=1))
                    output.append(row)
                    count += 1
            with (outdir / "sensitivity_summary.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=output[0].keys())
                writer.writeheader()
                writer.writerows(output)
    print(f"Wrote 8 LHiMed-only summary tables from {count} settings.")


if __name__ == "__main__":
    main()
