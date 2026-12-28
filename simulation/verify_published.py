#!/usr/bin/env python3
"""Check saved seeds and optionally compare regenerated metrics with published summaries."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SCENARIOS = ("binary_noC", "binary_withC", "continuous_noC", "continuous_withC")
DESIGNS = ("equal_weight", "uneven_weight")
BINARY_SETTINGS = (
    "t1_scale_5_3_3", "t1_scale_10_6_6", "t1_scale_20_12_12",
    "t2_beta_0.6_0.6", "t2_beta_0.8_0.8", "t2_beta_1.0_1.0",
    "t3_visit_2", "t3_visit_4", "t3_visit_10",
)
CONTINUOUS_SETTINGS = (
    "t1_scale_5_3_3", "t1_scale_10_6_6", "t1_scale_20_12_12",
    "t2_beta_0.1_0.1", "t2_beta_0.2_0.2", "t2_beta_0.3_0.3",
    "t3_visit_2", "t3_visit_4", "t3_visit_10",
)
METRICS = ("ie_tpr_v", "ie_fdr_v", "ie_n_v")
FIXED_MEAN_WEIGHT_METRICS = ("mean_ie_tpr_v", "mean_ie_fdr_v")


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def stable_seed(*parts, base=42):
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + base) % (2**31 - 1)


def expected_seeds(scenario, label):
    n_true, n_alpha, n_beta = (10, 6, 6)
    if label.startswith("t1_scale_"):
        n_true, n_alpha, n_beta = map(int, label.split("_")[2:])
    family = scenario.split("_")[0]
    key = (family, n_true, n_alpha, n_beta, 0.2, 0.2)
    tag = ("independent_withC_20261212",) if scenario.endswith("withC") else ()
    first = stable_seed("rep_chain", *key, *tag)
    return np.random.default_rng(first).integers(0, 2**31, size=50).tolist()


def close(a, b):
    return np.isclose(float(a), float(b), rtol=1e-9, atol=1e-9, equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-reproduced", action="store_true",
        help="also compare all regenerated per-seed results with the published metric summaries",
    )
    args = parser.parse_args()
    settings = 0
    for design in DESIGNS:
        for scenario in SCENARIOS:
            labels = BINARY_SETTINGS if scenario.startswith("binary") else CONTINUOUS_SETTINGS
            manifest_root = REPO / "data" / "simulation" / design / "seed_manifests" / scenario
            summary_path = (REPO / "res" / "simulation" / design / scenario
                            / "sensitivity_summary.csv")
            summary_rows = rows(summary_path)
            summary = {row["setting"]: row for row in summary_rows}
            assert len(summary_rows) == 9 and set(summary) == set(labels), (design, scenario, "summary settings")
            metrics = METRICS + (
                FIXED_MEAN_WEIGHT_METRICS if design == "uneven_weight" else ()
            )
            for label in labels:
                manifest = rows(manifest_root / label / "replicate_seeds.csv")
                seeds = [int(row["seed"]) for row in manifest]
                assert [int(row["replicate"]) for row in manifest] == list(range(1, 51))
                assert len(set(seeds)) == 50 and seeds == expected_seeds(scenario, label)
                published = summary[label]
                assert int(published["replicates"]) == 50
                if args.compare_reproduced:
                    result_path = (REPO / "res" / "simulation" / "reproduced_results"
                                   / design / scenario / label / "results.csv")
                    result = rows(result_path)
                    assert len(result) == 50, (design, scenario, label, "replicates")
                    for metric in metrics:
                        values = np.array([float(rep[metric]) for rep in result])
                        assert close(values.mean(), published[metric + "_mean"]), (design, scenario, label, metric, "mean")
                        assert close(values.std(ddof=1), published[metric + "_sd"]), (design, scenario, label, metric, "sd")
                settings += 1
            if args.compare_reproduced:
                reproduced_path = (
                    REPO / "res" / "simulation" / "reproduced_results" / "summaries"
                    / design / scenario / "sensitivity_summary.csv"
                )
                reproduced_rows = rows(reproduced_path)
                reproduced = {row["setting"]: row for row in reproduced_rows}
                assert len(reproduced_rows) == 9 and set(reproduced) == set(labels), (
                    design, scenario, "reproduced summary settings"
                )
                for label in labels:
                    for metric in metrics:
                        for statistic in ("mean", "sd"):
                            key = f"{metric}_{statistic}"
                            assert close(reproduced[label][key], summary[label][key]), (
                                design, scenario, label, metric, statistic,
                                "summary comparison"
                            )
    suffix = " and regenerated summaries/replicate metrics" if args.compare_reproduced else " and published summary tables"
    print(f"Verified saved seed manifests{suffix} for {settings} settings.")


if __name__ == "__main__":
    main()
