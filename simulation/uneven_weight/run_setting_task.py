#!/usr/bin/env python3
"""Run one of 36 uneven-weight simulation settings with constrained weights."""

import argparse
import os
from pathlib import Path

import pandas as pd

import sensitivity_runner as sensitivity


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = REPO / "res" / "simulation" / "reproduced_results" / "uneven_weight"
SAVED_SEEDS = REPO / "data" / "simulation" / "uneven_weight" / "seed_manifests"
SCENARIOS = ("binary_noC", "binary_withC", "continuous_noC", "continuous_withC")
SETTINGS = (
    ("t1_scale_5_3_3", 1),
    ("t1_scale_10_6_6", 1),
    ("t1_scale_20_12_12", 1),
    ("t2_beta_0.6_0.6", 2),
    ("t2_beta_0.8_0.8", 2),
    ("t2_beta_1.0_1.0", 2),
    ("t3_visit_2", 3),
    ("t3_visit_4", 3),
    ("t3_visit_10", 3),
)


def configure(args, scenario):
    args.dgp_weight = "uneven"
    args.perm_B = 2000
    args.R = 50
    args.q = 0.05
    args.logit_c_min = 0.0
    args.logit_c_max = 2.0
    args.logit_c_num = 10
    if scenario.startswith("continuous"):
        args.y_type = "continuous"
        args.alpha_min = args.alpha_max = 0.2
        args.beta_min = args.beta_max = 0.3
        args.table2_beta_grid = [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)]
    else:
        args.y_type = "binary"
        args.alpha_min = args.alpha_max = 0.2
        args.beta_min = args.beta_max = 1.0
        args.table2_beta_grid = [(0.6, 0.6), (0.8, 0.8), (1.0, 1.0)]
    if scenario.endswith("noC"):
        args.delta_min = args.delta_max = args.gamma_c = 0.0
    else:
        args.delta_min, args.delta_max, args.gamma_c = 0.1, 0.3, 0.5
    return args


def run(scenario, setting_index):
    label, table = SETTINGS[setting_index]
    # The continuous grid uses 0.1, 0.2, 0.3 in Table 2.
    if scenario.startswith("continuous") and table == 2:
        label = label.replace("0.6", "0.1").replace("0.8", "0.2").replace("1.0", "0.3")
    outdir = RESULTS / scenario
    outdir.mkdir(parents=True, exist_ok=True)
    sensitivity.OUTPUT_BASE_DIR = str(outdir)
    original_default_args = sensitivity.default_args
    sensitivity.default_args = lambda: configure(original_default_args(), scenario)

    args = sensitivity.default_args()
    args.replicate_seed_tag = "independent_withC_20261212" if scenario.endswith("withC") else None
    args.n_true, args.n_alpha_only, args.n_beta_only, args.J = 10, 6, 6, 4
    baseline_key = sensitivity.sparsity_key(args)
    baseline_dgp_seed = sensitivity.make_dgp_seed(args, baseline_key)
    fixed_dgp = None
    if table == 1:
        _, _, n_true, n_ao, n_bo = label.split("_")
        args.n_true, args.n_alpha_only, args.n_beta_only = int(n_true), int(n_ao), int(n_bo)
        seed_key = sensitivity.sparsity_key(args)
        dgp_seed = sensitivity.make_dgp_seed(args, seed_key)
    else:
        fixed_dgp = sensitivity.make_fixed_dgp(args, seed=baseline_dgp_seed)
        seed_key, dgp_seed = baseline_key, baseline_dgp_seed
        if table == 2:
            value = float(label.split("_")[2])
            args.beta_min = args.beta_max = value
        else:
            args.J = int(label.rsplit("_", 1)[1])

    print(f"scenario={scenario} setting={label} R={args.R} perm_B={args.perm_B}", flush=True)
    print(f"method={sensitivity.method.__file__} floor={sensitivity.method.WEIGHT_FLOOR}", flush=True)
    print(f"cores={args.n_cores} output={outdir}", flush=True)
    args.dataset_root = str(outdir)
    args.saved_seeds = str(SAVED_SEEDS / scenario / label / "replicate_seeds.csv")
    row = sensitivity.run_setting(
        args, label, table, fixed_dgp=fixed_dgp,
        seed_key=seed_key, dgp_seed=dgp_seed,
    )
    rows_dir = outdir / "rows"
    rows_dir.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(rows_dir / f"{label}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--setting-index", type=int, choices=range(9), required=True)
    cli = parser.parse_args()
    run(cli.scenario, cli.setting_index)
