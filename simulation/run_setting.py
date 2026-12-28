#!/usr/bin/env python3
"""Run one reported LHiMed simulation setting with its 50 saved seeds."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCENARIOS = ("binary_noC", "binary_withC", "continuous_noC", "continuous_withC")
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


def run(design, task_id, dry_run=False):
    if not 0 <= task_id < 36:
        raise ValueError("task_id must be 0..35")
    scenario = SCENARIOS[task_id // 9]
    setting_index = task_id % 9
    setting = (BINARY_SETTINGS if scenario.startswith("binary") else CONTINUOUS_SETTINGS)[setting_index]
    design_dir = HERE / design
    seed_file = REPO / "data" / "simulation" / design / "seed_manifests" / scenario / setting / "replicate_seeds.csv"
    with seed_file.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 50 or [int(row["replicate"]) for row in rows] != list(range(1, 51)):
        raise ValueError(f"Expected 50 ordered saved seeds in {seed_file}")
    print(f"design={design} scenario={scenario} setting={setting} "
          f"task_id={task_id} seeds=50 first_seed={rows[0]['seed']}", flush=True)
    if not dry_run:
        subprocess.run([sys.executable, "-u", "run_setting_task.py", "--scenario", scenario,
                        "--setting-index", str(setting_index)], cwd=design_dir, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=("equal_weight", "uneven_weight"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.design, args.task_id, args.dry_run)
