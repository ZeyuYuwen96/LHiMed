#!/usr/bin/env python3
"""Run the reported LHiMed settings using their exact 50-seed manifests."""

import argparse

from run_setting import BINARY_SETTINGS, CONTINUOUS_SETTINGS, SCENARIOS, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run all 72 settings (the default with no filters)")
    parser.add_argument("--weights", choices=("equal", "unequal", "both"), default="both")
    parser.add_argument("--outcome", choices=("binary", "continuous", "both"), default="both")
    parser.add_argument("--confounder", choices=("yes", "no", "both"), default="both")
    parser.add_argument("--setting", help="Optional setting label, such as t3_visit_4")
    parser.add_argument("--dry-run", action="store_true", help="List selected settings without running")
    args = parser.parse_args()
    if args.all and (args.weights != "both" or args.outcome != "both" or
                     args.confounder != "both" or args.setting):
        parser.error("--all cannot be combined with filters")
    designs = ("equal_weight", "uneven_weight")
    for design in designs:
        requested_design = {"equal": "equal_weight", "unequal": "uneven_weight"}.get(args.weights)
        if requested_design is not None and design != requested_design:
            continue
        for scenario_index, scenario in enumerate(SCENARIOS):
            if args.outcome != "both" and not scenario.startswith(args.outcome):
                continue
            if args.confounder != "both" and scenario.endswith("withC") != (args.confounder == "yes"):
                continue
            labels = BINARY_SETTINGS if scenario.startswith("binary") else CONTINUOUS_SETTINGS
            for setting_index, label in enumerate(labels):
                if args.setting and label != args.setting:
                    continue
                run(design, scenario_index * 9 + setting_index, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
