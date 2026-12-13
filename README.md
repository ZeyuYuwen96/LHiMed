# LHiMed baseline examples

This folder contains two one-seed simulation examples of LHiMed with a measured confounder. The [COVID real-data example](covid_real_data/README.md) is separate.

## Run

Install NumPy, pandas, SciPy, scikit-learn, and statsmodels. From this folder:

```bash
python run_continuous.py
python run_binary.py
```

Each script generates its own data and runs 2,000 permutations by default. The setting has 300 subjects, 1,000 mediators, four visits, and uneven true visit weights `(0.1, 0.2, 0.2, 0.5)`. The scripts print Stage 1, Stage 2, and final indirect-effect results, then save `config.json` and `metrics.csv` under `uneven/continuous/` or `uneven/binary/`.

Use `--outdir <directory>` to change the output location, `--weight-design mean` for equal true weights, or `--dry-run` to inspect the configuration. `--show-results` prints saved metrics. TPR and FDP describe one simulated dataset, not an average across seeds.

The runnable method subset is bundled in `source_code_from_original/`; no files outside this folder are imported.
