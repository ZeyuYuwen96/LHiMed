# COVID real-data example

This example runs the full-case, binary-outcome LHiMed analysis of longitudinal neutrophil expression from [GEO GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041), associated with [LaSalle et al. (2022)](https://doi.org/10.1016/j.xcrm.2022.100779). It includes 214 subjects: 91 severe (A1–A2) and 123 non-severe (A3–A5). Baseline viremia is the exposure, age category is a covariate, and 3,000 genes measured over two or three visits are candidate mediators.

The method uses vector screening, adaptive visit weights, logistic mediator selection, mediator-residual permutation tests, and an indirect-effect intersection-union test. The source needed to run it is bundled in `source_code_from_original/`. See [the data guide](data/README.md) for every input file; the runner uses `data/processed/` by default.

## Run

Install NumPy, pandas, SciPy, scikit-learn, and statsmodels. From this folder:

```bash
python run_covid_full.py --outdir ./results
```

Defaults: seed 2, five-fold cross-validation, 2,000 permutations, and FDR level 0.05. Use `--data-dir <directory>` for different prepared arrays. `--perm-B 0` is a quick check that skips the final permutation inference.

The run writes `run_summary.json`, `estimated_weight.csv`, `bcd_history.csv`, `stage1_alpha_screen.csv`, `stage2_beta_results.csv`, and `indirect_effect_results.csv` to the output directory. In the final table, `ie_selected` marks genes passing the indirect-effect test. `IE_hat` uses the estimated visit weights; the alpha p-value comes from the vector test.
