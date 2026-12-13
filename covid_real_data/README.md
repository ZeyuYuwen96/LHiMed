# COVID real-data example

This example runs the full-case, binary-outcome LHiMed analysis of longitudinal neutrophil expression from [GEO GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041), associated with [LaSalle et al. (2022)](https://doi.org/10.1016/j.xcrm.2022.100779). It includes 214 subjects: 91 severe (A1–A2) and 123 non-severe (A3–A5). Baseline viremia is the exposure, age category is a covariate, and 3,000 genes measured over two or three visits are candidate mediators.

The method uses vector screening, adaptive visit weights, logistic mediator selection, mediator-residual permutation tests, and an indirect-effect intersection-union test. The source needed to run it is bundled in `source_code_from_original/`. See [the data guide](data/README.md) for every input file; the runner uses `data/processed/` by default.

## Run

Install NumPy, pandas, SciPy, scikit-learn, and statsmodels. From this folder:

```bash
python run_covid_full.py --outdir ./results
```

