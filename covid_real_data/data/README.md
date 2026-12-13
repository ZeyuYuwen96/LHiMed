# Data files

The neutrophil expression data and study metadata come from [GEO accession GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041), associated with [LaSalle et al. (2022), *Cell Reports Medicine* 3:100779](https://doi.org/10.1016/j.xcrm.2022.100779). The example runs directly from `processed/`; `raw_geo/` and `extracted/` document the source and preparation.

## `processed/` — analysis inputs

These files are read by `run_covid_full.py`. Arrays share the same 214-subject order; gene labels follow the second axis of `M_K3000_J3.npy`.

| File | What it is |
| --- | --- |
| `X.npy` | Baseline viremia exposure, coded 0–2. |
| `C.npy` | Age-category covariate, coded 1–5. |
| `Y_binary_severe_J3.npy` | Severity outcome: 1 for A1–A2, 0 for A3–A5. |
| `M_K3000_J3.npy` | `log2(TPM + 1)` mediator array: 214 subjects × 3,000 genes × up to 3 visits. |
| `Ji_star_J3.npy` | Number of observed visits (2 or 3) per subject; identifies zero-padded third visits. |
| `M_K3000_features.csv` | Gene IDs and symbols in the mediator array's gene order. |
