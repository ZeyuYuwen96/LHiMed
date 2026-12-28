# LHiMed

LHiMed is Python software for longitudinal high-dimensional mediation
analysis. Give it an outcome (`Y`), exposure (`X`), repeated mediator
measurements (`M`), and one measured confounder (`C`). `LHiMed()` screens
mediators, estimates temporal weights, selects candidates, performs
permutation inference, and returns adjusted mediation p-values.

## Install

Use Python 3.11. From this directory:

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

Run these commands from the software directory. The `PYTHONPATH` setting
makes `from lhimed import LHiMed` available to your Python scripts.

## Input format

All inputs have the same subject order. `n` is the number of subjects, `K`
the number of mediators, and `J` the maximum number of ordered visits.

| Input | Shape | Meaning |
| --- | --- | --- |
| `Y` | `(n,)` | Continuous outcome or binary 0/1 outcome |
| `X` | `(n,)` | Numeric exposure |
| `M` | `(n, K, J)` | Mediator measurements: subject × mediator × visit |
| `C` | `(n,)` or `(n, 1)` | One numeric confounder |
| `Ji_star` | `(n,)`, optional | Explicit observed visit counts when needed |

For unequal visits, put each subject's observed visits first in `M` and fill
every mediator at each unused trailing visit with zero (or `NaN`).
`LHiMed()` infers each subject's visit count from these all-zero or all-`NaN`
visit slices. The shape of `M` supplies only the maximum `J`. If a real
observed visit has all-zero mediator values, pass its counts explicitly as
`Ji_star` to avoid ambiguity. Counts must be integers from 1 to `J`, with
at least one subject reaching `J`. Internal gaps are unsupported. The
unequal-visit method uses global weights without renormalizing within
subjects.

## Usage

### Real-data analyses

#### COVID-19

The bundled COVID example contains 214 subjects, 3,000 genes, and up to
three visits. Run:

```bash
PYTHONPATH=src python examples/real_data/covid/run_covid.py
```

With seed 2 and 2,000 permutations, the estimated temporal weights are
`[0.0250, 0.6129, 0.3621]`. There are **2 discoveries**:

| Gene ID | Symbol | Weighted alpha | Beta | Raw joint p | BH-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| `ENSG00000183019` | MCEMP1 | 0.4291 | 2.6664 | 0.000500 | 0.004998 |
| `ENSG00000081041` | CXCL2 | 0.3858 | 0.9271 | 0.003998 | 0.019990 |

Gene symbols come from `data/real_data/covid/gene_annotations.csv`; the function
returns gene IDs in `selected_mediators`. The script prints estimates and
p-values for each selection.

The COVID analysis uses the processed 3,000-gene subset of
[GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041)
from [LaSalle et al. (2022)](https://doi.org/10.1016/j.xcrm.2022.100779).
Its `data/real_data/covid/mediator_names.csv` lists gene IDs in the mediator order of `M`.
The saved COVID results are in `res/real_data/covid/`, including all-mediator
and selected-mediator CSV files, temporal weights, and a JSON summary.

#### SLE

We applied LHiMed to a longitudinal study of 158 pediatric patients with
systemic lupus erythematosus (SLE) followed for up to four years. Blood
transcriptomic and clinical data are from [GEO GSE65391](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65391).
Gene expression was measured using the Illumina HumanHT-12 V4.0 Expression
BeadChip. The 43,799 probes were mapped to 19,329 gene identifiers; expression
values were averaged when multiple probes mapped to the same gene. Of the
resulting gene-level features, 16,308 were annotated as human protein-coding
genes and retained.

For longitudinal mediation analysis, we included 131 subjects with at least
two observed visits. Of these, 20 had two visits, 16 had three, 11 had four,
18 had five, and 66 had six or more. To cap each subject at six visits, we
selected visits at approximately equally spaced quantiles across that
subject's available visits. Treatment intensity was the exposure,
longitudinal gene-expression trajectories were candidate mediators, and
change in SLE Disease Activity Index (SLEDAI) score from the first to last
visit was the outcome. Age was included as a covariate in both the mediator
and outcome models. We selected the 3,000 genes with the highest expression
variance across subjects and visits for mediation analysis.

The processed inputs are in `data/real_data/sle/`: `X.npy` (exposure),
`M.npy` (131 subjects × 3,000 mediators × up to 6 visits), `C.npy` (age), and
`Y.npy` (SLEDAI change). Missing visits are stored as trailing all-zero
slices in `M.npy`, so the runner infers each subject's observed visit count
from `M`. Mediator annotations are in `mediator_features.csv`; subject and
mediator orders align across files. LHiMed identified eight genes:
**CXCL10, MMP9, RAP1GAP, BTLA, CAMP, CA4, RSAD2, and ANKRD22**. The archived
outputs are in `res/real_data/sle/`: `selected_mediators.csv` contains the
eight selected genes, and `indirect_effect_results.csv` contains results for
all 3,000 analyzed mediators.

The SLE runner is `examples/real_data/sle/run_sle.py`. Run it with its
original seed 2 and 2,000 permutations:

```bash
python examples/real_data/sle/run_sle.py
```

It writes to `res/real_data/sle/reproduced/` without replacing the archived
outputs. The COVID and SLE code, inputs, and results are parallel directories
under `examples/real_data/`, `data/real_data/`, and `res/real_data/`.

### Quick simulated-data example

This optional example runs one J=4 dataset through the public `LHiMed()` API
to demonstrate how to call the method. It is not the manuscript simulation;
the full 72-setting, 50-seed simulation is documented below under
“Reproduce the LHiMed simulation results.”

Run the continuous example with:

```bash
PYTHONPATH=src python examples/simulated_data_example.py --family continuous
```

For a binary outcome, change the argument to `--family binary`. The script
writes its one-dataset example outputs to `res/simulation/example/`; these
are separate from the manuscript simulation summaries in `res/simulation/`.

### Apply LHiMed to your data

```python
from lhimed import LHiMed

fit = LHiMed(
    Y=Y, X=X, M=M, C=C,
    family="binary",            # or "continuous"
    mediator_names=gene_ids,   # optional; one name per mediator
)
print(fit["selected_mediators"])
print(fit["temporal_weights"])
print(fit["p_indirect_adjusted"])
```

The function returns a dictionary. `selected_mediators` gives the final
names, `selected_indices` their zero-based positions, and
`temporal_weights` the estimated visit weights. `alpha`, `alpha_weighted`,
`beta`, and `indirect_effect` hold estimates. `p_alpha` and `p_beta` are raw
component p-values; `p_indirect` is their raw joint p-value, calculated as the
maximum of the raw Stage 1 and Stage 2 p-values.
`p_indirect_adjusted` holds the final BH-adjusted joint p-value across Stage 2
candidates. Stage 2 p-values are not
BH-adjusted separately. Results follow the mediator order in `M`.

The number of subjects, mediators, and maximum visits are read from the
shapes of `Y`, `M`, and the other inputs. For unequal visits, pass `Ji_star`
when visit counts cannot be inferred from trailing padding. The function
returns selected mediators, effect estimates, adjusted p-values, and temporal
weights; simulation power and false-discovery metrics require known simulated
truth and are calculated by the simulation example and full simulation code.

## Arguments and defaults

`LHiMed()` takes `Y`, `X`, `M`, `C`, and optional `Ji_star`, plus:

| Argument | Default | Meaning |
| --- | --- | --- |
| `family` | `continuous` | `continuous` or `binary` |
| `mediator_names` | `M0`, `M1`, ... | Unique names in mediator-axis order |
| `q` | `0.05` | Final BH level |
| `seed` | `None` | Uses 42 for complete visits, 2 for unequal visits |
| `cv` | `5` | Cross-validation folds |
| `permutations` | `None` | Uses 2,000 except unequal continuous (500) |
| `n_pilot` | `50` | Complete-visit Stage 1 pilot count |
| `bcd_iters` | `30` | Maximum temporal-weight updates |
| `bcd_tol` | `None` | Uses `1e-4` except unequal binary (`1e-3`) |
| `logit_c_min/max/num` | `None` | Logistic grid: `(0, 2, 10)` complete, `(-2, 4, 25)` unequal binary, `(-1, 2, 10)` unequal continuous |
| `stage2_max_refit` | `10` | Unequal-visit logistic refit cap |
| `verbose` | `False` | Print unequal-visit diagnostics |

The unequal-visit paths fix Stage 1 pilot behavior internally. The unequal
binary path fixes Stage 1 at `0.05/K`; complete visits and unequal
continuous outcomes use `q/K`. Unequal continuous also fixes Stage 2 at
five folds and a 50-mediator refit cap. Temporal weights sum to one and
have a lower bound of 0.025. Permutations use `seed + 2024`; Stage 2
selection uses `seed + 9999`.

## Output details

| Key | Meaning |
| --- | --- |
| `selected_indices`, `selected_mediators` | Final selected mediators; indices start at zero |
| `screened_indices`, `candidate_indices` | Stage 1 screen and Stage 2 selection |
| `temporal_weights` | Estimated length-`J` visit-weight vector |
| `alpha`, `alpha_weighted` | `K × J` exposure-to-mediator coefficients and their weighted value |
| `beta` | Mediator-to-outcome coefficients on the weighted-mediator scale |
| `indirect_effect` | `alpha_weighted * beta` |
| `p_alpha`, `p_beta`, `p_indirect` | Raw vector-alpha, permutation-beta, and joint p-values |
| `p_indirect_adjusted` | Final BH-adjusted joint p-value across Stage 2 candidates |
| `bcd_history`, `settings` | Weight-iteration history and run settings |

Untested mediators have beta 0 and p-values 1. Binary coefficients and
products are on the log-odds scale. The raw joint p-value is
`max(p_alpha, p_beta)`; final selection applies BH once to these raw joint
p-values across the Stage 2 candidate set.

## Optional command-line use

Save `Y.npy`, `X.npy`, `M.npy`, and `C.npy` in one input directory. If needed,
an explicit `Ji_star.npy` supplies visit counts. An optional
`mediator_names.csv` has one `mediator` column
in mediator-axis order. Run from the software root:

```bash
python src/LHiMed.py --input data/real_data/covid --family binary --res_dir res/real_data/covid/reproduced
```

This writes `mediator_results.csv`, `selected_mediators.csv`,
`temporal_weights.csv`, and `summary.json`. Choose another `--res_dir`
for your analysis.

## Method and verification

The public function in `src/lhimed/api.py` uses bundled validated Python
routines for complete visits, unequal binary outcomes, and unequal
continuous outcomes. It performs vector-alpha testing and Bonferroni
screening, temporal-weight estimation, outcome-model mediator selection,
fixed-selection mediator-residual permutation tests, joint-significance
testing, and BH adjustment. The manuscript simulation drivers and their
exact 50-seed manifests are in `simulation/` and `data/simulation/`.

The software was verified on continuous and binary outcomes with complete
and unequal visits, and its results were compared with the original
research implementation using the same inputs and seeds. Normal use
requires only this software folder. `requirements.txt` pins the dependency
versions used for verification.

## Reproduce the LHiMed simulation results

The manuscript's LHiMed simulation grid has **72 settings × 50 seeds**:
binary or continuous outcome, with or without a measured confounder, equal
or uneven true temporal weights, and nine settings for each combination.
Those nine settings vary the number of true mediators, beta signal strength,
or visits. The reported visit counts are **J = 2, 4, and 10**. Equal DGP
weights are `1/J` at each visit. Uneven DGP weights are `(0.2, 0.8)` for
J=2, `(0.1, 0.2, 0.2, 0.5)` for J=4, and
`(0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.13, 0.14, 0.17)` for J=10.

`data/simulation/settings.csv` lists the 72 settings, and
`data/simulation/seed_manifest.csv` lists all 3,600 replicate seeds. The
per-setting manifests used directly by the runner are under
`data/simulation/<weight design>/seed_manifests/`. The published metric
summaries are in
`res/simulation/<weight design>/<scenario>/sensitivity_summary.csv`.
Each CSV contains all nine settings for that outcome/confounder/weight
scenario, with a `sensitivity` column identifying the sample-size, signal
strength, or visit-count analysis. Per-seed replicate rows and intermediate
DGP archives are generated locally and are not part of the published result
tables. The large generated `X, M, C, Y` arrays are not stored in Git.

Use Python 3.11 and the versions in `simulation/requirements.txt` for the
closest numerical reproduction. From the repository root:

```bash
python -m pip install -r simulation/requirements.txt
python simulation/verify_published.py
python simulation/run_lhimed.py --weights equal --outcome binary --confounder yes --dry-run
python simulation/run_lhimed.py --weights equal --outcome binary --confounder yes
```

The last command reruns nine settings, each with 50 seeds and 2,000
permutations. `--weights unequal`, `--outcome continuous`, and
`--confounder no` select other groups. `--all` reruns all 72 settings
sequentially. `simulation/run_setting.py --design equal_weight --task-id 0`
runs just one setting. On SLURM, submit this command as an array with task
IDs 0–35 for each weight design. Each task runs one setting with its saved
50-seed manifest.

Rerun outputs go to the ignored `res/simulation/reproduced_results/`
directory. After rerunning the full grid, regenerate the combined summaries
and compare their metrics with the published files:

```bash
python simulation/run_lhimed.py --all
python simulation/summarize_lhimed.py
python simulation/verify_published.py --compare-reproduced
```

The final LHiMed power and FDR columns are `ie_tpr_v` and `ie_fdr_v`;
`mean_ie_tpr_v` and
`mean_ie_fdr_v` are the fixed-mean-weight comparison. The saved results and
seeds were checked against the final analysis archive, and a fresh
72-setting rerun matched all 3,600 LHiMed replicate rows. This repository
contains LHiMed simulation results only; benchmark curves in the manuscript
come from separately reported methods.
