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

### 1. Real-data analysis

The bundled COVID example contains 214 subjects, 3,000 genes, and up to
three visits. Run:

```bash
PYTHONPATH=src python examples/real_data_example.py
```

With seed 2 and 2,000 permutations, the estimated temporal weights are
`[0.0250, 0.6129, 0.3621]`. There are **2 discoveries**:

| Gene ID | Symbol | Weighted alpha | Beta | Raw joint p | BH-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| `ENSG00000183019` | MCEMP1 | 0.4291 | 2.6664 | 0.000500 | 0.004998 |
| `ENSG00000081041` | CXCL2 | 0.3858 | 0.9271 | 0.003998 | 0.019990 |

Gene symbols come from `data/gene_annotations.csv`; the function
returns gene IDs in `selected_mediators`. The script prints estimates and
p-values for each selection.

The example contains the processed 3,000-gene subset of
[GSE212041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212041)
from [LaSalle et al. (2022)](https://doi.org/10.1016/j.xcrm.2022.100779).
Its `mediator_names.csv` lists gene IDs in the mediator order of `M`.
The saved real-data results are in `res/real_data/`, including all-mediator
and selected-mediator CSV files, temporal weights, and a JSON summary.

### 2. Simulation analysis: original J=4 baseline

The example uses the original J=4 baseline data generator's `mean` weight
option, as chosen for this software example. It generates one dataset with
300 subjects, 1,000 mediators, four visits, and **equal true weights**
`(0.25, 0.25, 0.25, 0.25)`. The original runner defaults to its `uneven`
option `(0.1, 0.2, 0.2, 0.5)`; that was the older README setting. This
example then calls the same `LHiMed()` function. Run the continuous version
with:

```bash
PYTHONPATH=src python examples/simulated_data_example.py --family continuous
```

For the binary version, use `--family binary`. Both use 2,000 permutations.
The true weights are used only to generate the data; estimation and inference
use the weights estimated by `LHiMed()`.

The continuous example, seed 42, produced:

```text
True weights:       [0.25, 0.25, 0.25, 0.25]
Estimated weights:  [0.3026, 0.1543, 0.1901, 0.3531]
Selected mediators: M180, M243, M350, M370, M457, M645, M685, M700, M719
Discoveries:        9
Raw joint p-values: 0.000500 to 0.013493 for the selected mediators
BH joint p-values:  0.00137 to 0.01649 for the selected mediators
Power (TPR):        0.90
Realized FDP:       0.00
```

Power and FDP describe this one generated dataset, not an average over
simulation repetitions.
The script writes selected-mediator p-values, true and estimated weights,
and a summary to `res/simulation/`. The included CSV files capture the
completed seed-42 run at the precision printed in its log.

### 3. Analysis of your own data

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
`beta`, and `indirect_effect` hold estimates; `p_alpha`, `p_beta`, and
`p_indirect` hold raw p-values; `p_beta_adjusted` and
`p_indirect_adjusted` hold adjusted p-values. Results follow the mediator
order in `M`.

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
| `w_c` | `1.5` | Complete-visit Stage 1 scalar-test bound; vector test is used |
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
| `p_beta_adjusted`, `p_indirect_adjusted` | BH-adjusted p-values over Stage 2 candidates |
| `bcd_history`, `settings` | Weight-iteration history and run settings |

Untested mediators have beta 0 and p-values 1. Binary coefficients and
products are on the log-odds scale. The raw joint p-value is
`max(p_alpha, p_beta)`; final selection uses its BH-adjusted value.

## Optional command-line use

Save `Y.npy`, `X.npy`, `M.npy`, and `C.npy` in one input directory. If needed,
an explicit `Ji_star.npy` supplies visit counts. An optional
`mediator_names.csv` has one `mediator` column
in mediator-axis order. Run from the software root:

```bash
python src/LHiMed.py --input data --family binary --res_dir res/real_data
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
testing, and BH adjustment. The full manuscript simulation drivers remain
outside this software folder.

The software was verified on continuous and binary outcomes with complete
and unequal visits, and its results were compared with the original
research implementation using the same inputs and seeds. Normal use
requires only this software folder. `requirements.txt` pins the dependency
versions used for verification.
