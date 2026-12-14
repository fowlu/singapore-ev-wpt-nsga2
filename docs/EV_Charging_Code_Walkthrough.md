# EV charging research code: a guided walkthrough

This guide follows the actual code archived in `NSGA2_20_Seed_Results.zip`, under `reproducible_project/code/`. The six Python research scripts, model and input CSVs are unchanged in the accompanying code package. This guide is new explanatory material.

The archived code implements NSGA-II itself using NumPy. It does not import pymoo. Its job is to compare a search using an ExtraTrees approximation with a search using the analytical WPT model directly, then verify both final populations analytically.

## 1. What to open and how to run it

Extract the ZIP and open a terminal in its `code` folder. Keep the `data` and `models` subfolders next to the Python scripts.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn joblib
.\.venv\Scripts\python.exe run_nsga.py --help
```

| Command | Meaning |
|---|---|
| `python -m venv .venv` | Runs Python's environment-creation module and creates an isolated environment in `.venv`. |
| `.\.venv\Scripts\python.exe` | Explicitly selects that environment's interpreter; activation is unnecessary. |
| `-m pip install ...` | Runs that interpreter's package installer. NumPy handles arrays; pandas reads/writes tables; SciPy supplies elliptic integrals; scikit-learn supplies the saved estimator's class; joblib loads it. |
| `run_nsga.py` | Executes the experiment runner. |
| `--help` | Prints the command-line interface and exits before running an experiment. |

The archive does not record a complete pinned training environment. The installation command above names the required packages; it is not a guarantee that today's versions reproduce the saved model. Scikit-learn does not support loading saved models across arbitrary version changes. If loading fails or emits a version warning, recover the original training environment rather than treating a new environment as equivalent. See the official [model-persistence documentation](https://scikit-learn.org/stable/model_persistence.html).

For a small learning run:

```powershell
.\.venv\Scripts\python.exe run_nsga.py --pop 12 --gen 2 --seed 0 --exact-only --output-dir demo_exact
```

This is only a smoke run, not a reproduction of the reported experiment or a convergence test. Use a population of at least two: the initialization explicitly fills rows 0 and 1.

For the archived 20-seed settings:

```powershell
.\.venv\Scripts\python.exe run_nsga.py --pop 60 --gen 25 --seeds 20 --output-dir results_20seed_ml
.\.venv\Scripts\python.exe run_nsga.py --pop 60 --gen 25 --seeds 20 --exact-only --output-dir results_20seed_exact
```

| Option | Exact effect in this runner |
|---|---|
| `--pop 60` | Keeps 60 candidates in each generation. |
| `--gen 25` | Runs 25 offspring-generation/selection cycles after initialization. |
| `--seeds 20` | Takes the first 20 entries of `SEEDS`, which are 0–19. Runs them sequentially. |
| `--seed 0` | Runs only seed 0; takes precedence over `--seeds`. |
| `--exact-only` | Skips loading the ML model and uses analytical WPT calculations throughout evolution. |
| `--output-dir ...` | Chooses where CSV results are written. Relative paths are resolved from the terminal's current directory. |
| `--quiet` | Suppresses periodic generation messages; the runner still prints its final seed summaries. |

Do not omit the population/generation flags when reproducing the pilot: `config.py` defaults to 200 individuals and 300 generations. Omitting both seed options runs the configured 20 seeds. The service radius is configured as 8 km; it is not a command-line option.

## 2. How the files connect

| File | Responsibility |
|---|---|
| `config.py` | Paths, bounds, assumptions, processor settings and search defaults. |
| `wpt_model.py` | Analytical mutual inductance, circuit currents, power and efficiency. |
| `processor_model.py` | Processor latency, power and energy estimates. |
| `problem.py` | Converts each candidate into four objectives and a total constraint violation. |
| `nsga2_core.py` | Initializes candidates, selects parents, creates children and selects survivors. |
| `run_nsga.py` | Loads files, interprets options, runs seeds, rechecks results and exports CSVs. |
| `models/wpt_surrogate.joblib` | Previously trained estimator and supporting bundle. |
| `models/wpt_surrogate_metadata.json` | Human-readable feature names, target names, margins and training metadata. The runner does not read this JSON; it loads the joblib bundle. |
| `data/processed/*.csv` | Demand points, candidate sites and the demand-to-candidate distance matrix. |

Execution order: runner loads data/model → constructs `IntegratedProblem` → calls `run` → problem evaluates each population using WPT and processor models → NSGA-II selects successive populations → runner reevaluates the final population analytically → CSVs are saved.

## 3. Python syntax used throughout

| Expression | Meaning in this code |
|---|---|
| `import numpy as np` | Imports NumPy under the short name `np`. |
| `from config import *` | Imports public configuration names. This also brings `Path` into the runner; the runner relies on that indirect import. |
| `def name(...):` | Defines a function; its body runs when called. |
| `class IntegratedProblem:` | Defines the object holding data, variable bounds and evaluation methods. |
| `self` | The current instance of that class. |
| `x = ...` | Assigns a value; `==` compares two values. |
| `a, b = function()` | Unpacks a returned sequence into separate variables. |
| `return ...` | Sends results back to the caller. |
| `if`, `else`, `for`, `while` | Conditional execution, alternative branch, finite iteration and repeated iteration. |
| `[]`, `{}` | Lists/indexing and dictionaries, depending on context. |
| `X[:, 0]` | Column 0 for every row. Indices start at zero. |
| `X[ids]` | Selects the rows listed in `ids`. |
| `X[:, :8]` | All rows, columns 0–7. The end of a slice is excluded. |
| `X.copy()` | Makes a separate array so changing children does not accidentally change their parents. |
| `np.asarray(x, float)` | Converts data to a floating-point array. |
| `np.where(condition)` | Finds matching positions; with three arguments it chooses values conditionally. |
| `np.clip(x, low, high)` | Limits values to a range. |
| `np.maximum(x, 0)` | Replaces negative entries with zero. |
| `np.rint(x)` / `.astype(int)` | Rounds to the nearest integer / converts the array type. |
| `np.abs`, `np.sqrt` | Absolute value and square root, applied elementwise. |
| `.sum(axis=1)` | Adds across columns separately for each row. |
| `np.all`, `np.any` | Tests whether every condition or at least one condition holds. |
| `np.vstack([A, B])` | Joins matrices vertically, adding rows. |
| `np.concatenate(...)` | Joins arrays along an existing axis. |
| `1e-6`, `1e-12` | Scientific notation: one millionth and one trillionth. |
| `**` | Exponentiation, so `vdd**2` means voltage squared. |
| `f'...{seed:02d}...'` | Inserts a two-digit seed, such as `00`, into text. |
| `if __name__ == '__main__':` | Calls `main()` when this file is executed directly, not merely imported. |

## 4. The 60 decision variables

Each row of `X` is one proposed system configuration; a population is a matrix of these rows.

| Columns | Variables | Representation |
|---|---|---|
| 0–6 | WPT frequency, primary/secondary inductance, gap, x/y offsets, tilt | Seven continuous quantities. |
| 7 | Processor supply voltage | Continuous. |
| 8 | Processor frequency index | Integer 0–3, mapping to 40/80/160/240 MHz. |
| 9 | Core count | Integer 1 or 2. |
| 10–59 | Activation of 50 charging sites | Binary: 1 means active. |

There is one shared set of WPT/processor design parameters per candidate network, not independently optimized parameters for every site. The site coordinates come from the input data; the optimizer selects sites rather than moving them.

## 5. `config.py`: definitions and saved settings

`Path(__file__).resolve().parent` locates the script's directory. Expressions such as `ROOT / 'data'` construct paths; the slash here is a path operator, not arithmetic division. `mkdir(parents=True, exist_ok=True)` creates folders and missing parents without failing merely because they already exist. Importing this configuration therefore creates its standard output/data directories.

The geographic constants set 50 candidate sites and an 8 km service radius. The demand assumptions include 26,339 EVs and a 2% simultaneous fraction. The evaluator actually obtains total peak demand from the input CSV, so editing these constants alone does not regenerate that CSV.

WPT constants define design bounds, resistances, supply, coil radii/turns, conversion efficiencies and the minimum output power. CPU constants define workload counts, cycles per instruction, parallel efficiency and latency limits. `NODE_CAPACITY_VEHICLES = 30` is an assumed concurrent capacity, not a measured station capacity.

`SEEDS = list(range(20))` constructs integers 0 through 19. `save_config()` builds a nested dictionary and writes it as indented JSON. The runner subsequently updates the stored population, generations and seeds to reflect CLI overrides.

Some configuration entries are not enforced as independent constraints in this version. In particular, the capacitance ranges and resonance tolerance are recorded, but the evaluator computes exact-resonance capacitances from frequency and inductance. The daily-distance/session-energy assumptions are secondary calculations, not the four NSGA-II objectives.

## 6. `wpt_model.py`: analytical WPT calculations

### `mutual_inductance(...)`

1. `MU0 = 4e-7*np.pi` sets the magnetic permeability constant used by the model.
2. `np.asarray` enables the same calculation to process an entire population.
3. `np.deg2rad(theta_deg)` converts tilt from degrees to radians for trigonometry.
4. `z = sqrt(gap**2 + dx**2 + dy**2)` forms an effective separation, with a small positive floor to avoid a singular zero separation.
5. `modulus` and `m = modulus**2` construct the elliptic-integral arguments. `np.clip` avoids evaluating the upper singular endpoint.
6. `ellipk(m)` and `ellipe(m)` compute complete elliptic integrals, not machine-learning predictions.
7. `M0 = ...` estimates mutual inductance for circular coils using that formula and the two turn counts.
8. `rho` calculates lateral offset magnitude. `lateral` and `cos(th)**2` apply smooth offset/tilt corrections.
9. `return M0*lateral*tilt` returns the corrected mutual-inductance estimate in henries.

The lateral and tilt corrections are approximations. Analytically rechecking against this model does not validate the approximation against real coils.

### `ss_metrics(...)`

`w = 2*np.pi*f_hz` converts ordinary frequency to angular frequency. `Z1` and `Z2` construct primary/secondary impedances. Python's `1j` is the imaginary unit, allowing resistance and reactance in one complex number. `det = Z1*Z2 + (w*M)**2` is the denominator from the coupled-circuit solution. `I1` and `I2` then calculate complex RMS currents.

`np.conj(I1)` conjugates primary current; taking `np.real(vin_rms*np.conj(I1))` extracts real input power. `np.abs(I2)**2*rl` calculates load power. `np.divide(..., where=Pin>0)` avoids invalid division by nonpositive input power. Multiplication by inverter and rectifier efficiencies produces the modeled end-to-end efficiency; clipping limits it to 0–1.

The `Ma`, `Ia1`, `Ia2`, `Pina`, `Pla` and `etaa` statements repeat the electrical calculation with zero offset and tilt to evaluate the aligned condition. `fr1`, `fr2` and `delta` calculate resonant frequencies and their relative mismatch. The returned dictionary also contains `k = M/sqrt(L1*L2)`, the coupling coefficient. Not every returned quantity becomes an enforced constraint in `problem.py`.

## 7. `processor_model.py`: latency, power and energy

`metrics` handles one configuration; `vectorized` performs equivalent calculations on population arrays and additionally returns the modeled minimum operating voltage.

| Calculation | Purpose |
|---|---|
| `sum(WORKLOAD.values()) * workload_factor` | Adds assumed instruction counts and scales them for the candidate's workload. |
| `cycles = instr * CYCLES_PER_INSTRUCTION` | Converts instructions to processor cycles. |
| `parallel = 1` or `0.80*2` | Assumes effective speedup of 1 for one core or 1.6 for two cores. |
| `t = cycles/(freq*1e6*parallel)` | Calculates latency in seconds; `1e6` converts MHz to Hz. |
| `p_single = A_DYN*vdd*vdd*freq*1e6 + B_LEAK*vdd` | Estimates dynamic-plus-leakage power. Coefficients are model calibrations. |
| `p = p_single*(1 + 0.90*(cores-1))` | Models two cores as using 1.9 times single-core power at the same voltage/frequency. |
| `e = p*t*(1 + AUX_ENERGY_FRACTION)` | Estimates joules per control execution, including the modeled 5% auxiliary addition. |
| `VDD_FLOOR[...]` | Looks up assumed voltage floors: 3.0/3.1/3.3/3.5 V for 40/80/160/240 MHz. |

This models energy consumed during control executions. It does not explicitly integrate all processor idle/sleep energy over a day.

## 8. `problem.py`: objectives and constraints

### Construction, coverage and repair

`__init__` stores inputs, identifies positive-population subzones, sets variable counts/bounds, creates coverage bitmasks, sums the CSV's peak demand and obtains residual margins from the model bundle.

`_cover_masks` loops over candidate sites. `np.where(self.D[:, j] <= 8)` identifies demand rows within range. `1 << i` creates a bit representing row i, while `mask |= ...` adds that row to the site's coverage. Thus hundreds of coverage flags are stored compactly as a Python integer.

`required_mask` represents all positive-population rows. Binary `&` means intersection, `|` means union, and `~` means complement. `(required_mask & ~mask).bit_count()` counts required subzones absent from the selected sites' combined coverage. This tests coverage, not assignment of demand to particular stations.

`greedy_seed` repeatedly chooses the site covering the most currently uncovered required rows. It stops when all are covered or no improvement is possible, returning 50 activation bits. It supplies one useful initial configuration, not a proven minimum-site solution.

`repair` copies the population, rounds and clips the two integer genes, thresholds binary genes at 0.5, and ensures at least one active site. It does not repair every engineering or coverage violation; those are handled during evaluation and selection.

### `_wpt_outputs`

In ML mode, this function stacks the first seven design columns into a feature matrix, checks that the bundle's feature names have the expected order, calls `model.predict(feats)`, and maps predicted columns using `target_names`. It clips physical outputs to simple ranges, then subtracts stored error margins to form conservative estimates.

For example, `eta_wpt_lcb = clip(eta_wpt - margin, 0, 1)` reduces an optimistic prediction before optimization. Here `lcb` is a variable name: these residual margins are a conservative heuristic, not calibrated per-candidate 95% confidence bounds. The metadata defines them as 95th-percentile absolute residuals from calibration data.

In analytical mode, the function converts kHz to Hz, microhenries to henries and millimetres to metres. It computes `C1 = 1/(omega**2*L1)` and the analogous secondary capacitance, then calls `ss_metrics`. In this branch the conservative fields equal the analytical outputs.

### `evaluate_detailed`

The method extracts voltage, CPU index/core count and active sites. `active.sum(axis=1)` counts active sites per candidate. `mean_node_load = total_peak/n_active` assumes average sharing across active sites. A heuristic `wpt_complexity` increases workload according to frequency deviation, coupling and misalignment; `load_factor` increases it with average station load. Their product is passed to the processor model.

The per-candidate loop calculates six nonnegative violation terms:

| Term | Violation measured |
|---|---|
| `service_v` | Fraction of required positive-population subzones not covered. |
| `capacity_short` | Network-wide shortfall between peak demand and `n_active*30`. |
| `latency_v` | Relative excess over 100 ms. |
| `aligned_v` | Relative shortfall below aligned efficiency 0.85. |
| `power_v` | Relative shortfall below 7,700 W load power. |
| `vmin_v` | Processor voltage below the modeled frequency-dependent floor. |

Their sum is `CV`. The optimizer considers `CV <= 1e-12` feasible, allowing tiny floating-point noise. A zero sum indicates compliance with these modeled constraints, not feasibility against unmodeled feeder limits or measured station demand. Capacity is aggregate: the code does not assign each demand point to a station and verify each station's individual load.

```python
daily_cpu_wh = n_active*e_ctrl[r]*(86400/CONTROL_PERIOD_S)/3600
F[r] = [1-w['eta_wpt_lcb'][r], daily_cpu_wh, lat[r], float(n_active)]
```

`e_ctrl` is joules per control execution; `86400/period` is executions per day; multiplying by active sites gives modeled daily network energy. Dividing by 3600 converts joules to watt-hours. The objective row stores loss, processor energy, latency and active-site count in that order. All four are minimized. Minimizing `1-efficiency` is equivalent to maximizing efficiency.

The function returns `F`, `CV` and diagnostic details. `evaluate` drops diagnostics for the optimizer. `evaluate_exact` forces analytical evaluation even if the search normally uses ML. There is no weighted objective sum here.

## 9. `nsga2_core.py`: the optimizer, function by function

| Function/class | What its commands do |
|---|---|
| `EvolutionResult` | A dataclass carrying final decision matrix `X`, objective matrix `F`, violations `CV` and generation history. |
| `dominates(a,b)` | Returns true when a is no worse in every minimized objective and strictly better in at least one. This helper is defined, while sorting uses a vectorized equivalent. |
| `nondominated_sort(F)` | Broadcasts every objective row against every other row, builds a dominance matrix, counts dominators, extracts rows with zero dominators, removes their effects and repeats to form successive fronts. |
| `crowding(F, front)` | Sorts one front by each objective, assigns infinite distance to its extremes, and adds normalized neighbor gaps to interior points. Larger values favor less crowded regions. |
| `rank_crowding(F,CV)` | Ranks feasible candidates by non-dominated front and computes crowding. Infeasible candidates are ordered by their total violation. |
| `tournament(...)` | Draws two random candidate indices. Prefers lower violation, then lower rank, then larger crowding; returns one parent index. |
| `sbx_pair(...)` | Copies the parents, optionally applies simulated binary crossover to continuous genes, calculates two bounded children using distribution index `eta`, and clips numerical overflow to the bounds. |
| `polynomial_mutation(...)` | Visits continuous genes, probabilistically calculates a bounded perturbation using `eta`, and returns a mutated copy. |
| `environmental_selection(...)` | Takes feasible fronts in rank order. If the next front exceeds remaining capacity, uses crowding to choose from it. Fills any remaining slots with least-violating infeasible candidates. |
| `run(...)` | Initializes the population, evaluates it, repeats reproduction and survivor selection, records history and returns `EvolutionResult`. |

### The main `run` statements in order

1. `rng = np.random.default_rng(seed)` creates a reproducible random-number stream. Identical seeds do not guarantee identical trajectories between methods because different evaluations affect subsequent selection.
2. `lo, hi = problem.xl, problem.xu` obtains variable bounds; `nc`, `ni`, `nb` are the continuous, integer and binary block sizes.
3. `np.empty((pop_size,n),float)` allocates the candidate matrix. Every block is filled before evaluation.
4. `rng.uniform` samples continuous genes between bounds; `rng.integers` samples discrete genes. Adding one to the upper integer bound makes that maximum available because NumPy's integer upper bound is exclusive.
5. `X[0,...] = 1` initializes one all-site candidate. `X[1,...] = problem.greedy_seed()` initializes one coverage-oriented candidate. `repair` enforces basic representation rules.
6. `F,CV = problem.evaluate(X)` evaluates the initial population.
7. `for gen in range(generations)` starts successive reproduction cycles. `rank_crowding` supplies selection information.
8. `while len(children)<pop_size` creates enough offspring. Two tournaments select parents. Copies prevent parent arrays from changing in place.
9. SBX acts on the eight continuous genes. The two integer genes are exchanged with probability 0.5 per gene. A random binary mask chooses which site's bit comes from which parent.
10. Polynomial mutation uses probability `1/n` per continuous gene, where n=60. Integer resampling also uses `1/n`; binary bit flips use `1/nb`, where nb=50. The configured 0.9 crossover probability applies to continuous SBX; it is not a common on/off gate for all three variable blocks.
11. `children.extend([c1,c2])` appends both offspring. Slicing to `pop_size` removes an excess final child for an odd population size.
12. `repair` is applied to children; `problem.evaluate(C)` calculates their objectives/violations.
13. `vstack` and `concatenate` combine parents with offspring. `environmental_selection` returns indices of the next population. Array indexing updates `X`, `F`, `CV` together.
14. `hist.append({...})` records generation number, feasible count, separate best objective values and minimum violation. The four best values need not belong to one configuration.
15. The conditional `print` logs generation 1 and each multiple of 25. `EvolutionResult(...)` returns the final arrays and history.

## 10. `run_nsga.py`: loading, running and saving

### Imports and paths

`argparse` interprets terminal options; `json` records settings; `shutil.copy2` copies the configuration; `joblib` loads the trained model; NumPy/pandas handle numeric results. Imports from `problem` and `nsga2_core` connect the runner to the evaluator and optimizer. `MODEL_PATH` fixes the model path relative to the script.

### `load()`

The first two `pd.read_csv` calls read demand points and candidate nodes. The distance call uses `index_col=0` to remove the CSV's row-label column from numerical distances, then `.to_numpy(float)` creates a matrix. The function returns all three inputs. The model assumes their ordering is compatible; it does not rejoin all distance rows/columns by geographic IDs.

### `exact_front_mask(F, CV)`

`np.where(CV <= 1e-12)[0]` selects feasible row indices. If there are none, it returns an empty integer array. Otherwise it sorts only feasible objective rows and maps the first-front indices back to the original population. The returned indices therefore identify analytically feasible non-dominated candidates in that final population, not globally optimal configurations.

### `save_result(...)`

The runner evaluates the same final `res.X` under the search mode and again analytically. It filters using analytical objectives/violations. If no analytically feasible candidate exists, it saves up to 20 least-violating candidates with an explicit diagnostic status rather than calling them feasible Pareto solutions.

`pd.DataFrame(res.X[ids], columns=cols)` creates a decision-variable table. The objective loop adds four search-mode and four analytical objective columns. Other assignments add violations, WPT predictions, absolute prediction errors, seed and selection status. `.to_csv(..., index=False)` saves the table without an extra pandas row-number column.

The `ml` wording in some output column names is historical: in exact-only mode those fields contain analytical evaluations too. The `history` DataFrame saves the generation log. The `summary` dictionary counts feasibility and retained solutions and calculates mean absolute prediction errors over the entire final population; that population differs from the subset saved in the Pareto table. One summary CSV is saved per seed.

### `main()`

1. `ArgumentParser()` creates the CLI; each `add_argument` registers an option. `type=int` requires an integer, and `action='store_true'` makes a Boolean flag. See the official [argparse documentation](https://docs.python.org/3/library/argparse.html).
2. `parse_args()` reads supplied options into `a`.
3. `save_config()` writes defaults. `json.loads`, dictionary updates and `write_text` overwrite the saved population/generations/seeds with actual CLI settings; `copy2` places a copy in the selected output directory.
4. `load()` reads CSVs. `bundle=None` means no model initially. In ML mode, a missing model raises `FileNotFoundError`; otherwise `joblib.load` restores the bundled estimator.
5. `IntegratedProblem(..., use_surrogate=not a.exact_only)` creates the appropriate evaluation mode.
6. The `uncovered` expression tests whether any positive-population demand row has no in-radius candidate at all and prints a warning if so. A warning does not make an impossible coverage constraint feasible.
7. The `seeds` expression selects one seed, all defaults, or the first requested number of configured seeds.
8. `for seed in seeds` calls `run`, saves the analytically checked results, collects summaries and prints final diagnostics.
9. A final DataFrame writes `ml_nsga2_run_summary.csv` for the seeds executed in this invocation. Reusing the same output folder can overwrite same-named files, so use separate result folders for distinct experiments.

## 11. Reading the outputs

| Output | Interpretation |
|---|---|
| `pareto_seed_00.csv` | Retained, analytically re-evaluated configurations for seed 0; always inspect `selection_status` and `CV_exact`. |
| `history_seed_00.csv` | Feasibility, minimum violation and objective minima by generation. |
| `ml_nsga2_run_summary_seed_00.csv` | One seed's final-population counts and prediction-error diagnostics. |
| `ml_nsga2_run_summary.csv` | Summary rows from the current invocation. |
| `config_used.json` | Population, generations, seeds and other recorded assumptions. |

Floating-point averages of active-site counts, such as 28.96, summarize multiple integer-valued configurations. A single candidate never selects a fractional number of sites.

## 12. Boundaries of this archive and verification

The archive includes a trained model, its metadata, input tables and search scripts. It does not include `train_surrogate.py`, although the missing-model error mentions it. Consequently this package can load the included model but cannot retrain it from source as supplied.

The runner does not calculate hypervolume, paired t-tests or Wilcoxon tests. Their archived outputs are in the original results ZIP, but the aggregation/statistical script is absent from its reproducible-project folder. Rerunning the two commands generates optimization CSVs, not a newly calculated statistical report. Hypervolume interpretation must retain the documented normalization, reference point and common Monte Carlo sample design.

For this delivery, source inspection and Python syntax checks were completed. The numerical optimization and saved model loading were not rerun because the available execution environment lacks SciPy. A passed syntax check is not a numerical reproduction. Existing experiment results are archived outputs, not new runs performed for this walkthrough.

For your meeting, be ready to explain the distinction between simulator verification and physical validation, the population-based demand proxy, aggregate rather than per-site capacity, the heuristic workload coupling, and the separation between seed variability and uncertain real-world demand.
