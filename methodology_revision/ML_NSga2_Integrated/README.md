# ML-Integrated NSGA-II for RIWPT/EV Charging

This package integrates an ExtraTrees surrogate into the WPT objective/constraint evaluator used by NSGA-II. It includes input datasets, code to build and validate the surrogate, the trained model, validation metrics, the revised Chapter 3, and a short smoke-test run.

## Reproducible workflow

Run commands from the `code/` directory.

```bash
pip install -r requirements.txt
python prepare_inputs.py
python train_surrogate.py --samples 20000 --boundary 1500 --seed 42 --trees 200 --min-samples-leaf 6 --max-depth 14
python run_nsga.py --pop 200 --gen 300 --seeds 20 --output-dir results_ml
python analyze.py --results-dir results_ml --figures-dir figures_ml
```

To compare against direct simulator-based NSGA-II, run:

```bash
python run_nsga.py --pop 200 --gen 300 --seeds 20 --exact-only --output-dir results_exact
python analyze.py --results-dir results_exact --figures-dir figures_exact
```

The `--output-dir` option keeps ML and direct-simulator results separate so that each run can be analyzed independently.

## What is integrated

- `train_surrogate.py` generates labels with the supplied analytical WPT simulator. Features: `f_khz`, `L1_uH`, `L2_uH`, `gap_mm`, `dx_mm`, `dy_mm`. Targets: `k`, `eta_wpt`, `eta_aligned`, and `Pload_W`.
- 20,000 random simulator samples are split 70/15/15 into train/validation/test. Two independent boundary-stress sets of 1,500 samples are generated; one calibrates conservative prediction-error margins, and the other remains held out for boundary evaluation.
- Linear regression is the baseline. ExtraTrees is selected using mean target-wise normalized RMSE on the random validation set. Selected configuration: 200 trees, `max_depth=14`, `min_samples_leaf=6`, seed 42.
- The NSGA-II loop uses the surrogate predictions and conservative lower estimates for the WPT efficiency and power constraints. After the loop, candidate solutions are re-evaluated by the analytical simulator; only exactly feasible, non-dominated candidates are exported as a verified Pareto front.
- Results clearly retain both ML estimates and exact values, along with surrogate errors and exact constraint violation.

## Validation results from the included run

On the independent 3,000-row random test split, ExtraTrees attained:

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| Coupling coefficient `k` | 0.008460 | 0.011036 | 0.975827 |
| WPT efficiency | 0.003207 | 0.005082 | 0.982522 |
| Aligned efficiency | 0.001043 | 0.001419 | 0.992470 |
| Load power (W) | 1,075.02 W | 1,579.86 W | 0.984886 |

On the independent boundary-stress test, RMSE was 0.015382 for WPT efficiency, 0.002514 for aligned efficiency, and 4,154.09 W for load power. These are predictions of the analytical simulator, not validations against physical hardware.

## Important limitations before publication

1. The supplied distance matrix is approximate, contains 1,235 missing entries, and currently leaves 10 positive-population subzones without a valid candidate within the 5 km service radius. The hard coverage constraint therefore makes a fully feasible solution impossible under the current input. Fix/validate the missing distances or justify a revised candidate set/radius before the full experiment. The code warns about this instead of silently weakening the constraint.
2. The demand distribution is a population-weighted proxy, not measured charging demand. The WPT offset/tilt corrections and processor workload are modeling assumptions.
3. The surrogate learns simulator outputs, not real-world WPT behavior. High test-set R² establishes agreement with the simulator only.
4. A timing microbenchmark of 10,000 full problem evaluations measured about 0.151 s using the surrogate and 0.093 s using the vectorized analytical simulator in this environment. Thus, the current ML integration is methodologically active in the NSGA-II loop, but it does **not** demonstrate computational acceleration for this lightweight analytical simulator. Do not claim speedup without a more expensive high-fidelity solver, improved implementation, or a reproducible timing study showing a benefit.
5. The included integration run is a smoke test (population 40, 10 generations, seed 1), not the full 200-population, 300-generation, 20-seed study. It found no exactly feasible solution because of the spatial coverage input described above. Do not present these smoke-test outputs as final optimization results.

## Files

- `code/train_surrogate.py`: dataset synthesis, training, independent testing, and model serialization.
- `code/problem.py`: ML-aware objective and constraint evaluator, plus exact simulator evaluation.
- `code/run_nsga.py`: integrated NSGA-II and exact post-verification.
- `code/results/surrogate_validation_metrics.csv`: model validation metrics.
- `code/models/wpt_surrogate.joblib`: trained ExtraTrees model and conservative error margins.
- `Metodologi_Bab3.docx`, `Metodologi_Bab3.pdf`, `Metodologi_Bab3.md`: revised methodology chapter.
