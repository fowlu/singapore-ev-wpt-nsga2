# Singapore EV wireless charging NSGA-II with ML surrogate

## Run

```bash
pip install -r requirements.txt
python prepare_inputs.py
python train_surrogate.py --samples 20000 --boundary 1500 --seed 42 --trees 200 --min-samples-leaf 6 --max-depth 14
python run_nsga.py --pop 200 --gen 300 --seeds 20 --output-dir results_ml
python analyze.py --results-dir results_ml --figures-dir figures_ml
```

Direct simulator comparison:

```bash
python run_nsga.py --pop 200 --gen 300 --seeds 20 --exact-only --output-dir results_exact
python analyze.py --results-dir results_exact --figures-dir figures_exact
```

The current distance matrix contains 1,235 missing entries and leaves 10 positive-population subzones uncovered under the 5 km rule. The code warns because this prevents exact feasibility; repair the distance inputs before running the publication experiment. The included NSGA-II result is a small integration smoke test only.

`train_surrogate.py` creates simulator-generated labels for `k`, `eta_wpt`, `eta_aligned`, and `Pload_W`. `problem.py` uses the selected ExtraTrees model during evolution and uses conservative prediction-error margins for the WPT efficiency and power constraints. `run_nsga.py` then re-evaluates the final population with the exact analytical simulator and exports only verified feasible non-dominated candidates; if none exists, it explicitly labels a least-violating diagnostic file instead.

All ML validation is against simulator outputs, not experimental measurements. A local timing check found the current analytic model faster than surrogate evaluation; no acceleration claim is justified for this model as currently written.
