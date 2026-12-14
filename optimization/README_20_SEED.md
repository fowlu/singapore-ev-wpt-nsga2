# Reproducing the 20-seed pilot

Python dependencies: numpy, pandas, scipy, scikit-learn, joblib.

From this `code/` directory, run each method with identical settings:

```bash
python run_nsga.py --pop 60 --gen 25 --seeds 20 --output-dir results_20seed_ml
python run_nsga.py --pop 60 --gen 25 --seeds 20 --exact-only --output-dir results_20seed_exact
```

This uses the 8 km pilot scenario recorded in `config.py`. The runner saves the actual CLI population/generation/seed configuration. The surrogate was trained previously and is included. All final candidates are re-evaluated using the analytical simulator. Hypervolume aggregation is documented in the report and uses 200,000 common Monte Carlo points with RNG seed 123.
