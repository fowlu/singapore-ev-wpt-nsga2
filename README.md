# NSGA-II optimization of wireless EV charging in Singapore

This archive contains the Python source, inputs, trained ExtraTrees model, and results for the Singapore wireless EV-charging study. The paired experiment compares ML-assisted NSGA-II with an exact-only baseline across optimizer seeds 0–19. Both methods use analytical re-evaluation of their final candidates.

## Repository layout

| Folder | Contents |
| --- | --- |
| `optimization/` | The six Python files archived with the 20-seed experiment, their input tables, the trained ExtraTrees model, and dependency information. The entry point is `run_nsga.py`. |
| `results/20_seed/` | Saved ML-assisted and exact-only runs, Pareto fronts, tables, figures, and the original results report. Identical copies of the runner and its inputs are stored once in `optimization/`. |
| `analysis/` | The reconstructed hypervolume and paired-statistics script, 40 exact-verified Pareto CSVs, and archived verification outputs. |
| `methodology_revision/ML_NSga2_Integrated/` | The integrated methodology revision, including `code/train_surrogate.py` and the revision's own runner, input files, and documentation. |
| `audit/` | The earlier methodology audit, including input preparation, spatial modeling, baseline, analysis, and sensitivity scripts. |
| `pilot/` | The earlier pilot experiment, including its runner, analysis script, and results. |
| `docs/` | Walkthrough of the 20-seed optimization code. |

## Run the archived optimization

From the extracted repository root, enter `optimization/` and install the dependencies in an isolated Python environment. The archived model was saved with scikit-learn. See `docs/EV_Charging_Code_Walkthrough.md` for environment and model compatibility details.

```text
cd optimization
python -m pip install -r requirements.txt
python run_nsga.py --help
```

The archived comparison used 60 candidates and 25 generations per seed. To rerun it, use new output directories so the included results stay available for comparison.

```text
python run_nsga.py --pop 60 --gen 25 --seeds 20 --output-dir rerun_ml
python run_nsga.py --pop 60 --gen 25 --seeds 20 --exact-only --output-dir rerun_exact
```

## Recalculate the archived statistics

From the extracted repository root, install NumPy and run the analysis on the included fronts.

```text
python -m pip install numpy
python analysis/analyze_hypervolume.py --results-root analysis/data --output-dir analysis/recomputed
```

The original statistics script was missing from the experiment archive. The included reconstruction was checked against the archived hypervolume values. The accompanying `analysis/HV_Statistics_Explanation.md` documents the reference point, Monte Carlo settings, and paired tests.
