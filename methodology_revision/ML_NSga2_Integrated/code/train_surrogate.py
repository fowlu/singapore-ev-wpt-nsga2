"""Generate simulator-labelled WPT data, validate an ExtraTrees surrogate, and save it.

The targets are outputs of the supplied analytical simulator, not field measurements.
Run from this directory: python train_surrogate.py --samples 20000 --boundary 1500
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from wpt_model import ss_metrics
from config import (
    WPT_FREQ_MIN_KHZ, WPT_FREQ_MAX_KHZ, L1_MIN_UH, L1_MAX_UH,
    L2_MIN_UH, L2_MAX_UH, AIR_GAP_MIN_MM, AIR_GAP_MAX_MM,
    MISALIGN_X_MIN_MM, MISALIGN_X_MAX_MM, MISALIGN_Y_MIN_MM, MISALIGN_Y_MAX_MM,
    ANGLE_MIN_DEG, ANGLE_MAX_DEG,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS = ROOT / "results"
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["f_khz", "L1_uH", "L2_uH", "gap_mm", "dx_mm", "dy_mm", "theta_deg"]
TARGETS = ["k", "eta_wpt", "eta_aligned", "Pload_W"]
BOUNDS = np.array([
    [WPT_FREQ_MIN_KHZ, WPT_FREQ_MAX_KHZ],
    [L1_MIN_UH, L1_MAX_UH], [L2_MIN_UH, L2_MAX_UH],
    [AIR_GAP_MIN_MM, AIR_GAP_MAX_MM],
    [MISALIGN_X_MIN_MM, MISALIGN_X_MAX_MM],
    [MISALIGN_Y_MIN_MM, MISALIGN_Y_MAX_MM],
    [ANGLE_MIN_DEG, ANGLE_MAX_DEG],
], dtype=float)


def features_to_targets(X: np.ndarray) -> np.ndarray:
    """Evaluate the exact analytical model for a matrix in user-facing units."""
    f = X[:, 0] * 1e3
    L1 = X[:, 1] * 1e-6
    L2 = X[:, 2] * 1e-6
    gap = X[:, 3] * 1e-3
    dx = X[:, 4] * 1e-3
    dy = X[:, 5] * 1e-3
    theta = X[:, 6]
    omega = 2 * np.pi * f
    C1 = 1.0 / (omega**2 * L1)
    C2 = 1.0 / (omega**2 * L2)
    met = ss_metrics(f, L1, L2, C1, C2, gap, dx, dy, theta)
    return np.column_stack([met["k"], met["eta_wpt"], met["eta_aligned"], met["Pload_W"]])


def random_design(n: int, rng: np.random.Generator) -> np.ndarray:
    return BOUNDS[:, 0] + rng.random((n, len(FEATURES))) * (BOUNDS[:, 1] - BOUNDS[:, 0])


def boundary_design(n: int, rng: np.random.Generator) -> np.ndarray:
    """Stress set with one to three coordinates fixed exactly at their limits."""
    X = random_design(n, rng)
    for i in range(n):
        k = int(rng.integers(1, min(3, len(FEATURES)) + 1))
        dims = rng.choice(len(FEATURES), size=k, replace=False)
        for j in dims:
            X[i, j] = BOUNDS[j, int(rng.integers(0, 2))]
    return X


def metrics_rows(model_name: str, split_name: str, model, X: np.ndarray, y: np.ndarray) -> list[dict]:
    yp = np.asarray(model.predict(X), float)
    rows = []
    for j, target in enumerate(TARGETS):
        rows.append({
            "model": model_name, "split": split_name, "target": target,
            "n": int(len(X)),
            "MAE": float(mean_absolute_error(y[:, j], yp[:, j])),
            "RMSE": float(np.sqrt(mean_squared_error(y[:, j], yp[:, j]))),
            "R2": float(r2_score(y[:, j], yp[:, j])),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--boundary", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--min-samples-leaf", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=14)
    args = ap.parse_args()
    if args.samples < 1000 or args.boundary < 100:
        raise ValueError("Use at least 1000 random samples and 100 boundary samples.")

    rng = np.random.default_rng(args.seed)
    X = random_design(args.samples, rng)
    t0 = time.perf_counter()
    y = features_to_targets(X)
    elapsed_sim = time.perf_counter() - t0
    boundary_cal_X = boundary_design(args.boundary, rng)
    boundary_cal_y = features_to_targets(boundary_cal_X)
    boundary_test_X = boundary_design(args.boundary, rng)
    boundary_test_y = features_to_targets(boundary_test_X)

    # Fixed, reproducible 70/15/15 random split. The boundary stress set is held
    # apart from these random samples and is used only for error-margin calibration.
    idx = np.arange(args.samples)
    idx_trainval, idx_test = train_test_split(idx, test_size=0.15, random_state=args.seed)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=(0.15 / 0.85), random_state=args.seed)
    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]

    baseline = LinearRegression()
    t0 = time.perf_counter(); baseline.fit(X_train, y_train); baseline_sec = time.perf_counter() - t0
    extra = ExtraTreesRegressor(
        n_estimators=args.trees, min_samples_leaf=args.min_samples_leaf, max_depth=args.max_depth,
        max_features=1.0, random_state=args.seed, n_jobs=-1,
    )
    t0 = time.perf_counter(); extra.fit(X_train, y_train); extra_sec = time.perf_counter() - t0

    # Normalize each target RMSE by its validation range before averaging; otherwise
    # the power target (in watts) would dominate the dimensionless targets.
    val_range = np.maximum(np.ptp(y_val, axis=0), 1e-12)
    pred_base_val = np.asarray(baseline.predict(X_val), float)
    pred_extra_val = np.asarray(extra.predict(X_val), float)
    nrmse_base = np.sqrt(np.mean((y_val - pred_base_val) ** 2, axis=0)) / val_range
    nrmse_extra = np.sqrt(np.mean((y_val - pred_extra_val) ** 2, axis=0)) / val_range
    val_base = float(np.mean(nrmse_base))
    val_extra = float(np.mean(nrmse_extra))
    # ExtraTrees is selected for this nonlinear simulator mapping if it improves
    # validation RMSE; otherwise the simpler linear model is retained.
    selected_name, selected = ("ExtraTrees", extra) if val_extra < val_base else ("LinearRegression", baseline)

    validation_pred = np.asarray(selected.predict(X_val), float)
    boundary_cal_pred = np.asarray(selected.predict(boundary_cal_X), float)
    boundary_test_pred = np.asarray(selected.predict(boundary_test_X), float)
    abs_resid = np.vstack([np.abs(y_val - validation_pred), np.abs(boundary_cal_y - boundary_cal_pred)])
    # The 95th percentile is used as an explicit conservative error margin in
    # objective/constraint evaluation. It is not a formal probabilistic guarantee.
    margins = np.quantile(abs_resid, 0.95, axis=0).astype(float)

    metric_rows = []
    for name, model in [("LinearRegression", baseline), ("ExtraTrees", extra)]:
        metric_rows += metrics_rows(name, "validation_random", model, X_val, y_val)
        metric_rows += metrics_rows(name, "test_random", model, X_test, y_test)
        metric_rows += metrics_rows(name, "test_boundary_stress", model, boundary_test_X, boundary_test_y)
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df["selected_for_optimizer"] = metrics_df["model"].eq(selected_name)
    metrics_df.to_csv(RESULTS / "surrogate_validation_metrics.csv", index=False)

    # Persist rows, including origin label; all labels are generated by simulator.
    sample_df = pd.DataFrame(X, columns=FEATURES)
    for j, target in enumerate(TARGETS): sample_df[target] = y[:, j]
    sample_df["sample_source"] = "random_uniform_simulator"
    boundary_cal_df = pd.DataFrame(boundary_cal_X, columns=FEATURES)
    for j, target in enumerate(TARGETS): boundary_cal_df[target] = boundary_cal_y[:, j]
    boundary_cal_df["sample_source"] = "boundary_calibration_simulator"
    boundary_test_df = pd.DataFrame(boundary_test_X, columns=FEATURES)
    for j, target in enumerate(TARGETS): boundary_test_df[target] = boundary_test_y[:, j]
    boundary_test_df["sample_source"] = "boundary_test_simulator"
    pd.concat([sample_df, boundary_cal_df, boundary_test_df], ignore_index=True).to_csv(DATA_DIR / "wpt_surrogate_dataset.csv", index=False)

    bundle = {
        "model": selected,
        "model_name": selected_name,
        "feature_names": FEATURES,
        "target_names": TARGETS,
        "error_margins_95": dict(zip(TARGETS, margins.tolist())),
        "margin_definition": "95th percentile absolute residual over random validation plus independent boundary stress set; conservative heuristic, not a formal guarantee",
        "training_seed": args.seed,
        "n_random_samples": args.samples,
        "n_boundary_calibration_samples": args.boundary,
        "n_boundary_test_samples": args.boundary,
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "simulator_seconds": elapsed_sim,
        "fit_seconds": extra_sec if selected_name == "ExtraTrees" else baseline_sec,
        "selection_metric": "mean target-wise validation NRMSE, each RMSE divided by that target's validation range",
        "selection_score_LinearRegression": val_base,
        "selection_score_ExtraTrees": val_extra,
        "config": {"n_estimators": args.trees, "min_samples_leaf": args.min_samples_leaf, "max_depth": args.max_depth},
    }
    joblib.dump(bundle, MODEL_DIR / "wpt_surrogate.joblib", compress=3)
    metadata = {k: v for k, v in bundle.items() if k != "model"}
    (MODEL_DIR / "wpt_surrogate_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Selected model: {selected_name}")
    print(f"Samples: random={args.samples}; boundary-calibration={args.boundary}; boundary-test={args.boundary}; train={len(idx_train)}; val={len(idx_val)}; test={len(idx_test)}")
    print(f"Simulator data generation: {elapsed_sim:.2f} s; selected model fit: {bundle['fit_seconds']:.2f} s")
    print(f"Mean validation NRMSE: LinearRegression={val_base:.6g}; ExtraTrees={val_extra:.6g}")
    print("95th-percentile absolute-error margins:")
    for target, margin in zip(TARGETS, margins): print(f"  {target}: {margin:.8g}")
    print("Validation metrics saved to results/surrogate_validation_metrics.csv")
    print("Serialized surrogate saved to models/wpt_surrogate.joblib")

if __name__ == "__main__":
    main()
