import argparse
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from config import *
from problem import IntegratedProblem
from nsga2_core import run, nondominated_sort

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'wpt_surrogate.joblib'


def load():
    d = pd.read_csv(PROCESSED/'demand_points.csv')
    c = pd.read_csv(PROCESSED/'candidate_nodes.csv')
    D = pd.read_csv(PROCESSED/'distance_matrix.csv', index_col=0).to_numpy(float)
    return d, c, D


def exact_front_mask(F, CV):
    feasible = np.where(CV <= 1e-12)[0]
    if not len(feasible):
        return np.array([], dtype=int)
    fronts = nondominated_sort(F[feasible])
    return feasible[np.asarray(fronts[0], dtype=int)] if fronts else np.array([], dtype=int)


def save_result(seed, res, problem, output_mode, results_dir):
    # The evolutionary search uses surrogate objectives; its final population is then
    # re-evaluated by the analytical simulator before the published front is written.
    use_ml = (output_mode != 'exact')
    F_ml, CV_ml, pred = problem.evaluate_detailed(res.X, use_surrogate=use_ml)
    F_exact, CV_exact, truth = problem.evaluate_exact(res.X)
    front = exact_front_mask(F_exact, CV_exact)
    if len(front):
        ids = front
        status = 'exact_feasible_nondominated'
    else:
        # Preserve least-violating candidates for diagnosis rather than falsely
        # labelling them as Pareto-feasible solutions.
        order = np.argsort(CV_exact, kind='mergesort')
        ids = order[:min(20, len(order))]
        status = 'least_violating_no_exact_feasible_solution'
    cols = ['f_khz','L1_uH','L2_uH','gap_mm','dx_mm','dy_mm','theta_deg','VDD','cpu_freq_idx','cores'] + [f'y_{i+1:03d}' for i in range(N_CANDIDATES)]
    df = pd.DataFrame(res.X[ids], columns=cols)
    for j in range(4):
        df[f'f{j+1}_ml_conservative'] = F_ml[ids, j]
        df[f'f{j+1}_exact'] = F_exact[ids, j]
    df['CV_ml_conservative'] = CV_ml[ids]
    df['CV_exact'] = CV_exact[ids]
    for key in ['k','eta_wpt','eta_aligned','Pload_W','eta_wpt_lcb','eta_aligned_lcb','Pload_lcb_W']:
        df[f'{key}_ml'] = pred[key][ids]
        df[f'{key}_exact'] = truth[key][ids]
    df['abs_eta_wpt_error'] = np.abs(pred['eta_wpt'][ids] - truth['eta_wpt'][ids])
    df['abs_eta_aligned_error'] = np.abs(pred['eta_aligned'][ids] - truth['eta_aligned'][ids])
    df['abs_Pload_error_W'] = np.abs(pred['Pload_W'][ids] - truth['Pload_W'][ids])
    df['seed'] = seed
    df['selection_status'] = status
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir/f'pareto_seed_{seed:02d}.csv', index=False)

    hist = pd.DataFrame(res.history)
    hist.to_csv(results_dir/f'history_seed_{seed:02d}.csv', index=False)
    summary = {
        'seed': seed, 'search_mode': output_mode, 'n_final_population': int(len(res.X)),
        'n_ml_feasible': int((CV_ml <= 1e-12).sum()), 'n_exact_feasible': int((CV_exact <= 1e-12).sum()),
        'n_exact_feasible_nondominated': int(len(front)), 'min_cv_exact': float(CV_exact.min()),
        'mean_abs_eta_wpt_error': float(np.mean(np.abs(pred['eta_wpt'] - truth['eta_wpt']))),
        'mean_abs_eta_aligned_error': float(np.mean(np.abs(pred['eta_aligned'] - truth['eta_aligned']))),
        'mean_abs_Pload_error_W': float(np.mean(np.abs(pred['Pload_W'] - truth['Pload_W']))),
        'saved_rows': int(len(df)), 'selection_status': status,
    }
    pd.DataFrame([summary]).to_csv(results_dir/f'ml_nsga2_run_summary_seed_{seed:02d}.csv', index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', type=int, default=POP_SIZE)
    ap.add_argument('--gen', type=int, default=GENERATIONS)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--exact-only', action='store_true', help='Disable the ML surrogate and use the analytical simulator during evolution.')
    ap.add_argument('--output-dir', type=Path, default=RESULTS, help='Directory in which this run writes output files.')
    a = ap.parse_args()
    save_config()
    # Record actual CLI overrides; config.py defaults are not necessarily the run settings.
    _cfg = json.loads(CONFIG_FILE.read_text())
    _cfg['geographic']['max_service_distance_km'] = MAX_SERVICE_DISTANCE_KM
    _cfg['optimization'].update({'population': a.pop, 'generations': a.gen,
                                  'seeds': ([a.seed] if a.seed is not None else (SEEDS if a.seeds is None else SEEDS[:a.seeds]))})
    CONFIG_FILE.write_text(json.dumps(_cfg, indent=2))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if CONFIG_FILE.exists() and CONFIG_FILE.resolve() != (a.output_dir/'config_used.json').resolve(): shutil.copy2(CONFIG_FILE, a.output_dir/'config_used.json')
    d, c, D = load()
    bundle = None
    if not a.exact_only:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH} not found. First run: python train_surrogate.py")
        bundle = joblib.load(MODEL_PATH)
    problem = IntegratedProblem(d, c, D, surrogate_bundle=bundle, use_surrogate=not a.exact_only)
    uncovered = int(sum(1 for i, positive in enumerate(problem.positive) if positive and not any((mask >> i) & 1 for mask in problem.cover_masks)))
    if uncovered:
        print(f"WARNING: {uncovered} positive-population subzones have no valid candidate within {MAX_SERVICE_DISTANCE_KM:g} km in the current matrix. The hard coverage constraint makes an exactly feasible solution impossible for these inputs; check missing distances, add candidates, or justify a different radius before the main experiment.")
    seeds = [a.seed] if a.seed is not None else (SEEDS if a.seeds is None else SEEDS[:a.seeds])
    all_summaries = []
    for seed in seeds:
        res = run(problem, seed, a.pop, a.gen, CROSSOVER_PROB, ETA_C, ETA_M, not a.quiet)
        summary = save_result(seed, res, problem, 'exact' if a.exact_only else 'ml_surrogate', a.output_dir)
        all_summaries.append(summary)
        print(f"seed {seed}: ML-feasible={summary['n_ml_feasible']}; exact-feasible={summary['n_exact_feasible']}; exact Pareto={summary['n_exact_feasible_nondominated']}; min exact CV={summary['min_cv_exact']:.5g}; {summary['selection_status']}")
    pd.DataFrame(all_summaries).to_csv(a.output_dir/'ml_nsga2_run_summary.csv', index=False)

if __name__ == '__main__':
    main()
