import pandas as pd
import numpy as np
from pathlib import Path
from config import RAW, PROCESSED, EV_COUNT_2024, PEAK_CHARGING_FRACTION

def require(path):
    if not path.exists(): raise FileNotFoundError(path)
    return path

def main():
    demand = pd.read_csv(require(RAW/'demand_points_population_proxy.csv'))
    population = pd.to_numeric(demand['population'], errors='coerce').fillna(0.0)
    pop_sum = float(population.sum())
    if pop_sum <= 0: raise ValueError('Population sum is not positive.')
    demand['population_clean'] = population
    demand['population_weight'] = population / pop_sum
    demand['ev_stock_spatial_proxy'] = EV_COUNT_2024 * demand['population_weight']
    demand['peak_charging_demand_vehicles'] = EV_COUNT_2024 * PEAK_CHARGING_FRACTION * demand['population_weight']
    # Keep the old daily session column for diagnostics, but make NaNs explicit zero.
    demand['daily_session_demand'] = demand['ev_stock_spatial_proxy'] / 5.5
    demand.to_csv(PROCESSED/'demand_points.csv', index=False)

    cand_path = RAW/'candidate_nodes_final.csv'
    if not cand_path.exists(): cand_path = RAW/'candidate_nodes_preliminary.csv'
    candidates = pd.read_csv(require(cand_path)).reset_index(drop=True)
    if len(candidates) < 50: raise ValueError('At least 50 candidate nodes are required.')
    candidates = candidates.iloc[:50].copy()
    candidates['candidate_id'] = [f'C{i+1:03d}' for i in range(len(candidates))]
    candidates.to_csv(PROCESSED/'candidate_nodes.csv', index=False)

    dist_path = RAW/'distance_matrix_road_approx_final.csv'
    if not dist_path.exists(): dist_path = RAW/'distance_matrix_road_approx.csv'
    dist = pd.read_csv(require(dist_path), index_col=0)
    dist = dist.iloc[:len(demand), :50]
    dist.columns = candidates['candidate_id'].tolist()
    dist.index = demand['demand_id'].tolist()
    dist.to_csv(PROCESSED/'distance_matrix.csv', index_label='demand_id')

    coverage = (dist.to_numpy(float) <= 5.0).astype(np.uint8)
    pd.DataFrame(coverage, index=dist.index, columns=dist.columns).to_csv(PROCESSED/'coverage_matrix_5km.csv', index_label='demand_id')
    print(f'Demand points: {len(demand)}')
    print(f'Population represented: {population.sum():,.0f}')
    print(f'EV stock: {EV_COUNT_2024:,}')
    print(f'Peak charging demand proxy: {EV_COUNT_2024*PEAK_CHARGING_FRACTION:,.3f} vehicles')
    print(f'Candidates: {len(candidates)}')
    print('Distance matrix:', dist.shape)
    print('Positive-population demand points with a candidate within 5 km:', int(((dist.to_numpy()<=5).any(axis=1) & (population.to_numpy()>0)).sum()), '/', int((population>0).sum()))

if __name__ == '__main__': main()
