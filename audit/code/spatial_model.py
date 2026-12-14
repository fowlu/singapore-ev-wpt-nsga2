import numpy as np
import pandas as pd
from config import MAX_SERVICE_DISTANCE_KM, PADS_PER_NODE, UTILIZATION, SESSION_ENERGY_KWH

def build_assignment(demand, candidates, distance_matrix):
    D = np.asarray(distance_matrix, dtype=float)
    feasible = D <= MAX_SERVICE_DISTANCE_KM

    # If a demand point has no feasible node, the chromosome is infeasible.
    return feasible

def node_capacity_sessions_per_day():
    # Capacity = pads * available hours * utilization * (3600 / session time).
    # Approximate session time from 7.7 kW and session energy.
    session_hours = SESSION_ENERGY_KWH / 7.7
    if session_hours <= 0:
        return 0.0
    return PADS_PER_NODE * 24.0 * UTILIZATION / session_hours

def greedy_assign(demand, candidates, distance_matrix, active):
    """
    Assign each demand point to the nearest active feasible node.
    This keeps a_ij implicit rather than adding 332*50 binary genes.
    """
    D = np.asarray(distance_matrix)
    active_idx = np.where(np.asarray(active) > 0.5)[0]
    if len(active_idx) == 0:
        return None, np.inf

    assignments = np.full(len(demand), -1, dtype=int)
    total_weighted_distance = 0.0
    total_demand = demand["daily_session_demand"].to_numpy(float)

    for i in range(len(demand)):
        candidates_i = active_idx[D[i, active_idx] <= MAX_SERVICE_DISTANCE_KM]
        if len(candidates_i) == 0:
            return None, np.inf
        j = candidates_i[np.argmin(D[i, candidates_i])]
        assignments[i] = j
        total_weighted_distance += total_demand[i] * D[i, j]

    mean_distance = total_weighted_distance / total_demand.sum()
    return assignments, mean_distance

def capacity_violations(demand, assignments, active):
    cap = node_capacity_sessions_per_day()
    loads = np.zeros(len(active))
    q = demand["daily_session_demand"].to_numpy(float)
    for i, j in enumerate(assignments):
        if j >= 0:
            loads[j] += q[i]
    violations = np.maximum(loads - cap*np.asarray(active), 0.0)
    return violations, loads, cap
