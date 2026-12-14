"""Mixed-variable EV wireless charging problem with optional ML WPT surrogate."""
from __future__ import annotations
import numpy as np
import pandas as pd
from wpt_model import ss_metrics
from processor_model import vectorized, VDD_FLOOR
from config import *

class IntegratedProblem:
    def __init__(self, demand, candidates, dist, surrogate_bundle=None, use_surrogate=True):
        self.demand = demand
        self.candidates = candidates
        self.D = np.asarray(dist, float)
        self.surrogate_bundle = surrogate_bundle
        self.use_surrogate = bool(use_surrogate and surrogate_bundle is not None)
        self.positive = self.demand['population_clean'].to_numpy(float) > 0
        self.n_cont = 8  # f, L1, L2, gap, dx, dy, theta, VDD
        self.n_int = 2   # CPU frequency option index, core count
        self.n_bin = N_CANDIDATES
        self.n_var = self.n_cont + self.n_int + self.n_bin
        self.xl = np.concatenate([[WPT_FREQ_MIN_KHZ, L1_MIN_UH, L2_MIN_UH, AIR_GAP_MIN_MM,
                                   MISALIGN_X_MIN_MM, MISALIGN_Y_MIN_MM, ANGLE_MIN_DEG, VDD_MIN],
                                  [0, 1], np.zeros(self.n_bin)])
        self.xu = np.concatenate([[WPT_FREQ_MAX_KHZ, L1_MAX_UH, L2_MAX_UH, AIR_GAP_MAX_MM,
                                   MISALIGN_X_MAX_MM, MISALIGN_Y_MAX_MM, ANGLE_MAX_DEG, VDD_MAX],
                                  [len(CPU_FREQ_OPTIONS_MHZ)-1, 2], np.ones(self.n_bin)])
        self.cover_masks = self._cover_masks()
        self.required_mask = sum((1 << int(i)) for i in np.where(self.positive)[0])
        self.total_peak = float(self.demand['peak_charging_demand_vehicles'].sum())
        self.error_margins = (surrogate_bundle or {}).get('error_margins_95', {})

    def _cover_masks(self):
        masks = []
        for j in range(self.n_bin):
            mask = 0
            covered = np.where(self.D[:, j] <= MAX_SERVICE_DISTANCE_KM)[0]
            for i in covered:
                mask |= 1 << int(i)
            masks.append(mask)
        return masks

    def greedy_seed(self):
        selected = []
        mask = 0
        uncovered = self.required_mask
        while uncovered and len(selected) < self.n_bin:
            best = -1; bestgain = -1
            for j, m in enumerate(self.cover_masks):
                if j in selected: continue
                gain = (m & uncovered).bit_count()
                if gain > bestgain: bestgain = gain; best = j
            if best < 0 or bestgain <= 0: break
            selected.append(best); mask |= self.cover_masks[best]
            uncovered = self.required_mask & ~mask
        bits = np.zeros(self.n_bin, float)
        bits[selected] = 1
        return bits

    def repair(self, X):
        X = X.copy()
        X[:, self.n_cont] = np.clip(np.rint(X[:, self.n_cont]), 0, len(CPU_FREQ_OPTIONS_MHZ)-1)
        X[:, self.n_cont+1] = np.clip(np.rint(X[:, self.n_cont+1]), 1, 2)
        b = X[:, self.n_cont+self.n_int:]
        b[:] = (b >= 0.5).astype(float)
        for i in range(len(X)):
            if b[i].sum() < 1:
                b[i, int((i * 2654435761) % self.n_bin)] = 1
        return X

    def _wpt_outputs(self, X, use_surrogate):
        f_khz, L1_uH, L2_uH, gap_mm, dx_mm, dy_mm, theta = [X[:, i] for i in range(7)]
        if use_surrogate:
            feat_names = self.surrogate_bundle['feature_names']
            feats = np.column_stack([f_khz, L1_uH, L2_uH, gap_mm, dx_mm, dy_mm, theta])
            # Current training schema fixes the feature order. Validate it rather than silently mis-map columns.
            if feat_names != ['f_khz', 'L1_uH', 'L2_uH', 'gap_mm', 'dx_mm', 'dy_mm', 'theta_deg']:
                raise ValueError(f"Unexpected surrogate feature schema: {feat_names}")
            pred = np.asarray(self.surrogate_bundle['model'].predict(feats), float)
            # Target order is enforced by train_surrogate.py.
            target_names = self.surrogate_bundle['target_names']
            col = {name: i for i, name in enumerate(target_names)}
            out = {name: pred[:, col[name]].copy() for name in target_names}
            out['k'] = np.clip(out['k'], 0.0, 1.0)
            out['eta_wpt'] = np.clip(out['eta_wpt'], 0.0, 1.0)
            out['eta_aligned'] = np.clip(out['eta_aligned'], 0.0, 1.0)
            out['Pload_W'] = np.maximum(out['Pload_W'], 0.0)
            # Conservative lower estimates protect hard constraints from optimistic surrogate error.
            out['eta_wpt_lcb'] = np.clip(out['eta_wpt'] - float(self.error_margins.get('eta_wpt', 0.0)), 0.0, 1.0)
            out['eta_aligned_lcb'] = np.clip(out['eta_aligned'] - float(self.error_margins.get('eta_aligned', 0.0)), 0.0, 1.0)
            out['Pload_lcb_W'] = np.maximum(out['Pload_W'] - float(self.error_margins.get('Pload_W', 0.0)), 0.0)
            return out

        f = f_khz * 1e3; L1 = L1_uH * 1e-6; L2 = L2_uH * 1e-6
        gap = gap_mm * 1e-3; dx = dx_mm * 1e-3; dy = dy_mm * 1e-3
        omega = 2 * np.pi * f
        C1 = 1.0 / (omega**2 * L1); C2 = 1.0 / (omega**2 * L2)
        w = ss_metrics(f, L1, L2, C1, C2, gap, dx, dy, theta)
        return {
            'k': w['k'], 'eta_wpt': w['eta_wpt'], 'eta_aligned': w['eta_aligned'], 'Pload_W': w['Pload_W'],
            'eta_wpt_lcb': w['eta_wpt'], 'eta_aligned_lcb': w['eta_aligned'], 'Pload_lcb_W': w['Pload_W'],
        }

    def evaluate_detailed(self, X, use_surrogate=None):
        """Return objectives, constraint violation, and diagnostic WPT outputs."""
        if use_surrogate is None: use_surrogate = self.use_surrogate
        w = self._wpt_outputs(X, use_surrogate)
        f = X[:, 0] * 1e3
        vdd = X[:, 7]
        freq_idx = np.rint(X[:, 8]).astype(int)
        cores = np.rint(X[:, 9]).astype(int)
        active = (X[:, self.n_cont+self.n_int:] >= 0.5).astype(np.uint8)
        n_active_vec = active.sum(axis=1)
        mean_node_load = self.total_peak / np.maximum(n_active_vec, 1)
        # This is a heuristic workload coupling, not a profiled firmware instruction model.
        wpt_complexity = (1.0 + 0.30*np.abs(f/1e3-85.0)/5.0
                          + 0.55*np.clip(w['k']/0.30, 0.0, 2.0)
                          + 0.20*np.sqrt(X[:, 4]**2+X[:, 5]**2)/100.0
                          + 0.10*np.abs(X[:, 6])/10.0)
        load_factor = 1.0 + 0.75*(mean_node_load/NODE_CAPACITY_VEHICLES)
        workload_factor = wpt_complexity * load_factor
        lat, pwr, e_ctrl, freq, vmin = vectorized(vdd, freq_idx, cores, workload_factor)
        F = np.zeros((len(X), 4), float); CV = np.zeros(len(X), float)
        for r in range(len(X)):
            active_idx = np.flatnonzero(active[r]); n_active = int(n_active_vec[r])
            mask = 0
            for j in active_idx: mask |= self.cover_masks[int(j)]
            missing = (self.required_mask & ~mask).bit_count()
            capacity_short = max(0.0, self.total_peak - n_active*NODE_CAPACITY_VEHICLES)/max(self.total_peak, 1.0)
            latency_v = max(0.0, lat[r]*1000-LATENCY_LIMIT_MS)/LATENCY_LIMIT_MS
            aligned_v = max(0.0, ALIGNED_EFFICIENCY_MIN-w['eta_aligned_lcb'][r])/ALIGNED_EFFICIENCY_MIN
            power_v = max(0.0, OUTPUT_POWER_MIN_W-w['Pload_lcb_W'][r])/OUTPUT_POWER_MIN_W
            vmin_v = max(0.0, vmin[r]-vdd[r])/(VDD_MAX-VDD_MIN)
            service_v = missing/max(1, self.positive.sum())
            CV[r] = service_v + capacity_short + latency_v + aligned_v + power_v + vmin_v
            daily_cpu_wh = n_active*e_ctrl[r]*(86400/CONTROL_PERIOD_S)/3600
            # Objective 1 uses a conservative surrogate lower estimate in ML mode.
            F[r] = [1-w['eta_wpt_lcb'][r], daily_cpu_wh, lat[r], float(n_active)]
        detail = {
            'k': w['k'], 'eta_wpt': w['eta_wpt'], 'eta_aligned': w['eta_aligned'], 'Pload_W': w['Pload_W'],
            'eta_wpt_lcb': w['eta_wpt_lcb'], 'eta_aligned_lcb': w['eta_aligned_lcb'], 'Pload_lcb_W': w['Pload_lcb_W'],
            'latency_s': lat, 'cpu_power_W': pwr, 'cpu_energy_control_J': e_ctrl, 'n_active': n_active_vec,
        }
        return F, CV, detail

    def evaluate(self, X):
        F, CV, _ = self.evaluate_detailed(X)
        return F, CV

    def evaluate_exact(self, X):
        return self.evaluate_detailed(X, use_surrogate=False)
