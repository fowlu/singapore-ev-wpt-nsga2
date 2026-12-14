from dataclasses import dataclass
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for p in [RAW, PROCESSED, RESULTS, FIGURES]: p.mkdir(parents=True, exist_ok=True)

# Geographic model
N_CANDIDATES = 50
MAX_SERVICE_DISTANCE_KM = 5.0

# EV population / spatial demand proxy
EV_COUNT_2024 = 26339
POPULATION_SUM = 4044340
PEAK_CHARGING_FRACTION = 0.02       # scenario assumption; sensitivity required
TOTAL_PEAK_VEHICLES = EV_COUNT_2024 * PEAK_CHARGING_FRACTION

# Charging energy model (secondary/diagnostic, not a primary NSGA objective)
DAILY_KM = 50.0                      # provisional assumption
KM_PER_KWH = 5.8                     # provisional representative value
CHARGE_INTERVAL_DAYS = 5.5           # provisional scenario
SESSION_ENERGY_KWH = DAILY_KM / KM_PER_KWH * CHARGE_INTERVAL_DAYS
SESSIONS_PER_EV_DAY = 1.0 / CHARGE_INTERVAL_DAYS
TOTAL_SESSIONS_DAY = EV_COUNT_2024 * SESSIONS_PER_EV_DAY

# WPT reference system
WPT_POWER_KW = 7.7
WPT_FREQ_MIN_KHZ = 81.39
WPT_FREQ_MAX_KHZ = 90.0
WPT_FREQ_NOMINAL_KHZ = 85.0
L1_MIN_UH, L1_MAX_UH = 35.0, 45.0
L2_MIN_UH, L2_MAX_UH = 65.0, 75.0
C1_MIN_NF, C1_MAX_NF = 65.0, 115.0
C2_MIN_NF, C2_MAX_NF = 40.0, 60.0
AIR_GAP_MIN_MM, AIR_GAP_MAX_MM = 100.0, 250.0
MISALIGN_X_MIN_MM, MISALIGN_X_MAX_MM = -100.0, 100.0
MISALIGN_Y_MIN_MM, MISALIGN_Y_MAX_MM = -100.0, 100.0
ANGLE_MIN_DEG, ANGLE_MAX_DEG = -10.0, 10.0
R1_OHM, R2_OHM, RL_OHM = 0.15, 0.15, 12.0
VIN_RMS = 240.0
INVERTER_EFFICIENCY = 0.97
RECTIFIER_EFFICIENCY = 0.97
PRIMARY_RADIUS_M = 0.25
SECONDARY_RADIUS_M = 0.20
COIL_TURNS_PRIMARY = 10
COIL_TURNS_SECONDARY = 10
RESONANCE_TOL = 0.02
ALIGNED_EFFICIENCY_MIN = 0.85
OUTPUT_POWER_MIN_W = 7700.0

# Edge processor reference
ESP32S3_CURRENT_MA = {
    40:  {"single": 16.2, "dual": 18.7},
    80:  {"single": 28.4, "dual": 33.1},
    160: {"single": 39.9, "dual": 49.6},
    240: {"single": 51.2, "dual": 66.2},
}
CPU_FREQ_OPTIONS_MHZ = [40, 80, 160, 240]
VDD_MIN, VDD_MAX = 3.0, 3.6
# Provisional workload; replace with measured firmware instruction/cycle counts.
WORKLOAD = {
    "sense": 120_000,
    "estimate": 420_000,
    "control": 360_000,
    "fault": 180_000,
    "comm": 160_000,
    "log": 80_000,
}
CYCLES_PER_INSTRUCTION = 1.5
TWO_CORE_PARALLEL_EFFICIENCY = 0.80
CONTROL_PERIOD_S = 1.0
LATENCY_LIMIT_MS = 100.0
AUX_ENERGY_FRACTION = 0.05

# Infrastructure capacity: concurrent charging vehicles per active node.
# Scenario assumption; sensitivity required.
NODE_CAPACITY_VEHICLES = 30

# NSGA-II
POP_SIZE = 200
GENERATIONS = 300
CROSSOVER_PROB = 0.90
ETA_C = 15.0
ETA_M = 20.0
SEEDS = list(range(20))

CONFIG_FILE = RESULTS / "config_used.json"

def save_config():
    data = {
        "geographic": {"n_candidates": N_CANDIDATES, "max_service_distance_km": MAX_SERVICE_DISTANCE_KM},
        "ev_demand": {"ev_count_2024": EV_COUNT_2024, "peak_fraction": PEAK_CHARGING_FRACTION,
                      "total_peak_vehicles": TOTAL_PEAK_VEHICLES, "daily_km": DAILY_KM,
                      "km_per_kwh": KM_PER_KWH, "charge_interval_days": CHARGE_INTERVAL_DAYS,
                      "session_energy_kwh": SESSION_ENERGY_KWH, "total_sessions_day": TOTAL_SESSIONS_DAY},
        "wpt": {"power_kw": WPT_POWER_KW, "frequency_khz": [WPT_FREQ_MIN_KHZ, WPT_FREQ_MAX_KHZ],
                "L1_uH": [L1_MIN_UH, L1_MAX_UH], "L2_uH": [L2_MIN_UH, L2_MAX_UH],
                "C1_nF": [C1_MIN_NF, C1_MAX_NF], "C2_nF": [C2_MIN_NF, C2_MAX_NF],
                "gap_mm": [AIR_GAP_MIN_MM, AIR_GAP_MAX_MM],
                "misalignment_x_mm": [MISALIGN_X_MIN_MM, MISALIGN_X_MAX_MM],
                "misalignment_y_mm": [MISALIGN_Y_MIN_MM, MISALIGN_Y_MAX_MM],
                "angle_deg": [ANGLE_MIN_DEG, ANGLE_MAX_DEG], "RL_ohm": RL_OHM,
                "resonance_tolerance": RESONANCE_TOL, "aligned_efficiency_min": ALIGNED_EFFICIENCY_MIN,
                "output_power_min_w": OUTPUT_POWER_MIN_W},
        "processor": {"reference": "ESP32-S3", "vdd": [VDD_MIN, VDD_MAX],
                       "frequency_options_mhz": CPU_FREQ_OPTIONS_MHZ, "latency_limit_ms": LATENCY_LIMIT_MS,
                       "workload": WORKLOAD, "cycles_per_instruction": CYCLES_PER_INSTRUCTION},
        "infrastructure": {"node_capacity_vehicles": NODE_CAPACITY_VEHICLES},
        "optimization": {"population": POP_SIZE, "generations": GENERATIONS, "crossover_probability": CROSSOVER_PROB,
                          "sbx_eta": ETA_C, "polynomial_mutation_eta": ETA_M, "seeds": SEEDS},
    }
    CONFIG_FILE.write_text(json.dumps(data, indent=2))
