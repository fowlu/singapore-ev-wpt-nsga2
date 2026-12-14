import numpy as np
from config import WORKLOAD, CYCLES_PER_INSTRUCTION, TWO_CORE_PARALLEL_EFFICIENCY, AUX_ENERGY_FRACTION, CPU_FREQ_OPTIONS_MHZ

# A simple DVFS power-law calibrated to the ESP32-S3 single-core current
# endpoints at 3.3 V. The voltage floor below is a model assumption that
# restricts high-frequency operation to higher VDD.
A_DYN = 5.303030303030304e-11
B_LEAK = 0.0092
VDD_FLOOR = {40:3.0, 80:3.1, 160:3.3, 240:3.5}

def metrics(vdd, freq_mhz, cores, workload_factor=1.0):
    instr=float(sum(WORKLOAD.values()))*float(workload_factor)
    cycles=instr*CYCLES_PER_INSTRUCTION
    parallel=1.0 if cores==1 else TWO_CORE_PARALLEL_EFFICIENCY*2.0
    t=cycles/(freq_mhz*1e6*parallel)
    p_single=A_DYN*vdd*vdd*freq_mhz*1e6+B_LEAK*vdd
    p=p_single*(1.0+0.90*(cores-1))
    e=p*t*(1+AUX_ENERGY_FRACTION)
    return {'instructions':instr,'cycles':cycles,'latency_s':t,'power_w':p,'energy_control_j':e}

def vectorized(vdd, freq_idx, cores, workload_factor=None):
    freq=np.array([CPU_FREQ_OPTIONS_MHZ[int(i)] for i in freq_idx],dtype=float)
    corei=np.asarray(cores,dtype=int)
    if workload_factor is None: workload_factor=np.ones_like(freq)
    workload_factor=np.asarray(workload_factor,float)
    instr=float(sum(WORKLOAD.values()))*workload_factor
    cycles=instr*CYCLES_PER_INSTRUCTION
    parallel=np.where(corei==2,TWO_CORE_PARALLEL_EFFICIENCY*2.0,1.0)
    t=cycles/(freq*1e6*parallel)
    p_single=A_DYN*vdd*vdd*freq*1e6+B_LEAK*vdd
    p=p_single*(1.0+0.90*(corei-1))
    e=p*t*(1+AUX_ENERGY_FRACTION)
    vmin=np.array([VDD_FLOOR[int(f)] for f in freq],float)
    return t,p,e,freq,vmin
