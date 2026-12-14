import argparse
import json
import numpy as np
import pandas as pd
from config import *
from problem import IntegratedProblem
from nsga2_core import run

def load():
    d=pd.read_csv(PROCESSED/'demand_points.csv'); c=pd.read_csv(PROCESSED/'candidate_nodes.csv')
    D=pd.read_csv(PROCESSED/'distance_matrix.csv',index_col=0).to_numpy(float)
    return d,c,D

def save_result(seed,res):
    cols=['f_khz','L1_uH','L2_uH','gap_mm','dx_mm','dy_mm','theta_deg','VDD','cpu_freq_idx','cores']+[f'y_{i+1:03d}' for i in range(N_CANDIDATES)]
    df=pd.DataFrame(res.X,columns=cols); df['f1']=res.F[:,0]; df['f2']=res.F[:,1]; df['f3']=res.F[:,2]; df['f4']=res.F[:,3]; df['CV']=res.CV; df['seed']=seed
    df.to_csv(RESULTS/f'pareto_seed_{seed:02d}.csv',index=False)
    pd.DataFrame(res.history).to_csv(RESULTS/f'history_seed_{seed:02d}.csv',index=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pop',type=int,default=POP_SIZE); ap.add_argument('--gen',type=int,default=GENERATIONS); ap.add_argument('--seed',type=int); ap.add_argument('--seeds',type=int); ap.add_argument('--quiet',action='store_true')
    a=ap.parse_args(); save_config(); d,c,D=load(); problem=IntegratedProblem(d,c,D)
    seeds=[a.seed] if a.seed is not None else (SEEDS if a.seeds is None else SEEDS[:a.seeds])
    for seed in seeds:
        res=run(problem,seed,a.pop,a.gen,CROSSOVER_PROB,ETA_C,ETA_M,not a.quiet); save_result(seed,res)
        feasible=(res.CV<=1e-12); print(f'seed {seed}: final feasible {feasible.sum()}/{len(feasible)}; Pareto file written.')

if __name__=='__main__': main()
