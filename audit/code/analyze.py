from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS, FIGURES, CPU_FREQ_OPTIONS_MHZ

def nondom(df):
    F=df[['f1','f2','f3','f4']].to_numpy(float)
    keep=np.ones(len(df),bool)
    for i in range(len(df)):
        if not keep[i]: continue
        dom=(np.all(F<=F[i],axis=1)&np.any(F<F[i],axis=1))
        if np.any(dom): keep[i]=False
    return df.loc[keep].copy()

def compromise(df):
    z=df[['f1','f2','f3','f4']].copy()
    for c in z.columns:
        a,b=z[c].min(),z[c].max(); z[c]=(z[c]-a)/(b-a) if b>a else 0
    out=df.copy(); out['distance_to_ideal']=np.sqrt((z*z).sum(axis=1)); return out.sort_values('distance_to_ideal')

def hv_mc(df, n=40000, seed=123):
    if len(df)==0: return np.nan
    F=df[['f1','f2','f3','f4']].to_numpy(float)
    lo=F.min(0); hi=F.max(0)
    span=np.maximum(hi-lo,1e-12); Z=(F-lo)/span
    ref=np.ones(4)*1.05
    rng=np.random.default_rng(seed); pts=rng.uniform(0,ref,size=(n,4))
    # A sample point is in the dominated region for minimization if some Pareto point <= it.
    dominated=np.zeros(n,bool)
    for p in Z:
        dominated |= np.all(p<=pts,axis=1)
    return dominated.mean()*np.prod(ref)

def main():
    files=sorted(RESULTS.glob('pareto_seed_*.csv'))
    if not files: raise FileNotFoundError('Run NSGA-II first.')
    all_df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    all_df=all_df[all_df.CV<=1e-12].copy()
    front=nondom(all_df)
    front.to_csv(RESULTS/'combined_pareto_front.csv',index=False)
    ranked=compromise(front); ranked.head(20).to_csv(RESULTS/'top_compromise_solutions.csv',index=False)
    hv=hv_mc(front)
    pd.DataFrame([{'n_feasible_solutions':len(all_df),'n_combined_pareto':len(front),'hypervolume_mc':hv}]).to_csv(RESULTS/'summary_metrics.csv',index=False)
    # Plot Pareto projections.
    plt.figure(figsize=(7,5)); plt.scatter(front.f4,front.f1,s=14); plt.xlabel('Active charging nodes'); plt.ylabel('1 - WPT efficiency'); plt.tight_layout(); plt.savefig(FIGURES/'pareto_efficiency_nodes.png',dpi=300); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(front.f3*1000,front.f2,s=14); plt.xlabel('Control latency (ms)'); plt.ylabel('CPU energy (Wh/day)'); plt.tight_layout(); plt.savefig(FIGURES/'pareto_cpu_latency_energy.png',dpi=300); plt.close()
    histories=[]
    for f in sorted(RESULTS.glob('history_seed_*.csv')):
        h=pd.read_csv(f); h['seed']=f.stem.split('_')[-1]; histories.append(h)
    if histories:
        H=pd.concat(histories); H.to_csv(RESULTS/'all_histories.csv',index=False)
        plt.figure(figsize=(8,5))
        for seed,g in H.groupby('seed'): plt.plot(g.generation,g.best_f1,alpha=.5)
        plt.xlabel('Generation'); plt.ylabel('Best 1 - WPT efficiency'); plt.tight_layout(); plt.savefig(FIGURES/'convergence_f1.png',dpi=300); plt.close()
    # Decode the best compromise solution.
    b=ranked.iloc[0].copy(); b['cpu_freq_mhz']=CPU_FREQ_OPTIONS_MHZ[int(round(b.cpu_freq_idx))]
    b['C1_nF']=1/((2*np.pi*b.f_khz*1000)**2*(b.L1_uH*1e-6))*1e9
    b['C2_nF']=1/((2*np.pi*b.f_khz*1000)**2*(b.L2_uH*1e-6))*1e9
    pd.DataFrame([b]).to_csv(RESULTS/'best_compromise_solution.csv',index=False)
    print('Feasible final solutions:',len(all_df)); print('Combined Pareto solutions:',len(front)); print('Approx. 4-D hypervolume:',hv); print('\nBest compromise:\n',b[['f_khz','L1_uH','L2_uH','C1_nF','C2_nF','gap_mm','dx_mm','dy_mm','theta_deg','VDD','cpu_freq_mhz','cores','f1','f2','f3','f4']])
if __name__=='__main__': main()
