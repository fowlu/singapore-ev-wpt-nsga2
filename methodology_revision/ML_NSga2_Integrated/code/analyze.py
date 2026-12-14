from pathlib import Path
import argparse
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
    ap=argparse.ArgumentParser()
    ap.add_argument('--results-dir', type=Path, default=RESULTS)
    ap.add_argument('--figures-dir', type=Path, default=FIGURES)
    args=ap.parse_args()
    results_dir=args.results_dir; figures_dir=args.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    files=sorted(results_dir.glob('pareto_seed_*.csv'))
    if not files: raise FileNotFoundError('Run NSGA-II first.')
    frames=[]
    for f in files:
        df=pd.read_csv(f)
        # ML-assisted runs save both conservative surrogate values and exact
        # post-verification values. The exact columns govern publication metrics.
        if {'f1_exact','f2_exact','f3_exact','f4_exact','CV_exact'}.issubset(df.columns):
            for j in range(1,5): df[f'f{j}']=df[f'f{j}_exact']
            df['CV']=df['CV_exact']
        frames.append(df)
    all_df=pd.concat(frames,ignore_index=True)
    all_df=all_df[all_df.CV<=1e-12].copy()
    if all_df.empty:
        cols=list(all_df.columns) + [c for c in ['f1','f2','f3','f4'] if c not in all_df.columns]
        pd.DataFrame(columns=cols).to_csv(results_dir/'combined_pareto_front.csv',index=False)
        pd.DataFrame([{'n_feasible_solutions':0,'n_combined_pareto':0,'hypervolume_mc':np.nan}]).to_csv(results_dir/'summary_metrics.csv',index=False)
        print('No exactly feasible solutions were found. Do not report a Pareto front or HV. Check the coverage/distance matrix and rerun the optimization.')
        return
    front=nondom(all_df)
    front.to_csv(results_dir/'combined_pareto_front.csv',index=False)
    ranked=compromise(front); ranked.head(20).to_csv(results_dir/'top_compromise_solutions.csv',index=False)
    hv=hv_mc(front)
    pd.DataFrame([{'n_feasible_solutions':len(all_df),'n_combined_pareto':len(front),'hypervolume_mc':hv}]).to_csv(results_dir/'summary_metrics.csv',index=False)
    # Plot exact, post-verified Pareto projections.
    plt.figure(figsize=(7,5)); plt.scatter(front.f4,front.f1,s=14); plt.xlabel('Active charging nodes'); plt.ylabel('1 - exact WPT efficiency'); plt.tight_layout(); plt.savefig(figures_dir/'pareto_efficiency_nodes.png',dpi=300); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(front.f3*1000,front.f2,s=14); plt.xlabel('Control latency (ms)'); plt.ylabel('CPU energy (Wh/day)'); plt.tight_layout(); plt.savefig(figures_dir/'pareto_cpu_latency_energy.png',dpi=300); plt.close()
    histories=[]
    for f in sorted(results_dir.glob('history_seed_*.csv')):
        h=pd.read_csv(f); h['seed']=f.stem.split('_')[-1]; histories.append(h)
    if histories:
        H=pd.concat(histories); H.to_csv(results_dir/'all_histories.csv',index=False)
        plt.figure(figsize=(8,5))
        for seed,g in H.groupby('seed'): plt.plot(g.generation,g.best_f1,alpha=.5)
        plt.xlabel('Generation'); plt.ylabel('Best conservative search objective'); plt.tight_layout(); plt.savefig(figures_dir/'convergence_f1.png',dpi=300); plt.close()
    b=ranked.iloc[0].copy(); b['cpu_freq_mhz']=CPU_FREQ_OPTIONS_MHZ[int(round(b.cpu_freq_idx))]
    b['C1_nF']=1/((2*np.pi*b.f_khz*1000)**2*(b.L1_uH*1e-6))*1e9
    b['C2_nF']=1/((2*np.pi*b.f_khz*1000)**2*(b.L2_uH*1e-6))*1e9
    pd.DataFrame([b]).to_csv(results_dir/'best_compromise_solution.csv',index=False)
    print('Exactly feasible final solutions:',len(all_df)); print('Combined exact Pareto solutions:',len(front)); print('Approx. 4-D hypervolume:',hv)
if __name__=='__main__': main()
