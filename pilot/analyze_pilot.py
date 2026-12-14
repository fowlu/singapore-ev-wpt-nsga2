import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
ROOT=os.path.dirname(__file__)
ML=os.path.join(ROOT,'results_pilot_ml'); EX=os.path.join(ROOT,'results_pilot_exact')
# fixed normalization ranges, justified by engineering decision scales for this pilot
scales=np.array([1.0,10.0,0.1,50.0])
ref=1.05
rng=np.random.default_rng(123)
mc=rng.random((200000,4))*ref
rows=[]; fronts={}
for mode, folder in [('ML-assisted',ML),('Exact-only',EX)]:
 for seed in range(3):
  p=os.path.join(folder,f'pareto_seed_{seed:02d}.csv')
  df=pd.read_csv(p)
  F=df[['f1_exact','f2_exact','f3_exact','f4_exact']].to_numpy(float)/scales
  F=np.clip(F,0,ref)
  # Monte Carlo HV estimate for minimization
  dominated=np.zeros(len(mc),dtype=bool)
  for f in F:
   dominated |= np.all(f<=mc,axis=1)
  hv=ref**4*dominated.mean()
  rows.append({'mode':mode,'seed':seed,'n_exact_feasible_nondominated':len(df),'hv_mc':hv,
   'mean_1_minus_eta':df.f1_exact.mean(),'mean_cpu_Wh_day':df.f2_exact.mean(),
   'mean_latency_s':df.f3_exact.mean(),'mean_active_nodes':df.f4_exact.mean(),
   'mean_abs_eta_wpt_error':df.abs_eta_wpt_error.mean() if 'abs_eta_wpt_error' in df else 0,
   'mean_abs_eta_aligned_error':df.abs_eta_aligned_error.mean() if 'abs_eta_aligned_error' in df else 0,
   'mean_abs_Pload_error_W':df.abs_Pload_error_W.mean() if 'abs_Pload_error_W' in df else 0})
summary=pd.DataFrame(rows); summary.to_csv(os.path.join(ROOT,'pilot_seed_metrics.csv'),index=False)
wide=summary.pivot(index='seed',columns='mode',values='hv_mc')
d=wide['ML-assisted']-wide['Exact-only']
try:
 t=stats.ttest_rel(wide['ML-assisted'],wide['Exact-only'])
 ci=stats.t.interval(.95,len(d)-1,loc=d.mean(),scale=stats.sem(d))
except Exception: t=None; ci=(np.nan,np.nan)
stat=pd.DataFrame([{'metric':'HV_MC','n_paired_seeds':len(d),'mean_ML':wide['ML-assisted'].mean(),'mean_exact':wide['Exact-only'].mean(),'mean_paired_difference_ML_minus_exact':d.mean(),'difference_95CI_low':ci[0],'difference_95CI_high':ci[1],'paired_t':t.statistic if t else np.nan,'p_value':t.pvalue if t else np.nan,'normalization_scales_f1_f2_f3_f4':'1,10,0.1,50','reference_point_normalized':ref,'monte_carlo_points':len(mc)}])
stat.to_csv(os.path.join(ROOT,'pilot_paired_statistics.csv'),index=False)
# objective means chart
means=summary.groupby('mode')[['mean_1_minus_eta','mean_cpu_Wh_day','mean_latency_s','mean_active_nodes']].mean()
fig,axs=plt.subplots(2,2,figsize=(10,7))
for ax,col,title in zip(axs.flat,means.columns,['Mean objective: 1 − η_WPT','Mean CPU energy (Wh/day)','Mean latency (s)','Mean active nodes']):
 means[col].plot(kind='bar',ax=ax); ax.set_title(title); ax.set_xlabel(''); ax.tick_params(axis='x',rotation=0)
fig.tight_layout(); fig.savefig(os.path.join(ROOT,'pilot_objective_comparison.png'),dpi=180); plt.close(fig)
# hv chart
fig,ax=plt.subplots(figsize=(7,4.5))
for mode,g in summary.groupby('mode'):
 ax.plot(g.seed,g.hv_mc,marker='o',label=mode)
ax.set_xlabel('Matched random seed'); ax.set_ylabel('Monte Carlo hypervolume estimate'); ax.set_title('Pilot comparison (8 km coverage sensitivity)'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(ROOT,'pilot_hypervolume.png'),dpi=180); plt.close(fig)
print('SUMMARY\n',summary.groupby('mode').agg(['mean','std']).round(6).to_string())
print('\nSTATISTICS\n',stat.to_string(index=False))
