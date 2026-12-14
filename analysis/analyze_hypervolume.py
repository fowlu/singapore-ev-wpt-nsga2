"""Reconstructed analysis of archived exact-verified fronts; not the lost original script.

Requires NumPy. SciPy, when installed, cross-checks the t calculation and provides
Shapiro-Wilk diagnostics. No Wilcoxon test is performed.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

SCALE = np.array([1.0, 10.0, 0.1, 50.0])
REFERENCE = np.full(4, 1.05)


def beta_fraction(a, b, x):
    """Continued fraction for the regularized incomplete beta calculation."""
    qab, qap, qam = a+b, a+1, a-1
    c, d = 1.0, 1.0-qab*x/qap
    floor = 1e-300
    if abs(d) < floor: d = floor
    d = 1/d
    h = d
    for m in range(1, 501):
        aa = m*(b-m)*x/((qam+2*m)*(a+2*m))
        d = 1+aa*d
        if abs(d) < floor: d = floor
        c = 1+aa/c
        if abs(c) < floor: c = floor
        d = 1/d
        h *= d*c
        aa = -(a+m)*(qab+m)*x/((a+2*m)*(qap+2*m))
        d = 1+aa*d
        if abs(d) < floor: d = floor
        c = 1+aa/c
        if abs(c) < floor: c = floor
        d = 1/d
        delta = d*c
        h *= delta
        if abs(delta-1) < 3e-14: return h
    raise ArithmeticError('Incomplete beta did not converge')


def regularized_beta(x, a, b):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
                  + a*math.log(x)+b*math.log1p(-x))
    if x < (a+1)/(a+b+2): return bt*beta_fraction(a,b,x)/a
    return 1-bt*beta_fraction(b,a,1-x)/b


def t_two_sided_p(t, df):
    return regularized_beta(df/(df+t*t), df/2, 0.5)


def t_critical(df, alpha=0.05):
    lo, hi = 0.0, 1.0
    while t_two_sided_p(hi, df) > alpha: hi *= 2
    for _ in range(100):
        mid = (lo+hi)/2
        if t_two_sided_p(mid,df) > alpha: lo = mid
        else: hi = mid
    return (lo+hi)/2


def paired_test(ml, exact):
    ml, exact = np.asarray(ml,float), np.asarray(exact,float)
    if ml.shape != exact.shape or ml.ndim != 1 or len(ml)<3:
        raise ValueError('Need matching 1D arrays with at least three seed pairs')
    if not (np.isfinite(ml).all() and np.isfinite(exact).all()):
        raise ValueError('Missing/nonfinite observations must be resolved explicitly')
    d = ml-exact
    n, df = len(d), len(d)-1
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0: raise ValueError('Degenerate constant paired differences')
    se = sd/math.sqrt(n)
    t = mean/se
    p = t_two_sided_p(t,df)
    half = t_critical(df)*se
    out = dict(n_pairs=n,df=df,mean_ml=float(ml.mean()),mean_exact=float(exact.mean()),
               sd_ml=float(ml.std(ddof=1)),sd_exact=float(exact.std(ddof=1)),
               mean_difference=mean,sd_difference=sd,standard_error=se,
               t=t,p_two_sided=p,ci95_low=mean-half,ci95_high=mean+half,
               cohens_dz=mean/sd,
               difference_definition='ML minus exact',alternative='two-sided')
    try:
        from scipy import stats
    except ImportError:
        out['shapiro_diagnostic'] = 'not computed: SciPy unavailable'
    else:
        check = stats.ttest_rel(ml,exact,alternative='two-sided',nan_policy='raise')
        assert abs(float(check.statistic)-t)<1e-10
        assert abs(float(check.pvalue)-p)<1e-10
        sh = stats.shapiro(d)
        out['shapiro_diagnostic'] = dict(W=float(sh.statistic),p=float(sh.pvalue))
    out['difference_values'] = d.tolist()
    return out


def read_front(path):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    rows=[r for r in rows if float(r['CV_exact'])<=1e-12]
    if not rows: raise ValueError(f'No exact-feasible points in {path}')
    front=np.array([[float(r[f'f{j}_exact']) for j in range(1,5)] for r in rows])
    if not np.isfinite(front).all(): raise ValueError(f'Nonfinite front: {path}')
    if (front<0).any(): raise ValueError('Zero-origin HV box requires nonnegative objectives')
    return front


def dominated_samples(front, points):
    """Count a sample once if ANY normalized candidate is <= it in ALL objectives."""
    normalized=front/SCALE
    normalized=normalized[(normalized<=REFERENCE).all(axis=1)]
    dominated=np.zeros(len(points),dtype=bool)
    for candidate in normalized:
        dominated |= np.all(points>=candidate,axis=1)
    return dominated


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root',type=Path,required=True,
                    help='Folder containing results_20seed_ml and results_20seed_exact')
    ap.add_argument('--output-dir',type=Path,default=Path('hv_statistics'))
    ap.add_argument('--samples',type=int,default=200_000)
    ap.add_argument('--mc-seed',type=int,default=123)
    a=ap.parse_args()
    if a.samples<=0: raise ValueError('samples must be positive')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    # One fixed cloud for all methods and all optimizer seeds; do not redraw inside the loop.
    points=np.random.default_rng(a.mc_seed).uniform(0.0,REFERENCE,size=(a.samples,4))
    volume=float(np.prod(REFERENCE))
    records=[]
    objectives={'ML-assisted':[], 'Exact-only':[]}
    ml_files={int(p.stem.rsplit('_',1)[1]):p for p in (a.results_root/'results_20seed_ml').glob('pareto_seed_*.csv')}
    ex_files={int(p.stem.rsplit('_',1)[1]):p for p in (a.results_root/'results_20seed_exact').glob('pareto_seed_*.csv')}
    if not ml_files or ml_files.keys()!=ex_files.keys(): raise ValueError('Unmatched or missing seed files')
    for seed in sorted(ml_files):
        ml,ex=read_front(ml_files[seed]),read_front(ex_files[seed])
        dm,de=dominated_samples(ml,points),dominated_samples(ex,points)
        hm,he=volume*float(dm.mean()),volume*float(de.mean())
        # Conditional numerical error of the within-pair MC difference, not seed uncertainty.
        diff_ind=dm.astype(float)-de.astype(float)
        mc_se=volume*float(diff_ind.std(ddof=1))/math.sqrt(a.samples)
        records.append({'seed':seed,'Exact-only':he,'ML-assisted':hm,
                        'difference_ML_minus_exact':hm-he,'mc_se_difference_conditional':mc_se})
        objectives['ML-assisted'].append(ml.mean(axis=0))
        objectives['Exact-only'].append(ex.mean(axis=0))
        print(f'seed {seed:02d}: HV ML={hm:.9f}; exact={he:.9f}',flush=True)
    hv=paired_test([r['ML-assisted'] for r in records],[r['Exact-only'] for r in records])
    hv.update(scale=SCALE.tolist(),reference=REFERENCE.tolist(),mc_samples=a.samples,mc_seed=a.mc_seed,
              numpy_version=np.__version__,primary_outcome='hypervolume',
              scope='Optimizer-seed variation conditional on fixed input scenario and MC cloud')
    archive=a.results_root/'paired_hypervolume_by_seed.csv'
    if archive.exists():
        with archive.open(newline='',encoding='utf-8-sig') as f: old={int(r['seed']):r for r in csv.DictReader(f)}
        deviations=[abs(r[m]-float(old[r['seed']][m])) for r in records for m in ('ML-assisted','Exact-only')]
        hv['max_absolute_difference_from_archived_hv']=max(deviations)
    write_csv(a.output_dir/'hypervolume_by_seed.csv',records)
    (a.output_dir/'paired_t_test.json').write_text(json.dumps(hv,indent=2),encoding='utf-8')
    rows=[]
    for j,name in enumerate(['1_minus_eta_wpt','cpu_energy_Wh_day','latency_s','active_sites']):
        test=paired_test(np.array(objectives['ML-assisted'])[:,j],np.array(objectives['Exact-only'])[:,j])
        rows.append({'metric':name,**{k:test[k] for k in ['n_pairs','mean_ml','mean_exact','mean_difference','t','df','p_two_sided','ci95_low','ci95_high']}})
    # Secondary four-objective family only; HV remains the separate primary comparison.
    order=np.argsort([r['p_two_sided'] for r in rows]); running=0.0
    for rank,i in enumerate(order):
        running=max(running,(len(rows)-rank)*rows[i]['p_two_sided'])
        rows[i]['p_holm_secondary_family']=min(1.0,running)
    write_csv(a.output_dir/'secondary_objective_tests.csv',rows)
    print(json.dumps({k:v for k,v in hv.items() if k!='difference_values'},indent=2))


if __name__=='__main__':
    main()
