# Hypervolume and paired t-test: actual inputs, code and results

The original experiment runner saves optimization results but does not calculate hypervolume or statistical tests. The original analysis script was absent from the archive. `analyze_hypervolume.py` is a newly reconstructed implementation, verified against the archived 20-seed outputs. It does not calculate a Wilcoxon test.

## Run the analysis without rerunning optimization

Extract the accompanying ZIP, open its folder, and run:

```powershell
python -m pip install numpy
python analyze_hypervolume.py --results-root data --output-dir output
```

The `data` folder contains all 40 saved Pareto CSVs: 20 ML-assisted fronts and the 20 matching exact-only fronts. The saved fronts include exact-evaluated objective columns and constraint violations. The script reads those columns rather than surrogate predictions.

`--results-root` specifies the input parent folder. `--output-dir` selects the results folder. `--samples` defaults to 200000; `--mc-seed` defaults to 123. Changing those last two settings changes the numerical hypervolume estimate; retain the defaults to reproduce the archived values.

NumPy is the only required nonstandard package for this reconstructed analysis. If SciPy is installed, the script additionally verifies its t-test against `scipy.stats.ttest_rel` and computes a Shapiro-Wilk diagnostic on paired differences. Without SciPy, the t calculation uses a regularized incomplete beta implementation and bisection for the critical value. It explicitly marks Shapiro-Wilk as not computed. It does not substitute another comparison test based on the diagnostic.

## 1. Read exact-verified objectives

For every optimizer seed s and method, the script retains rows with `CV_exact <= 1e-12`. It reads `f1_exact`, `f2_exact`, `f3_exact` and `f4_exact`:

1. WPT loss, 1 minus efficiency: dimensionless.
2. Modeled processor energy: Wh/day.
3. Control latency: seconds.
4. Active-site count: number of sites.

The same analytic evaluation convention is used for both methods. If no feasible candidates exist, the script stops instead of silently treating least-violating candidates as a feasible front.

## 2. Normalize consistently

For each objective vector F, calculate

$$z = F / (1,\;10\ \mathrm{Wh/day},\;0.1\ \mathrm{s},\;50\ \mathrm{sites}).$$

For example, `[0.13, 3.2, 0.023, 29]` becomes `[0.13, 0.32, 0.23, 0.58]`. All entries are minimized. The normalization is fixed across methods and seeds; no individual front chooses its own minimum and maximum.

The reference is `r = [1.05, 1.05, 1.05, 1.05]`. In minimization, hypervolume measures the union of regions that are no better than at least one candidate and no worse than the reference. Overlapping regions are counted once. Larger HV is better under this fixed convention. It is a set-quality indicator, not a percent efficiency or a physical volume. See the official [indicator documentation](https://pymoo.org/misc/indicators.html).

## 3. Use common Monte Carlo points

```python
points = np.random.default_rng(123).uniform(
    0.0, np.full(4, 1.05), size=(200_000, 4)
)
```

This creates 200,000 uniformly distributed four-dimensional points inside the zero-to-reference box. The same point cloud is reused for every method and every optimizer seed. It is not regenerated inside the seed loop.

For one front:

```python
dominated = np.zeros(len(points), dtype=bool)
for candidate in front / SCALE:
    dominated |= np.all(points >= candidate, axis=1)
hv = np.prod(REFERENCE) * dominated.mean()
```

`np.all(..., axis=1)` checks all four objectives for each sampled point. The `|=` operator combines coverage by all candidates without counting overlaps repeatedly. `.mean()` gives the fraction of samples dominated by the front. Multiplication by the box volume converts that fraction into the HV estimate:

$$\widehat{HV}_{s,m} = 1.05^4\frac{N_{\mathrm{dominated},s,m}}{200000}.$$

The box volume is 1.21550625. These reported HV values are the estimated dominated volume, not just the dominated fraction.

This produces one HV per method per seed: 20 paired measurements, not 200,000 independent experimental replicates. The Monte Carlo points approximate the indicator; optimizer seeds define the comparison units.

## 4. Pair the same optimizer seeds

For each seed, define

$$d_s = HV_{s,ML} - HV_{s,exact}.$$

Positive differences favor ML. For seed 0, the archived values are 0.439745851125 for ML and 0.482580291375 for exact-only, so the difference is -0.04283444025. Other seeds may favor ML. The test uses all 20 pairs; it does not select favorable seeds or treat every Pareto point as a replicate.

The comparison asks whether the mean seed-level difference is zero under the fixed data/model/scenario, not whether the algorithm performs better across all possible cities or demand patterns.

## 5. Perform the two-sided paired t-test

The null hypothesis is a zero mean paired difference; the alternative is a nonzero mean paired difference. With n=20:

$$\bar d = \frac{1}{20}\sum_s d_s,$$
$$s_d = \sqrt{\frac{\sum_s(d_s-\bar d)^2}{19}},\qquad SE=\frac{s_d}{\sqrt{20}},$$
$$t = \frac{\bar d}{SE},\qquad df=19.$$

The p-value is the two-sided tail probability from the t distribution. A 95% confidence interval for the mean difference is

$$\bar d \pm t_{0.975,19}SE.$$

The familiar SciPy equivalent is:

```python
from scipy import stats
test = stats.ttest_rel(hv_ml, hv_exact, alternative='two-sided', nan_policy='raise')
interval = test.confidence_interval(confidence_level=0.95)
print(test.statistic, test.pvalue, interval.low, interval.high)
```

Here `hv_ml` and `hv_exact` must be aligned by seed. `ttest_rel` handles related samples; its confidence interval concerns their mean difference. See the official [SciPy reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html).

The relevant normality diagnostic concerns the differences, not the two methods' pooled Pareto solutions. The analysis also needs a defensible interpretation of the separate seed runs. A nonsignificant normality diagnostic does not prove normality. The archived report lists a Shapiro-Wilk p-value of 0.1724; that diagnostic was not recalculated in this environment because SciPy was unavailable.

## 6. Results reproduced from all 40 fronts

| Quantity | Reconstructed value |
|---|---:|
| Number of pairs | 20 |
| Mean HV, ML-assisted | 0.4684618824 |
| Mean HV, exact-only | 0.4545747235 |
| Mean paired difference | 0.01388715891 |
| SD of paired differences | 0.03124807178 |
| Standard error | 0.006987281267 |
| t statistic, df = 19 | 1.987491039 |
| Two-sided p-value | 0.06147581838 |
| 95% CI lower | -0.0007373888611 |
| 95% CI upper | 0.02851170667 |
| Paired standardized effect, Cohen's dz | 0.4444165068 |

The maximum absolute difference between the reconstructed and archived per-seed HV values was approximately 5.55e-17, consistent with floating-point rounding. The p-value and confidence interval also reproduce the archived values.

ML has a higher observed mean, but p > 0.05 and the interval includes zero. Consequently, the experiment does not establish mean-HV superiority at the 5% level. This is not proof of equality, and the p-value is not the probability that the null hypothesis is true.

## 7. Numerical error versus seed uncertainty

The confidence interval above describes seed-level variability conditional on the fixed input scenario and fixed MC cloud. It is not a confidence interval for demand forecasts, physical coil measurements or station utilization.

The output CSV additionally gives the conditional Monte Carlo standard error of each within-seed HV difference, using differences between the two methods' domination indicators. Because one cloud is shared, numerical errors across seeds are related; those per-pair MC errors must not be treated as independent experimental replications or automatically combined with seed standard errors. Independent MC-cloud sensitivity checks would be an additional analysis, not something silently claimed here.

## 8. Secondary objective tests

The script also calculates the four descriptive within-front objective means for each method and seed, then applies paired t-tests across seeds. It reports both unadjusted values and Holm-adjusted values for the four-objective secondary family. This newly supplied adjustment is distinguished from the paper's existing exploratory unadjusted results; the narrowly revised PDF retains that exploratory qualification.

| Secondary outcome | Unadjusted p | Holm-adjusted p |
|---|---:|---:|
| Processor energy | 0.00107193 | 0.00428771 |
| Active sites | 0.0114310 | 0.0342931 |
| Latency | 0.0283530 | 0.0567059 |
| WPT loss | 0.324537 | 0.324537 |

The primary HV test is separate from this four-outcome exploratory family. The Holm calculation is new supporting output, not a claim that a correction was prespecified or used in the archived paper. In particular, the latency result does not remain below 0.05 after that correction.

## 9. Function guide

| Function | Purpose |
|---|---|
| `read_front` | Reads feasible exact objective rows; rejects invalid numerical inputs. |
| `dominated_samples` | Builds the Boolean union of the regions dominated by a front. |
| `paired_test` | Calculates paired differences, means, SD, SE, t, p, CI and dz. Optionally cross-checks SciPy and adds Shapiro diagnostics. |
| `regularized_beta` and `beta_fraction` | Evaluate the incomplete beta function needed for Student-t tail probabilities without SciPy. |
| `t_two_sided_p` | Converts a t statistic and degrees of freedom to a two-sided p-value. |
| `t_critical` | Uses bisection to find the critical t value for the confidence interval. |
| `write_csv` | Writes named columns to a CSV. |
| `main` | Parses arguments, generates the common MC cloud, matches seeds, processes fronts and writes outputs. |

Numerical checks covered a known Cauchy/t(df=1) probability, the df=19 critical value, domination/duplicate invariance away from floating-point boundary ties, agreement with every archived HV, and agreement with all four archived secondary p-values. The optimizer itself was not rerun for this analysis.

## 10. Paper revision

The revised paper is based on the 11-page November 7 manuscript beginning “PROPOSAL PENELITIAN JATIM 2026,” by Cedric Gregory Maximillian Gunawan and Nicholas Chandra. The methods passage on page 6 identifies the two-sided paired t-test as the primary comparison. The results passage on page 8 reports its t statistic, p-value and 95% interval, without the Wilcoxon comparison. The original is preserved as the source; the delivered PDF is a revised copy. No claim of prospective preregistration has been added.

The PDF remains 11 pages. Both edited pages were visually inspected, no Wilcoxon text remains, and all nine unedited pages render pixel-identically to the source at the verification resolution.
