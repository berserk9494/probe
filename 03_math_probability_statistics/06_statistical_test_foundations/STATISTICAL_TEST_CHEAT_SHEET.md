# Statistical test and model cheat sheet

Use this sheet to select a method; use the linked notebooks for derivations, executable examples,
plots, assumptions, and reporting language. Selection starts with the scientific target and data
design—not with whichever normality test produces the preferred answer.

## Fast decision sequence

1. Identify the response: continuous, binary/proportion, count/rate, ordinal, or categorical.
2. Identify dependence: independent rows, paired rows, repeated rows within a device, or nested
   clusters such as measurements within devices within batches.
3. State the target: mean, median/quantile, rank/distribution, variance, probability, rate, or an
   adjusted regression coefficient.
4. Count the factors and covariates: one group factor, multiple crossed factors, or continuous
   adjustment variables.
5. Pre-specify the contrast and multiplicity family; then inspect raw-data and diagnostic plots.

For the device example discussed in this repository—several measurements from the same device at
different heating durations—the device is the independent experimental unit. Its 3–10 rows are
correlated repeats, not 3–10 new devices. A one-way ANOVA on all rows would understate uncertainty.

## Normality, fit, and scale diagnostics

Detailed notebook: [`01_normality_and_variance_tests.ipynb`](01_normality_and_variance_tests.ipynb).

| Question | Method and null target | Main assumptions | Package/function | Required input | Main output | Small example and action |
|---|---|---|---|---|---|---|
| Is one sample compatible with normality? | Shapiro–Wilk; $H_0$: sample distribution is normal | Independent numeric observations; meaningful power requires adequate $n$ | `scipy.stats.shapiro(x)` | One finite numeric vector | $W$, p-value | Residuals from one fitted group; use a Q–Q plot too |
| Is one sample compatible with normality, with tail sensitivity? | Anderson–Darling normality test; $H_0$: normal | Independent numeric observations | `statsmodels.stats.diagnostic.normal_ad(x)` | One finite numeric vector | $A^2$, fitted-normal p-value | Check heavy-tailed residuals; do not treat a large p-value as proof |
| Does a sample follow a fully specified distribution? | One-sample Kolmogorov–Smirnov (K–S); $H_0$: CDF equals the specified CDF | Continuous distribution; parameters fixed independently of tested data | `scipy.stats.kstest(x, cdf, args=...)` | Vector and fixed reference CDF | $D$, p-value | Compare calibrated sensor errors to a pre-specified $N(0,1)$ |
| Does a sample fit a distribution whose parameters are estimated? | Monte Carlo goodness-of-fit, avoiding the fitted-parameter K–S error | Correct fitting statistic and refitting procedure | `scipy.stats.goodness_of_fit(...)` | Data, distribution, fit choices, seeded RNG | statistic, Monte Carlo p-value | Fit normal mean/SD and simulate the same fitting process |
| Is the normal model visually plausible? | Q–Q plot; no hypothesis test | Points should be interpreted with sampling variability | `scipy.stats.probplot`; `tools.plot_multi_level_qq` | One vector or grouped DataFrame | Ordered-value plot | Curvature/tail departures matter more than tiny point noise |
| Do groups have equal scale robustly? | Median-centered Levene/Brown–Forsythe; $H_0$: equal population scales | Independent rows; similar-shape interpretation is simplest | `scipy.stats.levene(*groups, center='median')` | Two or more vectors | $W$, p-value | Compare batch variability when normality is doubtful |
| Do two normal populations have equal variances? | Classical two-sided F-test; $H_0:\sigma_1^2=\sigma_2^2$ | Independent normal samples; very sensitive to non-normality | `scipy.stats.f.cdf`/`sf` around $s_1^2/s_2^2$ | Two vectors, each $n\ge2$ and nonzero variance | $F$, df, two-sided p-value | Use only after normality is defensible; otherwise prefer Levene |

Never route solely from a histogram. Use histograms for shape, Q–Q plots for normal-reference
departures, residual-versus-fitted plots for variance/mean structure, and subject trajectories for
dependence.

## Independent mean tests and post-hoc comparisons

Detailed notebook: [`02_mean_tests_and_posthoc.ipynb`](02_mean_tests_and_posthoc.ipynb).

| Design/question | Method and null target | Key assumptions | Package/function | Input | Output/effect | Tiny example |
|---|---|---|---|---|---|---|
| Two independent means, equal variance justified | Pooled t-test; $H_0:\mu_1=\mu_2$ | Independent rows, approximately normal group errors, common variance | `scipy.stats.ttest_ind(..., equal_var=True)` | Two vectors | $t$, df, p-value; mean difference and CI | Different devices in batches A/B |
| Two independent means, unequal/unknown variance | Welch t-test; same $H_0$ | Independent rows; approximately normal means; no equal-variance requirement | `scipy.stats.ttest_ind(..., equal_var=False)` | Two vectors | $t$, Welch df, p-value; mean difference and CI | A has 8 devices, B has 25 and larger variance |
| Three or more independent means, one factor | One-way ANOVA; $H_0:\mu_1=\cdots=\mu_k$ | Independent rows, approximately normal errors, common variance | `scipy.stats.f_oneway(*groups)` | $k$ vectors | omnibus $F$, p-value, eta/omega-squared | Compare three independent batches |
| Three or more independent means, unequal variance | Welch ANOVA; equal-mean $H_0$ | Independent rows; approximately normal means; unequal variances allowed | `statsmodels.stats.oneway.anova_oneway(..., use_var='unequal')` | Values and group labels | Welch $F$, adjusted df, p-value | Four unequally sized production lines |
| Two crossed fixed factors | Two-way factorial ANOVA; main effects and interaction contrasts | Independent rows, suitable residuals, defensible variance model | `statsmodels.formula.api.ols` + `statsmodels.stats.anova.anova_lm` | Long DataFrame, response, factor columns | factor/interaction $F$, p-values, partial eta-squared | Independent devices assigned to batch × environment |
| Continuous covariate adjustment | ANCOVA, an ordinary linear model with factors and covariates | Linear covariate effect, residual assumptions; interaction if slopes differ | `smf.ols` + `anova_lm` | Response, factor, baseline/covariate | adjusted coefficients/means, CIs, tests | Compare batches adjusting for initial temperature |
| Pairwise after ordinary ANOVA | Tukey HSD; all pairwise mean contrasts | ANOVA-style independence/variance assumptions | `statsmodels.stats.multicomp.pairwise_tukeyhsd` | Values and labels | simultaneous CIs and already-adjusted p-values | A–B, A–C, B–C |
| Pairwise after Welch ANOVA | Games–Howell | Independent, approximately normal groups; unequal variance/size allowed | repository implementation using SciPy studentized range | Group vectors/labels | pair differences, Welch df, simultaneous p-values/CIs | Four groups with different SDs |
| Planned pairwise unequal-variance means | Pairwise Welch + Holm/other correction | Same as Welch; define correction family | `ttest_ind` + `statsmodels.stats.multitest.multipletests` | Selected pairs | raw/adjusted p-values, effect CIs | Three planned heating-duration contrasts |

With only two groups, the omnibus and pairwise test answer the same mean-null question, so a second
post-hoc row is redundant. Tukey and Games–Howell p-values are already multiplicity-adjusted and
must not be corrected a second time.

## Rank, distribution, and quantile targets

Detailed notebooks: [`03_rank_and_distribution_tests.ipynb`](03_rank_and_distribution_tests.ipynb)
and [`04_quantile_tests.ipynb`](04_quantile_tests.ipynb).

| Target | Method/null | Assumptions | Package/function | Input | Output/effect | Tiny example |
|---|---|---|---|---|---|---|
| Two independent rank distributions | Mann–Whitney U; equal pooled rank behavior under $H_0$ | Independent ordinal/continuous rows; ties handled; a pure location/median reading needs same shapes | `scipy.stats.mannwhitneyu` | Two vectors | $U$, p-value, probability of superiority/rank-biserial | Skewed independent cycle times |
| Three+ independent rank distributions | Kruskal–Wallis; equal rank distributions under $H_0$ | Independent rows; tie correction; similar shapes for location-only reading | `scipy.stats.kruskal` | $k$ vectors | $H$, p-value; follow with corrected pairs | Six non-normal batches |
| Conditional median | Quantile regression at $q=.5$; group coefficient/contrast is zero | Independent rows, correctly specified conditional quantile, enough observations | `statsmodels.regression.quantile_regression.QuantReg` | Response and design matrix | quantile difference, SE/CI, Wald p-value | Compare median latency |
| Conditional SLA/tail percentile | Quantile regression at requested $q$ | Same; extreme $q$ needs much more tail data | `QuantReg(...).fit(q=.90/.95)` | Response, factors/covariates | percentile contrast, CI, Wald test | Compare 95th-percentile temperature |

Mann–Whitney and Kruskal–Wallis are not automatically median tests: changes in spread or shape can
produce significance with identical medians. Quantile regression directly targets a specified
conditional percentile.

## Paired, repeated, and clustered designs

Detailed notebooks: [`05_paired_tests.ipynb`](05_paired_tests.ipynb) and
[`07_glm_lmm_glmm.ipynb`](07_glm_lmm_glmm.ipynb).

| Design/question | Method/null | Assumptions | Package/function | Required input | Main output | Tiny example |
|---|---|---|---|---|---|---|
| Two matched continuous conditions | Paired t-test; mean paired difference is zero | Correct one-to-one pairs; independent subjects; approximately normal differences | `scipy.stats.ttest_rel` | Two aligned vectors or subject-keyed wide data | $t$, df, p-value; mean-difference CI | Same device before/after heating |
| Two matched non-normal/ordinal conditions | Wilcoxon signed-rank; symmetric paired-difference distribution centered at zero | Correct pairs; independent subjects; zero/tie method chosen | `scipy.stats.wilcoxon` | Paired differences | signed-rank statistic, p-value; paired effect | Same subject's two ratings |
| One within-subject factor, complete balanced continuous rows | Repeated-measures ANOVA; within-condition means equal | Independent subjects, approximately normal errors, sphericity for 3+ levels | `statsmodels.stats.anova.AnovaRM` | Long data with subject, within factor, response | within-factor $F$, df, p-value | Every device measured at D1/D2/D3 once |
| Within + between fixed factors | Mixed-design/split-plot ANOVA; main and interaction nulls | Complete/balanced classical design, independent subjects, residual and sphericity conditions | specialist implementation; or an explicitly specified LMM | Subject ID, within factor, between factor, response | main/interaction tests | Device environment group × repeated duration |
| Repeated Gaussian output, unequal rows allowed | LMM random intercept; fixed-effect contrast is zero | Independent clusters; correct conditional mean/random structure; approximately Gaussian conditional errors | `statsmodels.formula.api.mixedlm`; `tools.mixed_level_analysis` | Long data, response, device ID, fixed factors/covariates | estimates/CIs/p-values, variance components, convergence | Output ~ environment × duration + `(1|device)` |
| Devices differ in response slope | LMM random intercept + slope | Enough devices/repeats to estimate covariance; numeric slope has meaning | `smf.mixedlm(..., re_formula='1 + Duration')` | Long repeated continuous data | fixed effects, random covariance, residual diagnostics | Each device has its own heating slope |
| Repeated binary outcome | Binomial GLMM | Correct logit/family, clusters and random structure; enough clusters | `statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM` | Binary row, predictors, device ID | approximate posterior means/SDs, odds ratios, random-effect SD | Repeated pass/fail per device |
| Repeated count outcome | Poisson GLMM | Correct log link/count model; check overdispersion/zero inflation | `PoissonBayesMixedGLM` | Count row, predictors, device ID | approximate posterior means/SDs, rate ratios, random-effect SD | Fault count across durations per device |
| Repeated non-Gaussian population-average effect | GEE | Correct mean/link; independent clusters; enough clusters for robust covariance | `statsmodels.genmod.generalized_estimating_equations.GEE` | Response, predictors, cluster ID | marginal coefficients and robust SEs | Average pass probability over devices |

The statsmodels Bayesian mixed-GLM classes used here fit approximate variational-Bayes or MAP
models. Their posterior means/SDs are not classical GLMM p-values. An LMM is not a GLM: LMM adds
random effects to a Gaussian linear model; GLM changes the response family/link without random
effects; GLMM does both.

## Independent non-Gaussian regression and multivariate extensions

| Need | Method | Package/function | Input/output | Use when / warning |
|---|---|---|---|---|
| Independent binary probability | Logistic GLM | `statsmodels.api.GLM(..., family=Binomial())` | Binary response + design; log-odds, ORs, CIs, p-values, fitted probabilities | Rows truly independent; otherwise use GEE/GLMM |
| Independent count/rate | Poisson GLM | `GLM(..., family=Poisson(), offset=log_exposure)` | Counts, predictors, optional exposure; rate ratios and fitted counts | Check dispersion; consider negative binomial if needed |
| Multiple correlated continuous responses | MANOVA | `statsmodels.multivariate.manova.MANOVA` | Several response columns + predictors; multivariate test statistics | Question concerns a response vector, not repeated rows of one output |
| MANOVA plus covariates | MANCOVA | multivariate linear-model formulation | Multiple responses, factors, covariates | Requires multivariate residual/covariance assumptions |
| Categorical frequency table | Chi-square independence | `scipy.stats.chi2_contingency` | Contingency table; $\chi^2$, p-value, expected counts | Expected cells adequate |
| Sparse categorical table | Fisher exact | `scipy.stats.fisher_exact` | Usually a 2×2 table; odds ratio and exact p-value | Small expected counts |

## Multiplicity and uncertainty

Detailed notebook: [`06_multiplicity_and_bootstrap.ipynb`](06_multiplicity_and_bootstrap.ipynb).

| Goal | Method | Package/function | Output and interpretation |
|---|---|---|---|
| Strong family-wise control, simplest | Bonferroni | `multipletests(p, method='bonferroni')` | adjusted p-values; often conservative |
| Strong family-wise control, usually more power | Holm step-down | `multipletests(p, method='holm')` | adjusted p-values within the predeclared family |
| Control expected false-discovery proportion | Benjamini–Hochberg | `multipletests(p, method='fdr_bh')` | rejected set and FDR-adjusted p-values; not FWER control |
| Distribution-light interval for a statistic | Percentile bootstrap | resample with `numpy.random.default_rng(seed)` | empirical interval quantiles; resample clusters, not rows, for clustered data |

A correction family is the set of claims whose simultaneous error you intend to control. The
multi-level helpers correct pairwise p-values separately inside each hierarchy slice. That is not
automatically study-wide control across all slices.

## Repository helper map

| Helper | Valid role | Input | Returns/plots | Do not use for |
|---|---|---|---|---|
| `tools.multi_level_analysis` | Independent-group location/distribution analysis with hierarchy slicing | DataFrame, ordered grouping columns, numeric response, estimand/options | omnibus, descriptives, adjusted pairwise tables; optional normality plots | paired/repeated rows, causal claims, universal mode comparison |
| `tools.multi_level_analysis_2` | Same independent engine plus variance comparisons | Same | same tables plus pairwise variance table | correlated device repeats unless summarized to independent units appropriately |
| `tools.plot_multi_level_qq` | Grouped Q–Q diagnostics, optionally with histograms | DataFrame, group columns, response | Matplotlib figure/axes | deciding independence or proving normality |
| `tools.mixed_level_analysis` | Gaussian LMM for repeated continuous device measurements | Long DataFrame, response, subject ID, fixed-effect columns and model options | fitted model, omnibus/adjusted/pairwise/diagnostic tables | binary/count GLMM, arbitrary paired tests, automatic causal modeling |

## Plot checklist before reporting

- Independent continuous groups: jitter/box or violin plot, group sample sizes, Q–Q plots, and
  residual-versus-fitted plot for mean models.
- Paired data: paired-line/slope plot and histogram/Q–Q plot of paired differences.
- Repeated devices: all device trajectories plus population fitted line; conditional residual
  Q–Q and residual-versus-fitted plots; random-effect distribution with caution when clusters are few.
- Logistic/Poisson GLM: observed binned proportions/rates against fitted response-scale curves;
  influence and dispersion checks.
- GLMM: fitted conditional/marginal response, cluster-level patterns, posterior/random-effect
  summaries, and sensitivity to prior/random structure.

Always report the scientific target, null, design unit, assumptions, selected method, estimate and
uncertainty, raw and adjusted inference, practical scale, exclusions/missingness, and diagnostics.
