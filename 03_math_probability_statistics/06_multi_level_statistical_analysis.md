# Multi-level statistical analysis: mathematics, routing, and interpretation

This is the canonical reference for `tools.multi_level_analysis`,
`tools.multi_level_analysis_2`, and the separate repeated-device helper
`tools.mixed_level_analysis`. The notebook with the same name is the executable tutorial.

For standalone derivations and direct SciPy/statsmodels examples before using the helpers, follow
the seven notebooks in [`06_statistical_test_foundations/`](06_statistical_test_foundations/):
normality/variance, independent means/post-hoc, ranks/distributions, quantiles, paired tests,
multiplicity/bootstrap, and GLM/LMM/GLMM model families. The standalone
[`STATISTICAL_TEST_CHEAT_SHEET.md`](06_statistical_test_foundations/STATISTICAL_TEST_CHEAT_SHEET.md)
is the short selection reference. Paired tests are educational alternatives; the two multi-level
helpers remain independent-group procedures.

## 1. Start with the scientific question

A statistical test is defined by its **estimand**: the population quantity or relationship that the
question is about. Normality does not choose the scientific question; it only affects which
procedure is reasonable after the estimand has been chosen.

| Question | `estimand` | Quantity tested |
|---|---|---|
| Do arithmetic averages differ? | `"mean"` | Population means |
| Does the central 50th percentile differ? | `"median"` | Conditional median |
| Does an SLA/tail percentile differ? | `"quantile"` | Conditional quantile `q` |
| Is one distribution generally shifted relative to another? | `"distribution"` | Ranks/distributions |
| Preserve the historical automatic path | `"auto"` | Mean if all groups look normal; ranks otherwise |
| Does variability differ? | use `multi_level_analysis_2` | Population scale/variance |

`mode` is intentionally not supported as a universal numeric estimand. For categorical data, test
the complete frequency table with chi-square or Fisher's exact test and describe its largest cell.
For continuous data, a mode depends on histogram bins or a kernel-density bandwidth; comparing it
requires a pre-specified density model and usually a bootstrap designed for that model.

## 2. Foundations and vocabulary

- An **observation** is one independent row used in a comparison.
- A **group** is one level of the last grouping column.
- A **response** is the numeric `values` column.
- A **parent slice** is one combination of all grouping columns except the last.
- A **statistic** is a sample quantity whose sampling distribution is used by a test.
- A **p-value** is the probability, under the null model, of a result at least as incompatible with
  that model as the observed statistic. It is not the probability that the null is true.
- `alpha` is the pre-chosen Type I error threshold. Type I error is a false positive; Type II error
  is a false negative. **Power** is `1 - Type II error probability` for a specified effect and design.
- An **effect size** says how large/directional an effect is. Statistical significance alone does not.
- A confidence interval is a procedure whose repeated-sampling coverage is the stated confidence
  level under its assumptions. It is not a posterior probability interval.

### What “multi-level” means here

For `gp=["Site", "Lab", "Method"]`:

```text
gp[:-1] = ["Site", "Lab"]  -> create a slice for each Site-Lab combination
gp[-1]  = "Method"         -> compare Method levels inside each slice
```

This is **stratified independent-group analysis**, not a multilevel/mixed-effects model. If the same
subject, machine, lot, patient, or site contributes correlated observations, ordinary independent
tests underestimate uncertainty. Use paired tests, repeated-measures methods, cluster-robust
inference, generalized estimating equations, or mixed-effects models as appropriate.

It is also not a two-way or three-way ANOVA. Each parent combination receives a separate one-way
test of `gp[-1]`; therefore the helpers do not estimate overall parent-factor effects or interactions.
Two-way factorial ANOVA is derived in `02_mean_tests_and_posthoc.ipynb`. Repeated-measures and
mixed-design ANOVA, plus their relationship to linear mixed models, are covered in
`05_paired_tests.ipynb`.

## 3. Data and diagnostic policy

Rows missing a grouping value or numeric response are removed. Infinite responses are also removed.
At least two groups and at least two observations per group are required for inference in a slice.
Untestable slices are retained in `main_df` with `Analysis_Status="Not testable"` and an explanation.

Diagnostics do not prove their assumptions. “Fail to reject normality” is not “prove normal.” Small
samples give normality tests little power, while huge samples detect harmless deviations. Graphs,
domain knowledge, balance, outliers, and the estimand remain important.

## 4. Normality diagnostics

### Shapiro–Wilk

The null hypothesis is

$$
H_0: X_1,\ldots,X_n \text{ are sampled from a normal distribution}.
$$

After ordering observations as $x_{(i)}$, its statistic is conceptually

$$
W=\frac{\left(\sum_i a_i x_{(i)}\right)^2}{\sum_i(x_i-\bar{x})^2},
$$

where the coefficients derive from expected normal order statistics. Small `W` and small p-values
indicate incompatibility with normality. The implementation uses Shapiro–Wilk for `3 <= n <= 50`.

### Anderson–Darling normality test

For ordered observations transformed by the fitted normal CDF $F$,

$$
A^2=-n-\frac{1}{n}\sum_{i=1}^n(2i-1)
\left[\log F(x_{(i)})+\log\{1-F(x_{(n+1-i)})\}\right].
$$

It weights tail deviations strongly. The implementation uses the p-value-producing statsmodels
version above `n=50`, so the requested `alpha` is respected.

Constant groups and groups with fewer than three observations report normality as untestable.

### Kolmogorov–Smirnov goodness-of-fit context

K–S compares an empirical CDF with a fully specified continuous reference CDF using

$$
D_n=\sup_x|F_n(x)-F_0(x)|.
$$

The ordinary `scipy.stats.kstest(sample, "norm")` p-value is calibrated only when the normal
parameters are fixed independently. Estimating mean and standard deviation from the same sample
creates the Lilliefors problem; use an adjusted or parametric-bootstrap procedure such as
`scipy.stats.goodness_of_fit(stats.norm, sample, statistic="ks")`. K–S is documented for method
selection but is not an automatic route in either multi-level helper; routing remains Shapiro–Wilk
for `3 <= n <= 50` and statsmodels `normal_ad` above 50.

### Normal Q–Q plots

`tools.plot_multi_level_qq(df, gp, values)` complements the numerical diagnostics with one normal
Q–Q panel for every comparison group `gp[-1]` inside each parent slice `gp[:-1]`. It applies the
same missing/nonfinite cleaning policy as the inference helpers and returns a dictionary mapping
parent-slice tuples to Matplotlib figures. With no parent columns, the sole key is `()`.

```python
figures = tools.plot_multi_level_qq(
    df, ["Site", "Method"], "Response", max_cols=3, show=True
)
```

Set `show=False` for tests, scripts, or saving figures later. Singleton and constant samples are
drawn but annotated as visually untestable. A Q–Q plot requires human interpretation: it does not
produce a p-value, prove normality, change the requested estimand, or automatically override the
test route.

### Automatic versus manual normality routing

Both helpers default to `normality_assumption="auto"`. In this mode each usable group is checked
with Shapiro-Wilk or Anderson-Darling, and those results control the automatic mean-versus-rank
route. `normality_test` selects the diagnostic used by this automatic mode; it does not declare that
the data are normal.

When study design, a pre-specified model, external validation, or expert judgment supports a manual
assumption, use one of:

```python
main, pairs = tools.multi_level_analysis(
    df,
    ["Site", "Method"],
    "Response",
    normality_assumption="normal",      # or "non_normal"
    show_normality_plots=True,           # the manual-mode default
    normality_plot_max_cols=3,
)
```

Manual mode applies the same choice to every group in every parent slice. It records
`Normality_Assumption`, labels each group diagnostic as a manual assumption, and leaves the
normality-test p-values as `NaN`; no numerical normality test was used to make that decision.
`normality_assumption="normal"` permits pooled/Welch mean routes and the classical variance F-test
when their other conditions hold. `normality_assumption="non_normal"` sends `estimand="auto"` to
rank/distribution inference and makes the classical F-test invalid. An explicit `estimand="mean"`
still targets means and uses Welch inference with a cautionary note.

Whenever the assumption is manual, the helper displays paired histogram and normal Q-Q subplots
for every comparison group through `tools.plot_multi_level_qq(..., include_histogram=True)`. The histogram includes a
fitted normal-density reference when estimable. Set `show_normality_plots=False` for automated
tests, batch jobs, or headless execution. The plots help audit the manual choice but cannot prove it.
They can also be requested without running inference:

```python
figures = tools.plot_multi_level_qq(
    df, ["Site", "Method"], "Response",
    max_cols=3, include_histogram=True, show=True,
)
```

## 5. Variance diagnostics and tests

### Median-centered Levene test

For observation $Y_{ij}$ in group $i$, define the absolute median deviation

$$
Z_{ij}=|Y_{ij}-\tilde{Y}_i|.
$$

Levene applies an ANOVA-style test to the $Z_{ij}$. Its null hypothesis is

$$
H_0:\sigma_1^2=\sigma_2^2=\cdots=\sigma_k^2.
$$

Median centering is robust to non-normal data. A small p-value is evidence of unequal scale; a large
p-value is not proof of equality. The global result routes mean analysis toward equal- or
unequal-variance procedures. Pairwise Levene p-values in `multi_level_analysis_2` are corrected
within each parent slice.

### Classical variance F-test

For two independent normal groups,

$$
F=\frac{s_1^2}{s_2^2}\sim F_{n_1-1,n_2-1}\quad\text{under }H_0:\sigma_1^2=\sigma_2^2.
$$

The exact two-sided p-value is

$$
p=\min\left(1,2\min\{P(F_\nu\le f),P(F_\nu\ge f)\}\right).
$$

It is highly sensitive to non-normality. It is therefore reported only when both normality checks
pass and both sample variances are positive. Otherwise `F-Test Valid=False`; use Levene.

## 6. Mean tests

Every mean test below has the null hypothesis that population means are equal. These hypotheses say
nothing directly about medians, modes, tail percentiles, or complete distribution shapes.

### Two-sample pooled t-test

Use for two independent, approximately normal groups with equal variances:

$$
H_0:\mu_1=\mu_2,
\quad
s_p^2=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2},
$$

$$
t=\frac{\bar X_1-\bar X_2}{s_p\sqrt{1/n_1+1/n_2}},
\quad df=n_1+n_2-2.
$$

### Welch t-test

Welch does not pool variances:

$$
t=\frac{\bar X_1-\bar X_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}},
$$

$$
\nu\approx
\frac{(s_1^2/n_1+s_2^2/n_2)^2}
{(s_1^2/n_1)^2/(n_1-1)+(s_2^2/n_2)^2/(n_2-1)}.
$$

It is preferred when variances or sample sizes differ. With explicit `estimand="mean"`, Welch is
also the fallback when normality is not established; the output warns that this is asymptotic and
can be unreliable with tiny samples, severe tails, or extreme outliers.

### One-way ANOVA

For `k >= 3` normal, equal-variance groups:

$$
H_0:\mu_1=\cdots=\mu_k,
\qquad F=\frac{MS_{between}}{MS_{within}}.
$$

A significant omnibus F says at least one population mean differs; it does not identify the pair.

### Welch ANOVA

Welch ANOVA uses inverse estimated-variance weights and an adjusted degrees-of-freedom approximation.
It tests equality of means without assuming equal variances. A significant result routes normal
data to Games–Howell and explicit non-normal mean analysis to pairwise Welch comparisons.

## 7. Mean post-hoc procedures

### Tukey honestly significant difference

After significant equal-variance ANOVA, Tukey uses the studentized range distribution:

$$
q=\frac{|\bar X_i-\bar X_j|}{SE_{pooled}}.
$$

Its p-values and simultaneous confidence intervals already control family-wise error across every
pair in the slice. They must not receive a second Holm adjustment. Output differences are always
`Group1 - Group2`, including the inversion needed from statsmodels' Tukey table.

### Games–Howell

Games–Howell is the unequal-variance counterpart. For each pair it uses

$$
SE_{ij}=\sqrt{s_i^2/n_i+s_j^2/n_j}
$$

with Welch–Satterthwaite degrees of freedom and the studentized range across `k` groups. It supports
unequal sample sizes and variances. Like Tukey, its p-values are already family-wise adjusted.

### Pairwise Welch

For explicit non-normal mean inference, pairwise Welch tests retain the mean estimand. Their raw
p-values are corrected with `p_adj_method`. This is often more honest than silently changing the
question to ranks, but it still relies on asymptotic behavior.

## 8. Rank and distribution tests

### Mann–Whitney U

For independent samples, Mann–Whitney ranks the pooled observations. One useful parameter is

$$
\theta=P(X_1>X_2)+\tfrac12P(X_1=X_2).
$$

The null can be expressed as $H_0:\theta=0.5$. Under the stronger identical-distribution null,
the two distributions coincide. The rank-biserial effect reported here is

$$
r_{rb}=\frac{2U_1}{n_1n_2}-1,
$$

which ranges from -1 to 1. Mann–Whitney is not generally a pure median test. Interpreting it as a
location/median test additionally requires similarly shaped distributions.

### Kruskal–Wallis

For `k >= 3`, rank all `N` observations and let $\bar R_i$ be the mean rank in group `i`:

$$
H=\frac{12}{N(N+1)}\sum_i n_i\bar R_i^2-3(N+1),
$$

with a tie correction. Its null is equal rank distributions. A significant result says at least one
group's ranks/distribution differ. Pairwise Mann–Whitney tests then receive a per-slice correction.
It is not automatically a test of means or medians.

## 9. Median and arbitrary percentile tests

The median is the `q=0.5` quantile. Quantile regression estimates coefficients by minimizing pinball
loss:

$$
\hat\beta_q=\arg\min_\beta\sum_i\rho_q(y_i-x_i^T\beta),
$$

$$
\rho_q(u)=u\{q-I(u<0)\}.
$$

With treatment-coded group indicators, the intercept is the reference-group quantile and the group
coefficients are quantile differences. The global Wald null hypothesis is

$$
H_0:\beta_{2,q}=\cdots=\beta_{k,q}=0,
$$

meaning all modeled group quantiles are equal. Significant omnibus tests with three or more groups
are followed by corrected pairwise linear contrasts. This directly targets a median, 90th
percentile, 95th percentile, or any other pre-specified `0 < q < 1`.

Extreme quantiles require much more data than central quantiles. Sparse samples, mass points, ties,
or singular fits can make asymptotic standard errors unreliable. Pre-specify `q`; searching many
percentiles creates another multiplicity problem.

## 10. Multiple-comparison control

If `m` hypotheses are each tested at level `alpha`, the probability of at least one false positive
usually exceeds `alpha`.

- **Bonferroni:** compare each raw p-value with `alpha/m`, or report `min(1, m p)`.
- **Holm:** order p-values and apply progressively less strict thresholds. It controls family-wise
  error and is never less powerful than simple Bonferroni.
- **Benjamini–Hochberg (`fdr_bh`):** controls the expected false-discovery proportion rather than the
  probability of any false discovery.

This implementation defines each parent slice as a separate post-hoc family. Tukey and
Games–Howell perform their own adjustment; other pairwise methods use `p_adj_method`.

## 11. Bootstrap confidence intervals

For descriptive differences under the rank path, independently resample each group with replacement,
compute `statistic(sample1*) - statistic(sample2*)`, repeat `n_boot` times, and take the
`alpha/2` and `1-alpha/2` percentiles. This is a percentile bootstrap interval.

`random_state` makes it reproducible without changing NumPy's global random state. Bootstrap
validity still depends on representative independent observations; clustered data need cluster
resampling, and very small or pathological samples need specialist methods.

## 12. Complete routing reference

### Two groups

| Request | Condition | Test | Post-hoc |
|---|---|---|---|
| `auto` | all normal, equal variance | pooled t | none; global is pairwise |
| `auto` | all normal, unequal/unknown variance | Welch t | none |
| `auto` | non-normal or unknown normality | Mann–Whitney | none |
| `mean` | normal and equal variance | pooled t | none |
| `mean` | otherwise | Welch t | none |
| `median`/`quantile` | estimable model | quantile-regression Wald | none |
| `distribution` | sufficient observations | Mann–Whitney | none |

### Three or more groups

| Request | Condition | Omnibus | Significant post-hoc |
|---|---|---|---|
| `auto`/`mean` | normal, equal variance | ANOVA | Tukey HSD |
| `auto`/`mean` | normal, unequal variance | Welch ANOVA | Games–Howell |
| `auto` | non-normal/unknown | Kruskal–Wallis | pairwise Mann–Whitney + correction |
| `mean` | non-normal/unknown | Welch ANOVA + note | pairwise Welch + correction |
| `median`/`quantile` | estimable model | quantile Wald | quantile contrasts + correction |
| `distribution` | sufficient observations | Kruskal–Wallis | pairwise Mann–Whitney + correction |

### Variance pairs

| Condition | Levene | F-test |
|---|---|---|
| both groups have at least two observations | reported and corrected | depends on next row |
| both normal and both sample variances positive | reported | exact two-sided F, corrected |
| non-normal, unknown normality, or zero variance | reported if possible | skipped with reason |

### Invalid or insufficient slices

| Situation | Behavior |
|---|---|
| fewer than two groups | `Not testable`, p-value `NaN` |
| any group has fewer than two observations | `Not testable`, explanatory note |
| constant/undefined diagnostic | diagnostic `N/A`; no false “normal/equal” claim |
| selected test returns undefined | retained as `Not testable` with reason |
| no complete finite rows in entire input | clear `ValueError` |

## 13. Reading the output

Canonical main columns are `Estimand_Requested`, `Estimand_Used`, `Comparison Test`, `Test Statistic`,
`P_Value (Group Comparison)`, `Normality_Assumption`, `Analysis_Status`, and `Analysis_Note`. Legacy `Means Test` and
`P_Value (Means Comparison)` remain for compatibility, but canonical columns should be preferred.

Pairwise results use `Metric1`, `Metric2`, `Metric_Difference`, interval bounds, `Effect_Size`, raw
and adjusted p-values, and `Adjustment_Method`. All directional differences are `Group1 - Group2`.
An empty post-hoc table is expected for two groups, a non-significant omnibus test, or an untestable
slice; its documented columns remain present.

## 14. Interpretation checklist

1. State the estimand and null hypothesis before looking at the data.
2. Confirm independence and the unit of analysis.
3. Plot raw data and inspect group sizes, outliers, ties, and missingness.
4. Read `Analysis_Status`, diagnostics, and selected test.
5. Interpret the omnibus result before post-hoc pairs.
6. Use adjusted p-values for multiplicity-controlled pair decisions.
7. Report effect estimates and intervals, not only significance.
8. Separate practical importance from statistical detectability.
9. Document exploratory choices, especially tested slices and quantiles.

## 15. Repeated-device mixed-effects helper

`tools.mixed_level_analysis` is a separate, intentionally limited path for one numeric output when
the same subject or device contributes repeated rows. It fits a Gaussian linear mixed model rather
than treating those rows as independent. For a random-intercept model,

$$
Y_{ij}=\mathbf{x}_{ij}^{T}\boldsymbol\beta+b_{0i}+\varepsilon_{ij},
\qquad b_{0i}\sim N(0,\tau^2),\quad \varepsilon_{ij}\sim N(0,\sigma^2).
$$

The fixed vector $\boldsymbol\beta$ represents population condition effects, while $b_{0i}$ gives
device $i$ its own baseline. Fixed-effect and slice comparisons use Wald contrasts. The function
preserves the reporting convention: `gp[:-1]` defines adjusted-mean table rows and `gp[-1]` is the
factor compared within each row.

A classical mixed-design ANOVA means fixed between-subject and within-subject factors under stricter
balance and sphericity assumptions. It is not synonymous with a general linear mixed-effects model.
The mixed model can represent the same fixed main effects and interactions while explicitly modeling
device/batch random effects and accommodating supported imbalance.

```python
fit, omnibus, adjusted, pairwise, diagnostics = tools.mixed_level_analysis(
    df,
    ["Environment", "Configuration", "Duration"],
    "Output",
    "DeviceID",
    batch="Batch",
    batch_effect="fixed",
    covariates=["TrialOrder"],
    interactions=[
        ("Environment", "Duration"),
        ("Configuration", "Duration"),
    ],
    p_adj_method="holm",
    show_diagnostic_plots=True,
)
```

The outputs are the fitted statsmodels result, global fixed-effect coefficient-block Wald tests,
slice-specific model-adjusted means and Wald tests, corrected pairwise contrasts, and model
diagnostics. Numeric covariates are held at their sample means. A fixed batch effect is averaged
equally across observed batches when adjusted means are constructed. `batch_effect="random"` fits
batch and device-within-batch random intercepts and requires each device to belong to one batch.

This helper does not automatically determine interactions, model irreversible heating carryover,
fit non-Gaussian outcomes, provide multivariate MANOVA/MANCOVA, or guarantee that a complex random
effect is estimable. Check convergence, boundary/singular variance estimates, conditional residuals,
independent top-level clusters, subject counts, and whether measurement order or cumulative exposure
must enter the model. See the mixed-effects section of
[`05_paired_tests.ipynb`](06_statistical_test_foundations/05_paired_tests.ipynb) for direct
statsmodels examples and the mathematics.

## 16. When these helpers are not appropriate

- Paired before/after data: paired t, Wilcoxon signed-rank, or a paired model.
- Repeated measurements beyond the supported Gaussian device/batch structure: a design-specific
  repeated-measures, mixed-effects, GEE, Bayesian, or serial-correlation model.
- Nested/clustered units: mixed-effects, GEE, or cluster-robust inference.
- Covariate adjustment: regression/ANCOVA rather than isolated group tests.
- Quantiles with random effects: quantile mixed models or appropriate bootstrap.
- Very small complex samples: exact/permutation methods with a defensible exchangeability design.
- Strong prior information or direct probability statements: Bayesian models.
- Adaptive data collection or repeated peeking: sequentially valid designs.

The helper is an auditable workflow for independent groups, not a substitute for study design.
