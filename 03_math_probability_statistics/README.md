# 03 - Math, Probability, Statistics, Optimization

The mathematical toolkit behind ML: linear algebra, probability, and gradient-based optimization.

## Planned notebooks

- `01_linear_algebra.ipynb` - vectors, matrices, dot product, norms, eigen-decomposition
- `02_probability_bayes_mle_map.ipynb` - covariance/correlation, Bayes, MLE vs MAP
- `03_pca_svd.ipynb` - PCA and SVD intuition + implementation
- `04_gradient_descent_optimization.ipynb` - bias-variance, GD/SGD, learning-rate effects
- `05_numerical_stability.ipynb` - log-sum-exp, stable softmax, why avoid explicit matrix inverse
- `06_statistical_test_foundations/` - standalone prerequisite series used before the integrated multi-level tutorial:
  - `01_normality_and_variance_tests.ipynb` - Shapiro–Wilk, Anderson–Darling, fixed/fitted-reference K–S, Q–Q plots, Levene, and the variance F-test
  - `02_mean_tests_and_posthoc.ipynb` - pooled/Welch t, one-way/two-way/Welch ANOVA, interactions, Tukey, Games–Howell, and pairwise Welch
  - `03_rank_and_distribution_tests.ipynb` - Mann–Whitney, probability of superiority, rank-biserial effect, and Kruskal–Wallis
  - `04_quantile_tests.ipynb` - medians, arbitrary percentiles, pinball loss, quantile regression, and Wald contrasts
  - `05_paired_tests.ipynb` - paired tests, repeated-measures/mixed-design ANOVA, and the bridge to mixed-effects modeling
  - `06_multiplicity_and_bootstrap.ipynb` - Bonferroni, Holm, Benjamini–Hochberg, correction families, and percentile bootstrap
  - `07_glm_lmm_glmm.ipynb` - logistic/Poisson GLM, random-intercept/random-slope LMM, Bayesian binomial/Poisson GLMM, and diagnostic plots
  - `STATISTICAL_TEST_CHEAT_SHEET.md` - compact method-selection guide with package, input, output, assumptions, effect, and example for every covered test/model
- `06_multi_level_statistical_analysis.ipynb` - executable tutorial for independent hierarchical comparisons plus the separate repeated-device mixed-effects helper
- `06_multi_level_statistical_analysis.md` - mathematical hypotheses, assumptions, routing tables, effect sizes, corrections, and interpretation reference for the independent and mixed-effects helpers
- `07_effect_size_power_sample_size.ipynb` - Cohen's d / Hedges' g / Cliff's delta, Type I/II errors, statistical power, sample size & MDE
- `08_ab_testing.ipynb` - end-to-end A/B testing: design, sample size, proportion/mean analysis, peeking, SRM, CUPED
- `09_hypothesis_testing_resampling.ipynb` - p-value interpretation, bootstrap CIs, permutation tests, p-hacking, correlation types, chi-square
- `10_bayesian_causal_inference.ipynb` - Bayesian updating & A/B (Beta-Binomial), confounding, propensity weighting, difference-in-differences
- `11_conformal_prediction.ipynb` - split conformal (regression intervals & classification sets), finite-sample coverage guarantee, exchangeability, CQR for adaptive widths
