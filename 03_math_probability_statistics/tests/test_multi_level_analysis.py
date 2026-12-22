"""Branch, regression, invariant, and documentation tests for group analysis."""
from pathlib import Path
import json
import re
import inspect

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.stats.multitest import multipletests

import tools


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "03_math_probability_statistics" / "06_multi_level_statistical_analysis.ipynb"
REFERENCE = ROOT / "03_math_probability_statistics" / "06_multi_level_statistical_analysis.md"
FOUNDATIONS = ROOT / "03_math_probability_statistics" / "06_statistical_test_foundations"
CHEAT_SHEET = FOUNDATIONS / "STATISTICAL_TEST_CHEAT_SHEET.md"

FOUNDATION_METHOD_HEADINGS = {
    "01_normality_and_variance_tests.ipynb": (
        "shapiro–wilk normality test",
        "anderson–darling normality test",
        "kolmogorov–smirnov (k–s) goodness-of-fit test",
        "median-centered levene test (brown–forsythe test)",
        "classical two-sample variance $f$-test",
    ),
    "02_mean_tests_and_posthoc.ipynb": (
        "independent pooled two-sample t-test",
        "welch's independent two-sample t-test",
        "one-way anova",
        "two-way factorial anova",
        "welch anova",
        "tukey honestly significant difference",
        "games–howell post-hoc comparisons",
        "pairwise welch tests with correction",
    ),
    "03_rank_and_distribution_tests.ipynb": (
        "mann–whitney u",
        "kruskal–wallis",
    ),
    "04_quantile_tests.ipynb": (
        "quantiles and pinball loss",
        "global quantile-regression wald test",
        "pairwise quantile wald contrasts",
    ),
    "05_paired_tests.ipynb": (
        "paired-sample t-test",
        "wilcoxon signed-rank test",
        "repeated-measures anova",
        "mixed-design anova versus linear mixed-effects models",
    ),
    "06_multiplicity_and_bootstrap.ipynb": (
        "bonferroni correction",
        "holm step-down correction",
        "benjamini–hochberg false-discovery-rate correction",
        "percentile bootstrap confidence intervals",
    ),
    "07_glm_lmm_glmm.ipynb": (
        "generalized linear models (glm)",
        "linear mixed-effects models (lmm)",
        "generalized linear mixed models (glmm)",
    ),
}


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"gp": []}, ValueError),
        ({"gp": ("group",)}, ValueError),
        ({"gp": ["group", "group"]}, ValueError),
        ({"gp": ["missing"]}, ValueError),
        ({"values": "missing"}, ValueError),
        ({"gp": ["value"]}, ValueError),
        ({"alpha": 0}, ValueError),
        ({"alpha": 1}, ValueError),
        ({"normality_test": "typo"}, ValueError),
        ({"normality_assumption": "typo"}, ValueError),
        ({"show_normality_plots": 1}, TypeError),
        ({"normality_plot_max_cols": 0}, ValueError),
        ({"normality_plot_max_cols": True}, ValueError),
        ({"estimand": "typo"}, ValueError),
        ({"estimand": "mode"}, ValueError),
        ({"estimand": "quantile"}, ValueError),
        ({"estimand": "quantile", "quantile": 0}, ValueError),
        ({"estimand": "quantile", "quantile": 1}, ValueError),
        ({"estimand": "mean", "quantile": 0.5}, ValueError),
        ({"p_adj_method": "not-a-method"}, ValueError),
        ({"n_boot": 0}, ValueError),
        ({"n_boot": 1.5}, ValueError),
        ({"random_state": True}, ValueError),
    ],
)
def test_validation_matrix(frame_factory, kwargs, error):
    frame = frame_factory()
    call = {"df": frame, "gp": ["group"], "values": "value", **kwargs}
    with pytest.raises(error):
        tools.multi_level_analysis(**call)


def test_dataframe_and_numeric_validation():
    with pytest.raises(TypeError):
        tools.multi_level_analysis([], ["group"], "value")
    bad = pd.DataFrame({"group": ["A", "B"], "value": ["x", "y"]})
    with pytest.raises(TypeError):
        tools.multi_level_analysis(bad, ["group"], "value")


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"df": []}, TypeError),
        ({"gp": []}, ValueError),
        ({"gp": ("group",)}, ValueError),
        ({"gp": ["group", "group"]}, ValueError),
        ({"gp": ["missing"]}, ValueError),
        ({"values": "missing"}, ValueError),
        ({"gp": ["value"]}, ValueError),
        ({"max_cols": 0}, ValueError),
        ({"max_cols": True}, ValueError),
        ({"max_cols": 1.5}, ValueError),
        ({"include_histogram": 1}, TypeError),
        ({"show": 1}, TypeError),
    ],
)
def test_qq_plot_validation_matrix(frame_factory, kwargs, error):
    call = {
        "df": frame_factory(), "gp": ["group"], "values": "value",
        "show": False, **kwargs,
    }
    with pytest.raises(error):
        tools.plot_multi_level_qq(**call)


def test_qq_plot_numeric_and_empty_validation():
    bad = pd.DataFrame({"group": ["A", "B"], "value": ["x", "y"]})
    with pytest.raises(TypeError):
        tools.plot_multi_level_qq(bad, ["group"], "value", show=False)
    boolean = pd.DataFrame({"group": ["A", "B"], "value": [True, False]})
    with pytest.raises(TypeError):
        tools.plot_multi_level_qq(boolean, ["group"], "value", show=False)
    empty = pd.DataFrame({"group": ["A", "B"], "value": [np.nan, np.inf]})
    with pytest.raises(ValueError, match="No complete finite"):
        tools.plot_multi_level_qq(empty, ["group"], "value", show=False)


def test_qq_plot_matches_scipy_and_does_not_mutate(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 2), sizes=12)
    frame = pd.concat([
        frame,
        pd.DataFrame({"group": ["A", None], "value": [np.inf, 5.0]}),
    ], ignore_index=True)
    original = frame.copy(deep=True)
    monkeypatch.setattr(tools.plt, "show", lambda: pytest.fail("show=False called plt.show"))
    figures = tools.plot_multi_level_qq(frame, ["group"], "value", show=False)
    try:
        assert list(figures) == [()]
        figure = figures[()]
        assert len(figure.axes) == 2
        sample = frame.loc[
            (frame["group"] == "A") & np.isfinite(frame["value"]), "value"
        ].to_numpy()
        theoretical, ordered = stats.probplot(sample, dist="norm", fit=False)
        plotted = np.asarray(figure.axes[0].collections[0].get_offsets(), dtype=float)
        assert np.allclose(plotted[:, 0], theoretical)
        assert np.allclose(plotted[:, 1], ordered)
        assert figure.axes[0].get_title() == "group=A (n=12)"
        assert figure._suptitle.get_text() == "Normal Q–Q plots — Overall"
        pd.testing.assert_frame_equal(frame, original)
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_qq_plot_hierarchy_layout_order_and_show(frame_factory, monkeypatch):
    parts = []
    for site in ["North", "South"]:
        for shift in ["Day", "Night"]:
            part = frame_factory(offsets=(0, 2, 4), sizes=8)
            part["site"], part["shift"] = site, shift
            parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    show_calls = []
    monkeypatch.setattr(tools, "display", lambda *figures: show_calls.append(figures))
    figures = tools.plot_multi_level_qq(
        frame, ["site", "shift", "group"], "value", max_cols=2, show=True
    )
    try:
        assert list(figures) == [
            ("North", "Day"), ("North", "Night"),
            ("South", "Day"), ("South", "Night"),
        ]
        assert len(show_calls) == 1 and len(show_calls[0]) == 4
        assert all(image.data for image in show_calls[0])
        for key, figure in figures.items():
            assert len(figure.axes) == 4
            assert [axis.get_title().split()[0] for axis in figure.axes[:3]] == [
                "group=A", "group=B", "group=C",
            ]
            assert not figure.axes[3].get_visible()
            assert " | ".join([f"site={key[0]}", f"shift={key[1]}"]) in figure._suptitle.get_text()
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_qq_plot_singleton_and_constant_annotations():
    frame = pd.DataFrame({
        "group": ["singleton", "constant", "constant", "constant", "regular", "regular", "regular"],
        "value": [2.0, 5.0, 5.0, 5.0, 1.0, 2.0, 4.0],
    })
    figures = tools.plot_multi_level_qq(frame, ["group"], "value", max_cols=2, show=False)
    try:
        axes = figures[()].axes
        assert "Singleton" in axes[0].texts[0].get_text()
        assert "Constant sample" in axes[1].texts[0].get_text()
        assert not axes[3].get_visible()
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_combined_normality_plot_has_histogram_and_qq_for_each_group(frame_factory):
    frame = frame_factory(offsets=(0, 2), sizes=12)
    figures = tools.plot_multi_level_qq(
        frame, ["group"], "value", max_cols=2,
        include_histogram=True, show=False,
    )
    try:
        figure = figures[()]
        assert len(figure.axes) == 4
        assert figure.axes[0].get_title() == "Histogram: group=A (n=12)"
        assert figure.axes[1].get_title() == "Histogram: group=B (n=12)"
        assert figure.axes[2].get_title() == "Normal Q-Q: group=A (n=12)"
        assert figure.axes[3].get_title() == "Normal Q-Q: group=B (n=12)"
        assert figure.axes[0].patches
        sample = frame.loc[frame["group"] == "A", "value"].to_numpy()
        theoretical, ordered = stats.probplot(sample, dist="norm", fit=False)
        plotted = np.asarray(figure.axes[2].collections[0].get_offsets(), dtype=float)
        assert np.allclose(plotted[:, 0], theoretical)
        assert np.allclose(plotted[:, 1], ordered)
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_manual_normality_assumption_controls_auto_estimand_and_is_auditable(
    frame_factory,
):
    frame = frame_factory(offsets=(0, 2), sizes=25)
    normal, _ = tools.multi_level_analysis(
        frame, ["group"], "value", normality_assumption="normal",
        show_normality_plots=False,
    )
    non_normal, _ = tools.multi_level_analysis(
        frame, ["group"], "value", normality_assumption="non_normal",
        show_normality_plots=False,
    )
    assert normal["Estimand_Used"].iloc[0] == "mean"
    assert normal["Comparison Test"].iloc[0] == "T-test (equal variances)"
    assert normal["Normality_Assumption"].iloc[0] == "normal"
    assert normal["Normality_Check"].iloc[0] == "Manual assumption: all groups normal"
    assert normal["A Normality Test"].iloc[0] == "Manual assumption (normal)"
    assert np.isnan(normal["A Normality P-Value"].iloc[0])
    assert non_normal["Estimand_Used"].iloc[0] == "distribution"
    assert non_normal["Comparison Test"].iloc[0] == "Mann-Whitney U (distribution/ranks)"
    assert non_normal["Normality_Assumption"].iloc[0] == "non_normal"
    assert non_normal["A Normal"].iloc[0] == False


def test_manual_assumption_triggers_plots_only_when_requested(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 2), sizes=12)
    calls = []

    def record_plot(*args, **kwargs):
        calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(tools, "plot_multi_level_qq", record_plot)
    tools.multi_level_analysis(
        frame, ["group"], "value", normality_assumption="normal",
        normality_plot_max_cols=2,
    )
    assert len(calls) == 1
    assert calls[0][1] == {
        "max_cols": 2, "include_histogram": True, "show": True,
    }

    calls.clear()
    tools.multi_level_analysis(
        frame, ["group"], "value", normality_assumption="non_normal",
        show_normality_plots=False,
    )
    assert calls == []
    tools.multi_level_analysis(frame, ["group"], "value")
    assert calls == []


def test_manual_assumption_controls_pairwise_f_test_validity(frame_factory):
    frame = frame_factory(offsets=(0, 1), sizes=20)
    _, _, normal_variance = tools.multi_level_analysis_2(
        frame, ["group"], "value", normality_assumption="normal",
        show_normality_plots=False,
    )
    _, _, non_normal_variance = tools.multi_level_analysis_2(
        frame, ["group"], "value", normality_assumption="non-normal",
        show_normality_plots=False,
    )
    assert normal_variance["F-Test Valid"].iloc[0]
    assert not non_normal_variance["F-Test Valid"].iloc[0]
    assert np.isnan(non_normal_variance["F-Test P-Value"].iloc[0])


def test_manual_assumption_does_not_run_a_numerical_normality_test(
    frame_factory, monkeypatch,
):
    frame = frame_factory(offsets=(0, 2), sizes=20)
    monkeypatch.setattr(
        tools.stats, "shapiro",
        lambda *args, **kwargs: pytest.fail("manual mode called Shapiro-Wilk"),
    )
    monkeypatch.setattr(
        tools, "normal_ad",
        lambda *args, **kwargs: pytest.fail("manual mode called Anderson-Darling"),
    )
    main, _ = tools.multi_level_analysis(
        frame, ["group"], "value", normality_assumption="normal",
        show_normality_plots=False,
    )
    assert main["Comparison Test"].iloc[0] == "T-test (equal variances)"


def test_manual_normality_api_is_shared_and_documented():
    for helper in (tools.multi_level_analysis, tools.multi_level_analysis_2):
        parameters = inspect.signature(helper).parameters
        assert parameters["normality_assumption"].default == "auto"
        assert parameters["show_normality_plots"].default is True
        assert parameters["normality_plot_max_cols"].default == 3

    notebook = NOTEBOOK.read_text(encoding="utf-8")
    reference = REFERENCE.read_text(encoding="utf-8")
    for term in (
        "normality_assumption='normal'",
        "normality_assumption='non_normal'",
        "show_normality_plots=False",
        "include_histogram=True",
    ):
        assert term in notebook
    for term in (
        'normality_assumption="auto"',
        'normality_assumption="normal"',
        'normality_assumption="non_normal"',
        "include_histogram=True",
    ):
        assert term in reference


def test_cleaning_is_consistent_and_does_not_mutate():
    frame = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B", None],
        "value": [1.0, 2.0, np.nan, 4.0, 5.0, np.inf, 9.0],
    })
    original = frame.copy(deep=True)
    main1, _ = tools.multi_level_analysis(frame, ["group"], "value")
    main2, _, _ = tools.multi_level_analysis_2(frame, ["group"], "value")
    pd.testing.assert_frame_equal(frame, original)
    assert main1["Rows_Dropped"].iloc[0] == 3
    assert main2["Rows_Dropped"].iloc[0] == 3
    assert main1["A Count"].iloc[0] == main2["A Count"].iloc[0] == 2


def test_all_invalid_rows_raise():
    frame = pd.DataFrame({"group": ["A", "B"], "value": [np.nan, np.inf]})
    with pytest.raises(ValueError, match="No complete finite"):
        tools.multi_level_analysis(frame, ["group"], "value")


@pytest.mark.parametrize("n, expected", [(3, "Shapiro-Wilk"), (50, "Shapiro-Wilk"), (51, "Anderson-Darling")])
def test_normality_auto_boundary(frame_factory, n, expected):
    frame = frame_factory(sizes=n)
    main, _ = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert main["A Normality Test"].iloc[0] == expected


@pytest.mark.parametrize("forced, expected", [("shapiro", "Shapiro-Wilk"), ("anderson", "Anderson-Darling")])
def test_forced_normality_diagnostic(frame_factory, forced, expected):
    frame = frame_factory(sizes=20)
    main, _ = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="mean", normality_test=forced
    )
    assert main["A Normality Test"].iloc[0] == expected


def test_anderson_route_uses_statsmodels_normal_ad(frame_factory):
    frame = frame_factory(sizes=60)
    sample = frame.loc[frame.group == "A", "value"].to_numpy()
    expected_statistic, expected_pvalue = normal_ad(sample)
    result = tools._normality_result(sample, "anderson", 0.05)
    assert result["test"] == "Anderson-Darling"
    assert result["statistic"] == pytest.approx(expected_statistic)
    assert result["pvalue"] == pytest.approx(expected_pvalue)
    source = inspect.getsource(tools._normality_result)
    assert "normal_ad(a)" in source
    assert "stats.anderson" not in source


def test_ks_is_educational_not_a_multi_level_route(frame_factory):
    with pytest.raises(ValueError, match="normality_test"):
        tools.multi_level_analysis(
            frame_factory(), ["group"], "value", normality_test="ks"
        )


def test_ks_fixed_and_fitted_reference_examples():
    probabilities = (np.arange(40) + 0.5) / 40
    normal = stats.norm.ppf(probabilities)
    skewed = stats.expon.ppf(probabilities)
    fixed_normal = stats.kstest(normal, "norm", alternative="two-sided")
    fixed_skewed = stats.kstest(skewed, "norm", alternative="two-sided")
    fitted_normal = stats.goodness_of_fit(
        stats.norm, normal, statistic="ks", n_mc_samples=199, rng=7
    )
    fitted_skewed = stats.goodness_of_fit(
        stats.norm, skewed, statistic="ks", n_mc_samples=199, rng=7
    )
    for result in (fixed_normal, fixed_skewed, fitted_normal, fitted_skewed):
        assert 0 <= result.statistic <= 1
        assert 0 <= result.pvalue <= 1
    assert fixed_normal.pvalue > 0.05 and fixed_skewed.pvalue < 0.05
    assert fitted_normal.pvalue > 0.05 and fitted_skewed.pvalue < 0.05


def test_two_group_equal_variance_matches_scipy(frame_factory):
    frame = frame_factory(offsets=(0, 0.8), scales=(1, 1), sizes=40)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    a = frame.loc[frame.group == "A", "value"]
    b = frame.loc[frame.group == "B", "value"]
    statistic, pvalue = stats.ttest_ind(a, b, equal_var=True)
    assert main["Comparison Test"].iloc[0] == "T-test (equal variances)"
    assert main["Test Statistic"].iloc[0] == pytest.approx(statistic)
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(pvalue)
    assert posthoc.empty


def test_two_group_welch_matches_scipy(frame_factory):
    frame = frame_factory(offsets=(0, 2), scales=(1, 5), sizes=(30, 70))
    main, _ = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    a = frame.loc[frame.group == "A", "value"]
    b = frame.loc[frame.group == "B", "value"]
    statistic, pvalue = stats.ttest_ind(a, b, equal_var=False)
    assert "Welch's T-test" in main["Comparison Test"].iloc[0]
    assert main["Test Statistic"].iloc[0] == pytest.approx(statistic)
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(pvalue)


def test_skewed_two_group_auto_is_mann_whitney_in_both_versions(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 2), sizes=40)
    first = tools.multi_level_analysis(frame, ["group"], "value")[0]
    second = tools.multi_level_analysis_2(frame, ["group"], "value")[0]
    assert first["Comparison Test"].iloc[0].startswith("Mann-Whitney")
    assert second["Comparison Test"].iloc[0] == first["Comparison Test"].iloc[0]
    assert first["Estimand_Used"].iloc[0] == "distribution"


def test_three_group_anova_and_tukey_direction(frame_factory):
    frame = frame_factory(offsets=(0, 3, 6), scales=(1, 1, 1), sizes=30)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    expected = stats.f_oneway(*(frame.loc[frame.group == g, "value"] for g in "ABC"))
    assert main["Comparison Test"].iloc[0] == "One-Way ANOVA (equal variances)"
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(expected.pvalue)
    assert len(posthoc) == 3
    assert set(posthoc["Adjustment_Method"]) == {"tukey_hsd"}
    assert np.allclose(posthoc["P_Value"], posthoc["P_Value_adj"])
    ab = posthoc.query("Group1 == 'A' and Group2 == 'B'").iloc[0]
    assert ab["Mean_Difference"] == pytest.approx(-3.0)
    assert ab["Mean_CI_Lower"] <= ab["Mean_Difference"] <= ab["Mean_CI_Upper"]


def test_welch_anova_uses_games_howell(frame_factory):
    frame = frame_factory(offsets=(0, 5, 12), scales=(1, 3, 7), sizes=35)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert main["Comparison Test"].iloc[0] == "Welch ANOVA (unequal variances)"
    assert len(posthoc) == 3
    assert set(posthoc["Adjustment_Method"]) == {"games-howell"}
    assert posthoc["P_Value"].between(0, 1).all()
    assert np.allclose(posthoc["P_Value"], posthoc["P_Value_adj"])


def test_distribution_global_and_pairwise_correction(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 3, 7), sizes=35)
    main, posthoc = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution", random_state=4, n_boot=40
    )
    expected = stats.kruskal(*(frame.loc[frame.group == g, "value"] for g in "ABC"))
    assert main["Comparison Test"].iloc[0].startswith("Kruskal-Wallis")
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(expected.pvalue)
    raw = posthoc["P_Value"].to_numpy()
    adjusted = multipletests(raw, method="holm")[1]
    assert np.allclose(posthoc["P_Value_adj"], adjusted)
    assert posthoc["Metric_Difference"].isna().all()
    assert posthoc["Effect_Size"].between(-1, 1).all()


@pytest.mark.parametrize("estimand, quantile", [("median", None), ("quantile", 0.1), ("quantile", 0.9), ("quantile", 0.95)])
def test_quantile_routes_and_outputs(frame_factory, estimand, quantile):
    frame = frame_factory(offsets=(0, 2, 4), sizes=50)
    kwargs = {"estimand": estimand}
    if quantile is not None:
        kwargs["quantile"] = quantile
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", **kwargs)
    q = 0.5 if estimand == "median" else quantile
    assert main["Comparison Test"].iloc[0] == f"Quantile regression Wald test (q={q:g})"
    assert main["Analysis_Status"].iloc[0] == "OK"
    assert len(posthoc) == 3
    assert posthoc["Metric_CI_Lower"].le(posthoc["Metric_CI_Upper"]).all()


def test_explicit_non_normal_mean_does_not_change_estimand(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 2, 4), sizes=40)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert main["Estimand_Used"].iloc[0] == "mean"
    assert main["Comparison Test"].iloc[0] == "Welch ANOVA (unequal variances)"
    assert "asymptotic" in main["Analysis_Note"].iloc[0]
    assert set(posthoc["Adjustment_Method"]) == {"holm"}


def test_adjustment_is_separate_for_each_hierarchy_slice(frame_factory):
    base = frame_factory("exponential", offsets=(0, 3, 7), sizes=30)
    frame = pd.concat([base.assign(lab="L1"), base.assign(lab="L2")], ignore_index=True)
    _, posthoc = tools.multi_level_analysis(
        frame, ["lab", "group"], "value", estimand="distribution",
        random_state=1, n_boot=20,
    )
    for _, section in posthoc.groupby("Category"):
        expected = multipletests(section["P_Value"], method="holm")[1]
        assert np.allclose(section["P_Value_adj"], expected)


def test_hierarchical_parent_columns_and_order(frame_factory):
    base = frame_factory(offsets=(0, 1), sizes=20)
    frame = pd.concat([
        base.assign(site="S2", lab="L1"),
        base.assign(site="S1", lab="L2"),
        base.assign(site="S1", lab="L1"),
    ], ignore_index=True)
    main, _ = tools.multi_level_analysis(frame, ["site", "lab", "group"], "value")
    assert list(main.index) == ["S2 > L1", "S1 > L2", "S1 > L1"]
    assert list(main["site"]) == ["S2", "S1", "S1"]
    assert list(main["lab"]) == ["L1", "L2", "L1"]


def test_f_test_regression_unbalanced_equal_variances():
    a = stats.norm.ppf((np.arange(20) + 0.5) / 20)
    a = a / a.std(ddof=1)
    b = np.array([-1.0, 0.0, 1.0])
    frame = pd.DataFrame({"group": ["A"] * 20 + ["B"] * 3, "value": np.r_[a, b]})
    _, _, variances = tools.multi_level_analysis_2(frame, ["group"], "value", estimand="mean")
    row = variances.iloc[0]
    assert row["F-Test Valid"]
    assert 0 <= row["F-Test P-Value"] <= 1
    assert row["F-Test P-Value"] == pytest.approx(2 * min(
        stats.f.cdf(1.0, 19, 2), stats.f.sf(1.0, 19, 2)
    ))


def test_non_normal_and_zero_variance_skip_f_test(frame_factory):
    skew = frame_factory("exponential", offsets=(0, 1), sizes=30)
    _, _, skew_var = tools.multi_level_analysis_2(skew, ["group"], "value")
    assert not skew_var["F-Test Valid"].iloc[0]
    assert np.isnan(skew_var["F-Test P-Value"].iloc[0])
    constant = frame_factory("constant", offsets=(0, 1), sizes=5)
    _, _, constant_var = tools.multi_level_analysis_2(constant, ["group"], "value")
    assert not constant_var["F-Test Valid"].iloc[0]
    assert "positive sample variances" in constant_var["F-Test Note"].iloc[0]


def test_bootstrap_reproducibility_without_global_rng_mutation(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 3, 7), sizes=30)
    np.random.seed(123)
    before = np.random.get_state()
    first = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        random_state=99, n_boot=60,
    )[1]
    after = np.random.get_state()
    second = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        random_state=99, n_boot=60,
    )[1]
    assert np.array_equal(before[1], after[1])
    pd.testing.assert_series_equal(first["Mean_CI_Lower"], second["Mean_CI_Lower"])
    pd.testing.assert_series_equal(first["Median_CI_Upper"], second["Median_CI_Upper"])


def test_single_group_and_singleton_are_explicit():
    one = pd.DataFrame({"group": ["A"] * 4, "value": [1, 2, 3, 4]})
    main, posthoc = tools.multi_level_analysis(one, ["group"], "value")
    assert main["Analysis_Status"].iloc[0] == "Not testable"
    assert main["Variance Equal"].iloc[0] == "N/A"
    assert posthoc.empty
    singleton = pd.DataFrame({"group": ["A", "B", "B"], "value": [1, 2, 3]})
    result = tools.multi_level_analysis(singleton, ["group"], "value")[0]
    assert "at least two observations" in result["Analysis_Note"].iloc[0]


def test_stable_empty_schemas_and_v1_v2_parity(frame_factory):
    frame = frame_factory(offsets=(0, 0), sizes=20)
    main1, post1 = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    main2, post2, variance = tools.multi_level_analysis_2(frame, ["group"], "value", estimand="mean")
    pd.testing.assert_frame_equal(main1, main2)
    pd.testing.assert_frame_equal(post1, post2)
    assert set(tools._POSTHOC_BASE_COLUMNS).issubset(post1.columns)
    assert set(tools._VARIANCE_BASE_COLUMNS).issubset(variance.columns)


def test_rsd_uses_absolute_mean_and_zero_is_undefined():
    frame = pd.DataFrame({
        "group": ["A"] * 4 + ["B"] * 4,
        "value": [-3, -2, -2, -1, -1, -1, 1, 1],
    })
    main, _ = tools.multi_level_analysis(frame, ["group"], "value", estimand="distribution")
    assert main["A RSD (%)"].iloc[0] >= 0
    assert np.isnan(main["B RSD (%)"].iloc[0])


def test_engineered_case_catalog(case_catalog):
    catalog, expected = case_catalog
    for case_id in ("normal_equal_effect", "normal_unequal_effect", "skew_shift"):
        frame = catalog.loc[catalog.case_id == case_id, ["group", "value"]].copy()
        spec = expected[case_id]
        main, posthoc = tools.multi_level_analysis(
            frame, ["group"], "value", estimand=spec["estimand"],
            random_state=5, n_boot=30,
        )
        assert main["Comparison Test"].iloc[0] == spec["global_test"]
        assert bool(main["Significant Difference"].iloc[0]) is spec["expected_significant"]
        assert len(posthoc) == spec["pair_count"]
        assert set(posthoc["Adjustment_Method"]) == {spec["posthoc_method"]}


@pytest.mark.parametrize("distribution", ["normal", "exponential", "t", "lognormal", "tied", "constant"])
@pytest.mark.parametrize("group_count", [2, 3, 4, 6])
def test_property_style_output_invariants(frame_factory, distribution, group_count):
    offsets = tuple(float(i) for i in range(group_count))
    frame = frame_factory(distribution, offsets=offsets, sizes=12)
    main, posthoc, variances = tools.multi_level_analysis_2(
        frame, ["group"], "value", estimand="distribution",
        random_state=7, n_boot=10,
    )
    assert len(main) == 1
    for table, columns in ((main, ["P_Value (Group Comparison)"]),
                           (posthoc, ["P_Value", "P_Value_adj"]),
                           (variances, ["Levene's Test P-Value", "F-Test P-Value"])):
        for column in columns:
            finite = table[column].dropna()
            assert finite.between(0, 1).all()
    assert len(variances) == group_count * (group_count - 1) // 2


def test_documentation_and_notebook_cover_supported_routes():
    markdown = REFERENCE.read_text(encoding="utf-8").lower()
    notebook = NOTEBOOK.read_text(encoding="utf-8").lower()
    for term in ("estimand", "mean", "median", "quantile", "distribution", "mode",
                 "tukey", "games–howell", "mann–whitney", "kruskal–wallis",
                 "null hypothesis", "assumption"):
        assert term in markdown
        assert term in notebook
    assert "ignores normality" not in notebook


def _read_notebook(path, require_ids=False):
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert isinstance(payload["cells"], list) and payload["cells"]
    if require_ids:
        ids = [cell.get("id") for cell in payload["cells"]]
        assert all(ids) and len(ids) == len(set(ids))
    return payload


def test_foundation_notebook_catalog_and_family_ownership():
    actual = {path.name for path in FOUNDATIONS.glob("*.ipynb")}
    assert actual == set(FOUNDATION_METHOD_HEADINGS)

    headings_by_notebook = {}
    for filename in FOUNDATION_METHOD_HEADINGS:
        notebook = _read_notebook(FOUNDATIONS / filename, require_ids=True)
        markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "markdown"
        ).lower()
        headings_by_notebook[filename] = {
            line.removeprefix("## ").strip()
            for line in markdown.splitlines() if line.startswith("## ")
        }

    for owner, expected_headings in FOUNDATION_METHOD_HEADINGS.items():
        for heading in expected_headings:
            assert heading in headings_by_notebook[owner]
            assert all(
                heading not in headings
                for filename, headings in headings_by_notebook.items()
                if filename != owner
            )


@pytest.mark.parametrize("filename", FOUNDATION_METHOD_HEADINGS)
def test_foundation_notebook_teaching_contract(filename):
    notebook = _read_notebook(FOUNDATIONS / filename, require_ids=True)
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    ).lower()
    code_text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    for required in (
        "purpose", "h_0", "h_1", "assumptions", "report",
        "limitation", "p-value", "do not reject",
    ):
        assert required in markdown
    assert "assert " in code_text
    assert "tools.multi_level_analysis(" not in code_text
    assert "tools.multi_level_analysis_2(" not in code_text
    assert "filterwarnings" not in code_text
    assert "simplefilter" not in code_text
    assert "from scipy" in code_text or "from statsmodels" in code_text


@pytest.mark.parametrize("filename", FOUNDATION_METHOD_HEADINGS)
def test_foundation_markdown_uses_portable_balanced_math_delimiters(filename):
    notebook = _read_notebook(FOUNDATIONS / filename, require_ids=True)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        source = "".join(cell.get("source", []))
        for legacy in (r"\(", r"\)", r"\[", r"\]"):
            assert legacy not in source
        assert source.count("$") % 2 == 0
        bold_spans = re.findall(r"\*\*([^*\n]+)\*\*", source)
        assert all("$" not in span for span in bold_spans)


def test_foundation_notebooks_cover_required_examples_and_warnings():
    combined = {
        filename: (FOUNDATIONS / filename).read_text(encoding="utf-8").lower()
        for filename in FOUNDATION_METHOD_HEADINGS
    }
    expected_terms = {
        "01_normality_and_variance_tests.ipynb": (
            "q–q plot", "constant", "sparse", "skewed", "heavy-tailed",
            "kolmogorov–smirnov", "lilliefors problem", "goodness_of_fit",
            "not specifically a normality test",
        ),
        "02_mean_tests_and_posthoc.ipynb": (
            "welch–satterthwaite", "studentized range", "already-adjusted",
            "two-way anova", "interaction", "partial eta squared",
        ),
        "03_rank_and_distribution_tests.ipynb": (
            "probability of superiority", "rank-biserial", "ties", "not automatically",
        ),
        "04_quantile_tests.ipynb": (
            "50th percentile", "pinball", "global wald", "pairwise", "extreme quantiles",
        ),
        "05_paired_tests.ipynb": (
            "subject", "incomplete", "duplicated", "zeros", "ties",
            "repeated-measures anova", "friedman", "mixed-effects",
            "sphericity", "anovarm", "mixed-design",
        ),
        "06_multiplicity_and_bootstrap.ipynb": (
            "correction family", "per-slice", "study-wide", "seed", "cluster",
        ),
        "07_glm_lmm_glmm.ipynb": (
            "logistic", "poisson", "random intercept", "random slope",
            "variational-bayes", "posterior", "odds ratio", "rate ratio",
            "conditional residual", "not classical", "convergence",
        ),
    }
    for filename, terms in expected_terms.items():
        for term in terms:
            assert term in combined[filename]


def test_application_links_all_foundations_before_first_helper_call():
    notebook = _read_notebook(NOTEBOOK)
    first_call = next(
        index for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
        and "tools.multi_level_analysis(" in "".join(cell.get("source", []))
    )
    prefix = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"][:first_call]
    )
    for filename in FOUNDATION_METHOD_HEADINGS:
        assert filename in prefix
    assert "paired/repeated data do **not** route through either helper" in prefix.lower()


def test_reference_and_readme_link_foundation_series():
    readme = (ROOT / "03_math_probability_statistics" / "README.md").read_text(
        encoding="utf-8"
    )
    reference = REFERENCE.read_text(encoding="utf-8")
    assert "06_statistical_test_foundations/" in readme
    assert "06_statistical_test_foundations/" in reference
    assert "STATISTICAL_TEST_CHEAT_SHEET.md" in readme
    assert "STATISTICAL_TEST_CHEAT_SHEET.md" in reference
    assert "paired tests are educational alternatives" in reference.lower()


def test_model_family_notebook_has_two_examples_and_plots_per_family():
    notebook = _read_notebook(FOUNDATIONS / "07_glm_lmm_glmm.ipynb", require_ids=True)
    cells = {cell["id"]: "".join(cell.get("source", [])) for cell in notebook["cells"]}
    expected = {
        "glm-logistic-example": ("smf.glm", "plt."),
        "glm-poisson-example": ("smf.glm", "plt."),
        "lmm-random-intercept-example": ("smf.mixedlm", "plt."),
        "lmm-random-slope-example": ("smf.mixedlm", "plt."),
        "glmm-binomial-example": ("BinomialBayesMixedGLM", "plt."),
        "glmm-poisson-example": ("PoissonBayesMixedGLM", "plt."),
    }
    for cell_id, required_terms in expected.items():
        assert cell_id in cells
        assert all(term in cells[cell_id] for term in required_terms)
        assert "assert " in cells[cell_id]


def test_statistical_cheat_sheet_has_selection_inputs_outputs_and_all_families():
    sheet = CHEAT_SHEET.read_text(encoding="utf-8").lower()
    for filename in FOUNDATION_METHOD_HEADINGS:
        assert filename.lower() in sheet
    for term in (
        "required input", "main output", "package/function", "assumptions",
        "shapiro", "anderson", "kolmogorov", "levene", "f-test",
        "pooled t-test", "welch t-test", "one-way anova", "two-way factorial anova",
        "tukey", "games–howell", "mann–whitney", "kruskal–wallis",
        "quantile regression", "paired t-test", "wilcoxon", "repeated-measures anova",
        "mixed-design", "bonferroni", "holm", "benjamini–hochberg", "bootstrap",
        "logistic glm", "poisson glm", "lmm", "glmm", "gee", "ancova",
        "manova", "mancova", "chi-square", "fisher exact",
        "tools.multi_level_analysis", "tools.mixed_level_analysis", "plot checklist",
    ):
        assert term in sheet
    assert "posterior means/sds are not classical glmm p-values" in sheet


def test_notebook_contains_comprehensive_group_and_subgroup_examples():
    notebook = NOTEBOOK.read_text(encoding="utf-8").lower()
    for section in (
        "two, three, four, and six groups",
        "strongly unbalanced groups",
        "one parent level versus two parent levels",
        "four-column hierarchy",
        "null results, sparse groups, and constant values",
        "holm, bonferroni, and false-discovery-rate corrections",
        "several metrics across sites and production lines",
        "reusable result-audit pattern",
        "optional hierarchy-aware q–q plots",
        "tools.plot_multi_level_qq(",
    ):
        assert section in notebook


def test_notebook_contains_executable_solutions_for_all_extended_exercises():
    notebook = NOTEBOOK.read_text(encoding="utf-8").lower()
    for number in range(1, 11):
        assert f"solution {number}" in notebook
    for concept in (
        "third shift",
        "empty planned slice",
        "reverse comparison order",
        "negatively correlated with variance",
        "equal means but different 95th percentiles",
        "equal medians but different distributions",
        "repeated observations violate independence",
        "pre-specify a confirmatory factory question",
        "compare holm, bonferroni, and benjamini",
        "report every global and pairwise result",
    ):
        assert concept in notebook
    assert "these are not unanswered tasks" in notebook
    assert "multipletests(raw9, method=method9)" in notebook
    assert "one omnibus result plus six pairwise results" in notebook


@pytest.mark.parametrize("estimand, q", [("median", 0.5), ("quantile", 0.1),
                                          ("quantile", 0.5), ("quantile", 0.9)])
def test_two_group_quantile_routes_match_direct_wald(frame_factory, estimand, q):
    frame = frame_factory(offsets=(0, 2), scales=(1, 1), sizes=60)
    kwargs = {"estimand": estimand}
    if estimand == "quantile":
        kwargs["quantile"] = q
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", **kwargs)

    design = np.column_stack([
        np.ones(len(frame)), (frame["group"].to_numpy() == "B").astype(float)
    ])
    direct = QuantReg(frame["value"].to_numpy(), design).fit(q=q, vcov="robust", max_iter=5000)
    direct_wald = direct.wald_test(np.array([[0.0, 1.0]]), scalar=True)
    assert main["Comparison Test"].iloc[0] == f"Quantile regression Wald test (q={q:g})"
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(
        float(np.asarray(direct_wald.pvalue).squeeze())
    )
    assert posthoc.empty


def test_two_group_explicit_non_normal_mean_is_welch(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 2), sizes=45)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    a = frame.loc[frame.group == "A", "value"]
    b = frame.loc[frame.group == "B", "value"]
    expected = stats.ttest_ind(a, b, equal_var=False)
    assert main["Estimand_Used"].iloc[0] == "mean"
    assert main["Comparison Test"].iloc[0] == "Welch's T-test (unequal variances)"
    assert main["P_Value (Group Comparison)"].iloc[0] == pytest.approx(expected.pvalue)
    assert "asymptotic" in main["Analysis_Note"].iloc[0]
    assert posthoc.empty


@pytest.mark.parametrize(
    "group_count, scales, expected",
    [
        (2, (1, 1), "T-test (equal variances)"),
        (2, (1, 5), "Welch's T-test (unequal variances)"),
        (3, (1, 1, 1), "One-Way ANOVA (equal variances)"),
        (3, (1, 3, 7), "Welch ANOVA (unequal variances)"),
    ],
)
def test_auto_and_explicit_mean_agree_for_normal_routes(
    frame_factory, group_count, scales, expected
):
    offsets = tuple(3 * i for i in range(group_count))
    frame = frame_factory("normal", offsets=offsets, scales=scales, sizes=40)
    auto = tools.multi_level_analysis(frame, ["group"], "value", estimand="auto")[0]
    explicit = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")[0]
    assert auto["Estimand_Used"].iloc[0] == explicit["Estimand_Used"].iloc[0] == "mean"
    assert auto["Comparison Test"].iloc[0] == explicit["Comparison Test"].iloc[0] == expected
    assert auto["P_Value (Group Comparison)"].iloc[0] == pytest.approx(
        explicit["P_Value (Group Comparison)"].iloc[0]
    )


@pytest.mark.parametrize(
    "group_count, auto_test, mean_test, distribution_test",
    [
        (2, "Mann-Whitney U (distribution/ranks)",
         "Welch's T-test (unequal variances)", "Mann-Whitney U (distribution/ranks)"),
        (3, "Kruskal-Wallis (distribution/ranks)",
         "Welch ANOVA (unequal variances)", "Kruskal-Wallis (distribution/ranks)"),
    ],
)
def test_auto_mean_and_distribution_diverge_explicitly_on_non_normal_data(
    frame_factory, group_count, auto_test, mean_test, distribution_test
):
    offsets = tuple(2 * i for i in range(group_count))
    frame = frame_factory("exponential", offsets=offsets, sizes=40)
    auto = tools.multi_level_analysis(frame, ["group"], "value", estimand="auto")[0]
    mean = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")[0]
    distribution = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution"
    )[0]
    assert auto["Comparison Test"].iloc[0] == auto_test
    assert mean["Comparison Test"].iloc[0] == mean_test
    assert distribution["Comparison Test"].iloc[0] == distribution_test
    assert auto["Estimand_Used"].iloc[0] == "distribution"
    assert mean["Estimand_Used"].iloc[0] == "mean"


@pytest.mark.parametrize("method", ["bonferroni", "fdr_bh"])
def test_additional_multiple_testing_methods_match_statsmodels(frame_factory, method):
    frame = frame_factory("exponential", offsets=(0, 0.8, 1.7, 3.0), sizes=36)
    _, posthoc = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        p_adj_method=method, random_state=2, n_boot=20,
    )
    expected_reject, expected_p, *_ = multipletests(
        posthoc["P_Value"].to_numpy(), method=method, alpha=0.05
    )
    assert np.allclose(posthoc["P_Value_adj"], expected_p)
    assert np.array_equal(posthoc["Significant_adj"].to_numpy(dtype=bool), expected_reject)


def test_games_howell_matches_studentized_range_reference(frame_factory):
    frame = frame_factory(offsets=(0, 5, 12), scales=(1, 3, 7), sizes=35)
    _, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    row = posthoc.query("Group1 == 'A' and Group2 == 'B'").iloc[0]
    a = frame.loc[frame.group == "A", "value"].to_numpy()
    b = frame.loc[frame.group == "B", "value"].to_numpy()
    difference = a.mean() - b.mean()
    term_a, term_b = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(term_a + term_b)
    dof = (term_a + term_b) ** 2 / (
        term_a ** 2 / (len(a) - 1) + term_b ** 2 / (len(b) - 1)
    )
    q_statistic = np.sqrt(2) * abs(difference) / se
    expected_p = stats.studentized_range.sf(q_statistic, 3, dof)
    critical = stats.studentized_range.ppf(0.95, 3, dof) / np.sqrt(2)
    assert row["P_Value"] == pytest.approx(expected_p)
    assert row["Mean_CI_Lower"] == pytest.approx(difference - critical * se)
    assert row["Mean_CI_Upper"] == pytest.approx(difference + critical * se)


def test_f_ratio_below_above_one_and_reversed_order():
    q = stats.norm.ppf((np.arange(30) + 0.5) / 30)
    below = pd.DataFrame({
        "group": ["A"] * 30 + ["B"] * 30,
        "value": np.r_[q, 2 * q],
    })
    above = pd.DataFrame({
        "group": ["A"] * 30 + ["B"] * 30,
        "value": np.r_[2 * q, q],
    })
    below_row = tools.multi_level_analysis_2(
        below, ["group"], "value", estimand="mean"
    )[2].iloc[0]
    above_row = tools.multi_level_analysis_2(
        above, ["group"], "value", estimand="mean"
    )[2].iloc[0]
    assert below_row["F_Value"] == pytest.approx(0.25)
    assert above_row["F_Value"] == pytest.approx(4.0)
    assert below_row["F-Test P-Value"] == pytest.approx(above_row["F-Test P-Value"])
    assert 0 <= below_row["F-Test P-Value"] <= 1


def test_custom_alpha_changes_decision_not_pvalue(frame_factory):
    frame = frame_factory(offsets=(0, 0.6), scales=(1, 1), sizes=30)
    at_five = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="mean", alpha=0.05
    )[0]
    at_one = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="mean", alpha=0.01
    )[0]
    pvalue = at_five["P_Value (Group Comparison)"].iloc[0]
    assert 0.01 < pvalue < 0.05
    assert at_one["P_Value (Group Comparison)"].iloc[0] == pytest.approx(pvalue)
    assert bool(at_five["Significant Difference"].iloc[0])
    assert not bool(at_one["Significant Difference"].iloc[0])


def test_quantile_model_failure_is_reported_not_raised(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 2, 4), sizes=20)

    def fail_fit(*args, **kwargs):
        raise np.linalg.LinAlgError("engineered singular quantile fit")

    monkeypatch.setattr(tools, "_fit_quantile_model", fail_fit)
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="median")
    assert main["Analysis_Status"].iloc[0] == "Not testable"
    assert np.isnan(main["P_Value (Group Comparison)"].iloc[0])
    assert "LinAlgError" in main["Analysis_Note"].iloc[0]
    assert posthoc.empty


def test_numpy_generator_random_state_is_supported(frame_factory):
    frame = frame_factory("exponential", offsets=(0, 3, 7), sizes=30)
    first = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        random_state=np.random.default_rng(123), n_boot=30,
    )[1]
    second = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        random_state=np.random.default_rng(123), n_boot=30,
    )[1]
    assert np.allclose(first["Mean_CI_Lower"], second["Mean_CI_Lower"])
    assert np.allclose(first["Median_CI_Upper"], second["Median_CI_Upper"])


def test_unused_categorical_group_levels_are_ignored(frame_factory):
    frame = frame_factory(offsets=(0, 1), sizes=25)
    frame["group"] = pd.Categorical(frame["group"], categories=["A", "B", "UNUSED"])
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert main["Comparison Test"].iloc[0] == "T-test (equal variances)"
    assert "UNUSED Count" not in main.columns
    assert posthoc.empty


def test_mixed_group_label_types_work_for_distribution_analysis():
    probabilities = (np.arange(24) + 0.5) / 24
    base = stats.expon.ppf(probabilities)
    labels = [1, "B", 3.5]
    frame = pd.DataFrame({
        "group": np.repeat(np.asarray(labels, dtype=object), len(base)),
        "value": np.concatenate([base, base + 3, base + 7]),
    })
    main, posthoc = tools.multi_level_analysis(
        frame, ["group"], "value", estimand="distribution",
        random_state=4, n_boot=20,
    )
    assert main["Comparison Test"].iloc[0] == "Kruskal-Wallis (distribution/ranks)"
    assert len(posthoc) == 3
    assert set(posthoc["Group1"]) | set(posthoc["Group2"]) == set(labels)


def test_colliding_category_labels_remain_distinguishable(frame_factory):
    base = frame_factory(offsets=(0, 1), sizes=15)
    first = base.assign(parent_a="x > y", parent_b="z")
    second = base.assign(parent_a="x", parent_b="y > z")
    frame = pd.concat([first, second], ignore_index=True)
    main, _ = tools.multi_level_analysis(
        frame, ["parent_a", "parent_b", "group"], "value", estimand="mean"
    )
    assert len(main) == 2
    assert main.index.tolist() == ["x > y > z", "x > y > z"]
    assert set(zip(main["parent_a"], main["parent_b"])) == {
        ("x > y", "z"), ("x", "y > z")
    }


def test_remaining_validation_failure_branches(frame_factory):
    frame = frame_factory()
    with pytest.raises(TypeError, match="values must be a column name"):
        tools.multi_level_analysis(frame, ["group"], 123)
    with pytest.raises(ValueError, match="requires quantile=None or quantile=0.5"):
        tools.multi_level_analysis(
            frame, ["group"], "value", estimand="median", quantile=0.4
        )
    with pytest.raises(ValueError, match="random_state"):
        tools.multi_level_analysis(
            frame, ["group"], "value", random_state=object()
        )


def test_normality_library_exception_becomes_untestable(monkeypatch):
    def fail_shapiro(*args, **kwargs):
        raise RuntimeError("engineered Shapiro failure")

    monkeypatch.setattr(tools.stats, "shapiro", fail_shapiro)
    result = tools._normality_result([1.0, 2.0, 4.0], "shapiro", 0.05)
    assert result["test"] == "Not testable"
    assert result["normal"] is None
    assert np.isnan(result["pvalue"])


def test_zero_standard_error_helpers_return_defined_unavailable_results():
    constant_a = np.ones(5)
    constant_b = np.ones(5) * 2
    se, dof = tools._welch_df_and_se(constant_a, constant_b)
    assert np.isnan(se) and np.isnan(dof)
    row = tools._games_howell_rows(
        {"A": constant_a, "B": constant_b, "C": np.ones(5) * 3},
        ["A", "B", "C"], 0.05,
    )[0]
    assert np.isnan(row[3])
    assert np.isnan(row[4])
    assert np.isnan(row[5])


def test_levene_exception_is_reported_as_unavailable(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 2, 4), sizes=20)

    def fail_levene(*args, **kwargs):
        raise RuntimeError("engineered Levene failure")

    monkeypatch.setattr(tools.stats, "levene", fail_levene)
    main, _, variances = tools.multi_level_analysis_2(
        frame, ["group"], "value", estimand="mean"
    )
    assert np.isnan(main["P_Value (Levene's Test)"].iloc[0])
    assert main["Variance Equal"].iloc[0] == "N/A"
    assert variances["Levene's Test P-Value"].isna().all()


def test_nonfinite_levene_pvalue_takes_unknown_variance_route(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 2), sizes=20)
    monkeypatch.setattr(tools.stats, "levene", lambda *args, **kwargs: (0.0, np.nan))
    main, _ = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert np.isnan(main["P_Value (Levene's Test)"].iloc[0])
    assert main["Variance Equal"].iloc[0] == "N/A"
    assert main["Comparison Test"].iloc[0] == "Welch's T-test (unequal variances)"


def test_selected_test_nonfinite_pvalue_is_not_misreported(frame_factory, monkeypatch):
    frame = frame_factory(offsets=(0, 1), sizes=20)
    monkeypatch.setattr(tools.stats, "ttest_ind", lambda *args, **kwargs: (np.nan, np.nan))
    main, posthoc = tools.multi_level_analysis(frame, ["group"], "value", estimand="mean")
    assert main["Analysis_Status"].iloc[0] == "Not testable"
    assert np.isnan(main["P_Value (Group Comparison)"].iloc[0])
    assert "undefined p-value" in main["Analysis_Note"].iloc[0]
    assert posthoc.empty
