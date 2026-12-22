import pandas as pd
import tkinter as tk
from tkinter import filedialog
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
sns.set_theme()
from tabulate import tabulate
from ipywidgets import *
import plotly.express as px
from datetime import datetime
import scipy.stats as stats
from ipywidgets import widgets, HBox, VBox, Label, Layout, Button, FileUpload
from IPython.display import display, FileLink, Image
import os
import io
import tempfile
import scipy
import itertools
from math import ceil, sqrt
from plotly.subplots import make_subplots
from typing import Any, Dict, List, Optional, Sequence, Tuple
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
import statsmodels.stats.oneway as sm_oneway
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.regression.quantile_regression import QuantReg
from patsy import build_design_matrices

def select_data_files(sheet_name="Sheet1"):
    root = tk.Tk()
    root.wm_attributes('-topmost', 1)
    root.withdraw()

    file_types = [("Excel files", "*.xlsx"), ("CSV files", "*.csv")]

    file_paths = filedialog.askopenfilenames(title="Select Data Files", filetypes=file_types)

    dataframes = []
    if file_paths:
         for file_path in file_paths:
            if file_path.lower().endswith('.xlsx'):
                df = pd.read_excel(file_path,sheet_name=sheet_name, header=0) 
            elif file_path.lower().endswith('.csv'):
                df = pd.read_csv(file_path, header=0)
            dataframes.append(df)

    return dataframes

def pair_plot(data_frame):
    # Widgets for the dropdowns
    k = widgets.Dropdown(options=[None] + list(data_frame.columns), description='X', value=None)
    n = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Y', value=None)
    i = widgets.Dropdown(options=[None] + list(data_frame.columns), description='HUE', value=None)
    plot_output = widgets.Output()

    def common_filtering(change_k, change_n, change_i):
        # Only plot if all three values are selected and X, Y are numeric columns
        if None not in [change_k, change_n, change_i] and pd.api.types.is_numeric_dtype(data_frame[change_k]) and pd.api.types.is_numeric_dtype(data_frame[change_n]):
            plot_output.clear_output()
            with plot_output:
                jp = sns.jointplot(data=data_frame, x=change_k, y=change_n, hue=change_i, palette='Spectral', height=8)
                jp.ax_joint.legend(loc='upper right', bbox_to_anchor=(1.5, 1))
                plt.show()

    def dropdown_y(change):
        common_filtering(change.new, n.value, i.value)

    def dropdown_x(change):
        common_filtering(k.value, change.new, i.value)

    def dropdown_z(change):
        common_filtering(k.value, n.value, change.new)

    k.observe(dropdown_y, names='value')
    n.observe(dropdown_x, names='value')
    i.observe(dropdown_z, names='value')

    # Display widgets
    display(k)
    display(n)
    display(i)
    display(plot_output)

def calculate_statistics_gp(df, column_name):
    """
    Helper function to calculate statistics for the given column
    """
    def rsd(x):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / np.mean(x) * 100

    def q05(x):
        return x.quantile(0.05)

    def q95(x):
        return x.quantile(0.95)

    agg_funcs = {
        column_name: ['count', 'mean', 'std', 'median', 'min', 'max', rsd, q05, q95]
    }

    return df.agg(agg_funcs).reset_index()

def data_dist(df, hierarchy=[None], kind='pie', fig_size=(900,900), split=False):
    """
    Function to plot data distribution.
    
    Parameters:
      df (DataFrame): Input data.
      hierarchy (list): List of column names. The last column is used as the measure,
                        while the preceding columns define the grouping/hierarchy.
      kind (str): Type of plot. 'pie' for sunburst, 'tree' for treemap.
      fig_size (tuple): Size of the figure(s) (width, height).
      split (bool): If True and len(hierarchy)>1, split into subplots based on the unique 
                    values of the first hierarchy element. Otherwise, use a single plot.
                    
    Note: The helper function `calculate_statistics_gp` must be defined elsewhere.
    """
    
    if split and len(hierarchy) >2:
        groups = df[hierarchy[0]].unique()
        n_groups = len(groups)

        cols = ceil(sqrt(n_groups))
        rows = ceil(n_groups / cols)
        rows = 1
        cols = n_groups
        
        specs = [[{'type': 'domain'} for _ in range(cols)] for _ in range(rows)]
        fig = make_subplots(rows=rows, cols=cols, specs=specs, subplot_titles=[str(g) for g in groups],vertical_spacing=0.015, horizontal_spacing=0.001)
        
        # Use remaining hierarchy levels for each subplot
        new_hierarchy = hierarchy[1:]
        
        for i, group in enumerate(groups):
            df_sub = df[df[hierarchy[0]] == group]
            df_analysis = df_sub[new_hierarchy]
            df_grouped = df_analysis.groupby(by=new_hierarchy[:-1])
            df_stats = calculate_statistics_gp(df_grouped, new_hierarchy[-1])
            
            # Flatten the MultiIndex columns
            df_stats.columns = ["_".join(pair) for pair in df_stats.columns]
            df_stats.columns = [col.rstrip('_') for col in df_stats.columns]
            
            hover_data_suffixes = ['_median', '_std', '_rsd', '_q05', '_q95', '_min', '_max']
            hover_data_cols = [new_hierarchy[-1] + suffix for suffix in hover_data_suffixes]
            
            if kind == 'tree':
                subfig = px.treemap(
                    df_stats, path=new_hierarchy[:-1],
                    values=new_hierarchy[-1] + '_count',
                    color=new_hierarchy[-1] + '_mean',
                    color_continuous_scale='thermal',
                    hover_data=hover_data_cols
                )
            elif kind == 'pie':
                subfig = px.sunburst(
                    df_stats, path=new_hierarchy[:-1],
                    values=new_hierarchy[-1] + '_count',
                    color=new_hierarchy[-1] + '_mean',
                    color_continuous_scale='thermal',
                    hover_data=hover_data_cols,
                    width=fig_size[0], height=fig_size[1]
                )
                subfig.update_layout(title_text='Data Distribution')
            subfig.update_traces(textinfo='value+label')
            row_idx = i // cols + 1
            col_idx = i % cols + 1
            for trace in subfig.data:
                fig.add_trace(trace, row=row_idx, col=col_idx)
        
        fig.update_layout(height=fig_size[1]*rows, width=fig_size[0]*cols,
                          title_text="Data Distribution by " + hierarchy[0], title_x=0.5)
        # Hide the color bar
        fig.update_coloraxes(showscale=False)
        fig.show()
        return None  # Optionally, aggregate/return stats from all subplots if needed
    
    else:
        # Single plot for full dataframe (or when split==False)
        df_analysis = df[hierarchy]
        df_grouped = df_analysis.groupby(by=hierarchy[:-1])
        df_stats = calculate_statistics_gp(df_grouped, hierarchy[-1])
        
        df_stats.columns = ["_".join(pair) for pair in df_stats.columns]
        df_stats.columns = [col.rstrip('_') for col in df_stats.columns]
        
        hover_data_suffixes = ['_median', '_std', '_rsd', '_q05', '_q95', '_min', '_max']
        hover_data_cols = [hierarchy[-1] + suffix for suffix in hover_data_suffixes]
        
        if kind == 'tree':
            fig = px.treemap(
                df_stats, path=hierarchy[:-1],
                values=hierarchy[-1] + '_count',
                color=hierarchy[-1] + '_mean',
                color_continuous_scale='thermal',
                hover_data=hover_data_cols
            )
        elif kind == 'pie':
            fig = px.sunburst(
                df_stats, path=hierarchy[:-1],
                values=hierarchy[-1] + '_count',
                color=hierarchy[-1] + '_mean',
                color_continuous_scale='thermal',
                hover_data=hover_data_cols,
                width=fig_size[0], height=fig_size[1]
            )
            fig.update_layout(title_text='Data Distribution' , title_x=0.5)
        fig.update_traces(textinfo='value+label')
        fig.show()
        return df_stats


def box_or_violin_plot(data_frame,title =''):
    # Widgets for the dropdowns
    k = widgets.Dropdown(options=[None] + list(data_frame.columns), description='X', value=None)
    n = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Y', value=None)
    i = widgets.Dropdown(options=[None] + list(data_frame.columns), description='HUE', value=None)
    plot_type = widgets.Dropdown(options=['box', 'violin'], description='Plot Type', value='box')
    
    plot_output = widgets.Output()

    def common_filtering(change_k, change_n, change_i, change_plot_type, fig_width=25, fig_height=10):
        if None not in [change_k, change_n, change_i]  and pd.api.types.is_numeric_dtype(data_frame[change_n]):
            plot_output.clear_output()
            with plot_output:
                plt.figure(figsize=(fig_width, fig_height))
                if change_plot_type == 'box':
                    bp = sns.boxplot(data=data_frame, x=change_k, y=change_n, hue=change_i,showmeans=True, meanprops={"marker":"*",
                       "markerfacecolor":"white", "markeredgecolor":"black","markersize":"8"}, palette='Spectral')
                else:
                    should_split = len(data_frame[change_i].unique()) == 2
                    bp = sns.violinplot(data=data_frame, x=change_k, y=change_n, hue=change_i, palette='Spectral', split=should_split)
                
                bp.set_xticklabels(bp.get_xticklabels(), rotation=90)
                bp.set_title(title)
                bp.legend(loc='upper right', bbox_to_anchor=(1.1, 1))
                plt.tight_layout() 
                plt.show()

    def dropdown_y(change):
        common_filtering(change.new, n.value, i.value, plot_type.value)

    def dropdown_x(change):
        common_filtering(k.value, change.new, i.value, plot_type.value)

    def dropdown_z(change):
        common_filtering(k.value, n.value, change.new, plot_type.value)

    def dropdown_plot_type(change):
        common_filtering(k.value, n.value, i.value, change.new)

    k.observe(dropdown_y, names='value')
    n.observe(dropdown_x, names='value')
    i.observe(dropdown_z, names='value')
    plot_type.observe(dropdown_plot_type, names='value')

    # Display widgets
    display(k)
    display(n)
    display(i)
    display(plot_type)
    display(plot_output)


_MAIN_BASE_COLUMNS = [
    "Category", "Estimand_Requested", "Estimand_Used", "Comparison Test",
    "Test Statistic", "P_Value (Group Comparison)", "Normality_Check",
    "Normality_Assumption",
    "P_Value (Levene's Test)", "Variance Equal", "Means Test",
    "P_Value (Means Comparison)", "Significant Difference",
    "Analysis_Status", "Analysis_Note", "Rows_Dropped",
]

_POSTHOC_BASE_COLUMNS = [
    "Category", "Group1", "Group2", "Estimand_Used", "Metric_Label",
    "Metric1", "Metric2", "Metric_Difference", "Metric_CI_Lower",
    "Metric_CI_Upper", "Effect_Size", "Mean1", "Mean2",
    "Mean_Difference", "Mean_CI_Lower", "Mean_CI_Upper", "Median1",
    "Median2", "Median_Difference", "Median_CI_Lower", "Median_CI_Upper",
    "P_Value", "Significant_Difference", "P_Value_adj", "Significant_adj",
    "Adjustment_Method", "Analysis_Status", "Analysis_Note",
]

_VARIANCE_BASE_COLUMNS = [
    "Category", "Group1", "Group2", "Variance1", "Variance2", "F_Value",
    "Levene's Test P-Value", "Levene's Test P-Value_adj",
    "F-Test P-Value", "F-Test P-Value_adj",
    "Significant Difference (Levene)",
    "Significant Difference (Levene)_adj",
    "Significant Difference (F-Test)",
    "Significant Difference (F-Test)_adj", "Group1 Normal", "Group2 Normal",
    "F-Test Valid", "F-Test Note", "Adjustment_Method",
]


def _validate_multi_level_inputs(
    df, gp, values, alpha, normality_test, p_adj_method, n_boot,
    estimand, quantile, random_state, normality_assumption,
    show_normality_plots, normality_plot_max_cols,
):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not isinstance(gp, list) or not gp or not all(isinstance(c, str) for c in gp):
        raise ValueError("gp must be a non-empty list of column names")
    if len(set(gp)) != len(gp):
        raise ValueError("gp must not contain duplicate columns")
    if not isinstance(values, str):
        raise TypeError("values must be a column name")
    missing = [c for c in gp + [values] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if values in gp:
        raise ValueError("values must not also be a grouping column")
    if not pd.api.types.is_numeric_dtype(df[values]) or pd.api.types.is_bool_dtype(df[values]):
        raise TypeError("values must identify a numeric, non-boolean column")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)) or not 0 < float(alpha) < 1:
        raise ValueError("alpha must be a number strictly between 0 and 1")
    normality_test = str(normality_test).lower()
    if normality_test not in {"auto", "shapiro", "anderson"}:
        raise ValueError("normality_test must be 'auto', 'shapiro', or 'anderson'")
    normality_assumption = str(normality_assumption).lower().replace("-", "_")
    aliases = {"nonnormal": "non_normal", "not_normal": "non_normal"}
    normality_assumption = aliases.get(normality_assumption, normality_assumption)
    if normality_assumption not in {"auto", "normal", "non_normal"}:
        raise ValueError(
            "normality_assumption must be 'auto', 'normal', or 'non_normal'"
        )
    if not isinstance(show_normality_plots, (bool, np.bool_)):
        raise TypeError("show_normality_plots must be boolean")
    if (
        isinstance(normality_plot_max_cols, bool)
        or not isinstance(normality_plot_max_cols, (int, np.integer))
        or normality_plot_max_cols <= 0
    ):
        raise ValueError("normality_plot_max_cols must be a positive integer")
    estimand = str(estimand).lower()
    if estimand == "mode":
        raise ValueError(
            "Continuous mode is not a stable universal estimand. Use estimand='distribution' "
            "for numeric data or a contingency-table analysis for categorical data."
        )
    if estimand not in {"auto", "mean", "median", "quantile", "distribution"}:
        raise ValueError("estimand must be auto, mean, median, quantile, or distribution")
    if estimand == "median":
        if quantile is not None and not np.isclose(float(quantile), 0.5):
            raise ValueError("estimand='median' requires quantile=None or quantile=0.5")
        quantile = 0.5
    elif estimand == "quantile":
        if isinstance(quantile, bool) or not isinstance(quantile, (int, float, np.number)):
            raise ValueError("estimand='quantile' requires a numeric quantile")
        quantile = float(quantile)
        if not 0 < quantile < 1:
            raise ValueError("quantile must be strictly between 0 and 1")
    elif quantile is not None:
        raise ValueError("quantile is only valid with estimand='median' or 'quantile'")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    try:
        multipletests([1.0], method=p_adj_method)
    except Exception as exc:
        raise ValueError(f"Unsupported p_adj_method: {p_adj_method}") from exc
    if isinstance(random_state, bool):
        raise ValueError("random_state must not be boolean")
    try:
        rng = np.random.default_rng(random_state)
    except Exception as exc:
        raise ValueError("random_state must be accepted by numpy.random.default_rng") from exc
    return normality_test, estimand, quantile, rng, normality_assumption


def _normality_result(x, normality_test, alpha):
    a = np.asarray(x, dtype=float)
    if len(a) < 3:
        return {"test": "Not testable", "statistic": np.nan, "pvalue": np.nan, "normal": None}
    if np.ptp(a) == 0:
        return {"test": "Not testable (constant)", "statistic": np.nan, "pvalue": np.nan, "normal": None}
    selected = "anderson" if normality_test == "auto" and len(a) > 50 else normality_test
    if selected == "auto":
        selected = "shapiro"
    try:
        if selected == "shapiro":
            statistic, pvalue = stats.shapiro(a)
            label = "Shapiro-Wilk"
        else:
            statistic, pvalue = normal_ad(a)
            label = "Anderson-Darling"
        pvalue = float(pvalue)
        normal = bool(pvalue > alpha) if np.isfinite(pvalue) else None
        return {"test": label, "statistic": float(statistic), "pvalue": pvalue, "normal": normal}
    except Exception:
        return {"test": "Not testable", "statistic": np.nan, "pvalue": np.nan, "normal": None}


def _bootstrap_difference_ci(a, b, func, alpha, n_boot, rng):
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        diffs[i] = func(rng.choice(a, len(a), replace=True)) - func(
            rng.choice(b, len(b), replace=True)
        )
    return np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def _levene_is_defined(samples):
    """Levene's ANOVA is undefined when all absolute deviations are equal."""
    if len(samples) < 2 or any(len(sample) < 2 for sample in samples):
        return False
    deviations = np.concatenate([
        np.abs(np.asarray(sample, dtype=float) - np.median(sample))
        for sample in samples
    ])
    return bool(np.ptp(deviations) > 0)


def _welch_df_and_se(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    term1, term2 = v1 / len(a), v2 / len(b)
    se2 = term1 + term2
    if not np.isfinite(se2) or se2 <= 0:
        return np.nan, np.nan
    denominator = term1 ** 2 / (len(a) - 1) + term2 ** 2 / (len(b) - 1)
    return np.sqrt(se2), se2 ** 2 / denominator if denominator > 0 else np.inf


def _games_howell_rows(groups, levels, alpha):
    rows, k = [], len(levels)
    for g1, g2 in itertools.combinations(levels, 2):
        a, b = groups[g1], groups[g2]
        diff = float(np.mean(a) - np.mean(b))
        se, df_welch = _welch_df_and_se(a, b)
        if not np.isfinite(se):
            pvalue, low, high = np.nan, np.nan, np.nan
        else:
            q_stat = np.sqrt(2) * abs(diff) / se
            pvalue = float(stats.studentized_range.sf(q_stat, k, df_welch))
            critical = float(stats.studentized_range.ppf(1 - alpha, k, df_welch)) / np.sqrt(2)
            low, high = diff - critical * se, diff + critical * se
        rows.append((g1, g2, diff, low, high, pvalue))
    return rows


def _fit_quantile_model(sub, by, values, levels, q):
    group_values = sub[by].to_numpy()
    design = np.ones((len(sub), len(levels)), dtype=float)
    for j, level in enumerate(levels[1:], start=1):
        design[:, j] = (group_values == level).astype(float)
    fit = QuantReg(sub[values].to_numpy(dtype=float), design).fit(
        q=q, vcov="robust", max_iter=5000
    )
    if len(levels) == 2:
        restriction = np.array([[0.0, 1.0]])
    else:
        restriction = np.zeros((len(levels) - 1, len(levels)))
        restriction[:, 1:] = np.eye(len(levels) - 1)
    test = fit.wald_test(restriction, scalar=True)
    return fit, float(np.asarray(test.statistic).squeeze()), float(np.asarray(test.pvalue).squeeze())


def _quantile_prediction_vector(level, levels):
    vector = np.zeros(len(levels), dtype=float)
    vector[0] = 1.0
    if level != levels[0]:
        vector[levels.index(level)] = 1.0
    return vector


def _multi_level_analysis_engine(
    df, gp, values, *, alpha=0.05, normality_test="auto",
    p_adj_method="holm", n_boot=1000, estimand="auto", quantile=None,
    random_state=None, normality_assumption="auto",
    show_normality_plots=True, normality_plot_max_cols=3,
    include_variances=False,
):
    normality_test, estimand, quantile, rng, normality_assumption = (
        _validate_multi_level_inputs(
            df, gp, values, alpha, normality_test, p_adj_method, n_boot,
            estimand, quantile, random_state, normality_assumption,
            show_normality_plots, normality_plot_max_cols,
        )
    )
    finite = np.isfinite(df[values].astype(float).to_numpy())
    complete = df[gp + [values]].notna().all(axis=1).to_numpy() & finite
    work = df.loc[complete].copy()
    if work.empty:
        raise ValueError("No complete finite observations remain after cleaning")
    if normality_assumption != "auto" and show_normality_plots:
        plot_multi_level_qq(
            df, gp, values, max_cols=normality_plot_max_cols,
            include_histogram=True, show=True,
        )
    rows_dropped = len(df) - len(work)
    slice_cols, by = gp[:-1], gp[-1]
    if slice_cols:
        group_key = slice_cols[0] if len(slice_cols) == 1 else slice_cols
        raw_slices = list(work.groupby(group_key, sort=False, observed=True))
    else:
        raw_slices = [((), work)]

    main_rows, posthoc_rows, variance_rows = [], [], []
    for slice_id, (parent_key, sub) in enumerate(raw_slices):
        if not isinstance(parent_key, tuple):
            parent_key = (parent_key,)
        parent_info = dict(zip(slice_cols, parent_key))
        label = "Overall" if not slice_cols else " > ".join(map(str, parent_key))
        levels = list(pd.unique(sub[by]))
        grouped = {
            level: sub.loc[sub[by] == level, values].to_numpy(dtype=float)
            for level in levels
        }
        if normality_assumption == "auto":
            diagnostics = {
                level: _normality_result(grouped[level], normality_test, alpha)
                for level in levels
            }
        else:
            assumed_normal = normality_assumption == "normal"
            assumption_label = "normal" if assumed_normal else "non-normal"
            diagnostics = {
                level: {
                    "test": f"Manual assumption ({assumption_label})",
                    "statistic": np.nan,
                    "pvalue": np.nan,
                    "normal": assumed_normal,
                }
                for level in levels
            }
        normal_values = [d["normal"] for d in diagnostics.values()]
        if normal_values and all(value is True for value in normal_values):
            all_normal = True
            normality_label = (
                "All groups normal"
                if normality_assumption == "auto"
                else "Manual assumption: all groups normal"
            )
        elif any(value is False for value in normal_values):
            all_normal = False
            normality_label = (
                "One or more groups non-normal"
                if normality_assumption == "auto"
                else "Manual assumption: groups non-normal"
            )
        else:
            all_normal, normality_label = None, "Normality not testable for every group"

        p_levene, var_equal = np.nan, None
        if _levene_is_defined([grouped[level] for level in levels]):
            try:
                _, p_levene = stats.levene(
                    *(grouped[level] for level in levels), center="median"
                )
                p_levene = float(p_levene)
                if np.isfinite(p_levene):
                    var_equal = bool(p_levene > alpha)
            except Exception:
                p_levene = np.nan

        result = {
            "used": estimand, "test": "N/A", "statistic": np.nan,
            "pvalue": np.nan, "significant": False, "status": "Not testable",
            "note": "", "posthoc": None, "quantile_fit": None,
        }
        if len(levels) < 2:
            result["note"] = "At least two groups are required within a slice."
        elif any(len(grouped[level]) < 2 for level in levels):
            result["note"] = "Every group needs at least two observations for inferential comparison."
        else:
            selected = estimand
            if selected == "auto":
                selected = "mean" if all_normal is True else "distribution"
            result["used"] = selected
            try:
                if selected == "distribution":
                    if len(levels) == 2:
                        statistic, pvalue = stats.mannwhitneyu(
                            grouped[levels[0]], grouped[levels[1]], alternative="two-sided"
                        )
                        test_label = "Mann-Whitney U (distribution/ranks)"
                    else:
                        statistic, pvalue = stats.kruskal(
                            *(grouped[level] for level in levels)
                        )
                        test_label = "Kruskal-Wallis (distribution/ranks)"
                    posthoc = "mannwhitney"
                elif selected in {"median", "quantile"}:
                    q = 0.5 if selected == "median" else quantile
                    fit, statistic, pvalue = _fit_quantile_model(
                        sub, by, values, levels, q
                    )
                    test_label = f"Quantile regression Wald test (q={q:g})"
                    posthoc = "quantile"
                    result["quantile_fit"] = fit
                else:
                    use_equal_variance = var_equal is True and all_normal is True
                    if len(levels) == 2:
                        statistic, pvalue = stats.ttest_ind(
                            grouped[levels[0]], grouped[levels[1]],
                            equal_var=use_equal_variance,
                        )
                        if use_equal_variance:
                            test_label, posthoc = "T-test (equal variances)", "tukey"
                        else:
                            test_label = "Welch's T-test (unequal variances)"
                            posthoc = "welch"
                    elif use_equal_variance:
                        statistic, pvalue = stats.f_oneway(
                            *(grouped[level] for level in levels)
                        )
                        test_label, posthoc = "One-Way ANOVA (equal variances)", "tukey"
                    else:
                        welch = sm_oneway.anova_oneway(
                            sub[values].to_numpy(dtype=float),
                            sub[by].to_numpy(), use_var="unequal",
                        )
                        statistic, pvalue = welch.statistic, welch.pvalue
                        test_label = "Welch ANOVA (unequal variances)"
                        posthoc = "games-howell" if all_normal is True else "welch"
                    if all_normal is not True and estimand == "mean":
                        result["note"] = (
                            "Mean inference was explicitly requested although normality was not "
                            "established; Welch inference is asymptotic and can be sensitive for "
                            "small or extreme samples."
                        )
                statistic, pvalue = float(statistic), float(pvalue)
                if np.isfinite(pvalue):
                    result.update(
                        test=test_label, statistic=statistic, pvalue=pvalue,
                        significant=bool(pvalue < alpha), status="OK", posthoc=posthoc,
                    )
                else:
                    result["note"] = result["note"] or "The selected test returned an undefined p-value."
            except Exception as exc:
                result["note"] = f"{type(exc).__name__}: {exc}"

        row = {
            "Category": label, **parent_info,
            "Estimand_Requested": estimand, "Estimand_Used": result["used"],
            "Comparison Test": result["test"], "Test Statistic": result["statistic"],
            "P_Value (Group Comparison)": result["pvalue"],
            "Normality_Check": normality_label,
            "Normality_Assumption": normality_assumption,
            "P_Value (Levene's Test)": p_levene,
            "Variance Equal": "Yes" if var_equal is True else "No" if var_equal is False else "N/A",
            "Means Test": result["test"],
            "P_Value (Means Comparison)": result["pvalue"],
            "Significant Difference": result["significant"],
            "Analysis_Status": result["status"], "Analysis_Note": result["note"],
            "Rows_Dropped": rows_dropped,
        }
        for level in levels:
            sample = grouped[level]
            mean = float(np.mean(sample))
            std = float(np.std(sample, ddof=1)) if len(sample) > 1 else np.nan
            row[f"{level} Count"] = len(sample)
            row[f"{level} Mean"] = mean
            row[f"{level} Std"] = std
            row[f"{level} Median"] = float(np.median(sample))
            row[f"{level} RSD (%)"] = std / abs(mean) * 100 if mean != 0 else np.nan
            row[f"{level} Normality Test"] = diagnostics[level]["test"]
            row[f"{level} Normality P-Value"] = diagnostics[level]["pvalue"]
            row[f"{level} Normal"] = diagnostics[level]["normal"]
            if result["used"] in {"median", "quantile"}:
                q = 0.5 if result["used"] == "median" else quantile
                row[f"{level} Quantile ({q:g})"] = float(np.quantile(sample, q))
        main_rows.append(row)

        if result["significant"] and len(levels) > 2:
            common = {
                "Category": label, **parent_info, "_Slice_ID": slice_id,
                "Estimand_Used": result["used"], "Analysis_Status": "OK",
                "Analysis_Note": "",
            }
            if result["posthoc"] == "tukey":
                tukey = pairwise_tukeyhsd(sub[values], sub[by], alpha=alpha)
                for g1, g2, tukey_diff, pvalue, low, high, reject in tukey.summary().data[1:]:
                    a, b = grouped[g1], grouped[g2]
                    diff, ci_low, ci_high = -float(tukey_diff), -float(high), -float(low)
                    posthoc_rows.append({
                        **common, "Group1": g1, "Group2": g2,
                        "Metric_Label": "Mean", "Metric1": np.mean(a), "Metric2": np.mean(b),
                        "Metric_Difference": diff, "Metric_CI_Lower": ci_low,
                        "Metric_CI_Upper": ci_high, "Effect_Size": diff,
                        "Mean1": np.mean(a), "Mean2": np.mean(b), "Mean_Difference": diff,
                        "Mean_CI_Lower": ci_low, "Mean_CI_Upper": ci_high,
                        "P_Value": float(pvalue), "Significant_Difference": bool(reject),
                        "P_Value_adj": float(pvalue), "Significant_adj": bool(reject),
                        "Adjustment_Method": "tukey_hsd",
                    })
            elif result["posthoc"] == "games-howell":
                for g1, g2, diff, low, high, pvalue in _games_howell_rows(
                    grouped, levels, alpha
                ):
                    a, b = grouped[g1], grouped[g2]
                    significant = bool(np.isfinite(pvalue) and pvalue < alpha)
                    posthoc_rows.append({
                        **common, "Group1": g1, "Group2": g2,
                        "Metric_Label": "Mean", "Metric1": np.mean(a), "Metric2": np.mean(b),
                        "Metric_Difference": diff, "Metric_CI_Lower": low,
                        "Metric_CI_Upper": high, "Effect_Size": diff,
                        "Mean1": np.mean(a), "Mean2": np.mean(b), "Mean_Difference": diff,
                        "Mean_CI_Lower": low, "Mean_CI_Upper": high,
                        "P_Value": pvalue, "Significant_Difference": significant,
                        "P_Value_adj": pvalue, "Significant_adj": significant,
                        "Adjustment_Method": "games-howell",
                    })
            elif result["posthoc"] == "quantile":
                q = 0.5 if result["used"] == "median" else quantile
                fit = result["quantile_fit"]
                for g1, g2 in itertools.combinations(levels, 2):
                    contrast = (
                        _quantile_prediction_vector(g1, levels)
                        - _quantile_prediction_vector(g2, levels)
                    )
                    test = fit.t_test(contrast)
                    ci = np.asarray(test.conf_int(alpha=alpha)).reshape(-1, 2)[0]
                    a, b = grouped[g1], grouped[g2]
                    metric1 = float(np.quantile(a, q))
                    metric2 = float(np.quantile(b, q))
                    diff = float(np.asarray(test.effect).squeeze())
                    pvalue = float(np.asarray(test.pvalue).squeeze())
                    posthoc_rows.append({
                        **common, "Group1": g1, "Group2": g2,
                        "Metric_Label": f"Quantile q={q:g}",
                        "Metric1": metric1, "Metric2": metric2,
                        "Metric_Difference": diff, "Metric_CI_Lower": ci[0],
                        "Metric_CI_Upper": ci[1], "Effect_Size": diff,
                        "Median1": metric1 if q == 0.5 else np.nan,
                        "Median2": metric2 if q == 0.5 else np.nan,
                        "Median_Difference": diff if q == 0.5 else np.nan,
                        "Median_CI_Lower": ci[0] if q == 0.5 else np.nan,
                        "Median_CI_Upper": ci[1] if q == 0.5 else np.nan,
                        "P_Value": pvalue, "Significant_Difference": pvalue < alpha,
                        "P_Value_adj": np.nan, "Significant_adj": False,
                        "Adjustment_Method": p_adj_method,
                    })
            else:
                for g1, g2 in itertools.combinations(levels, 2):
                    a, b = grouped[g1], grouped[g2]
                    if result["posthoc"] == "mannwhitney":
                        statistic, pvalue = stats.mannwhitneyu(a, b, alternative="two-sided")
                        effect = 2 * float(statistic) / (len(a) * len(b)) - 1
                        metric_label = "Distribution/ranks"
                        metric1 = metric2 = metric_diff = np.nan
                        ci_mean = _bootstrap_difference_ci(
                            a, b, np.mean, alpha, n_boot, rng
                        )
                        ci_median = _bootstrap_difference_ci(
                            a, b, np.median, alpha, n_boot, rng
                        )
                    else:
                        _, pvalue = stats.ttest_ind(a, b, equal_var=False)
                        effect = float(np.mean(a) - np.mean(b))
                        metric_label = "Mean"
                        metric1, metric2, metric_diff = np.mean(a), np.mean(b), effect
                        se, df_welch = _welch_df_and_se(a, b)
                        critical = stats.t.ppf(1 - alpha / 2, df_welch) if np.isfinite(se) else np.nan
                        ci_mean = np.array([effect - critical * se, effect + critical * se])
                        ci_median = np.array([np.nan, np.nan])
                    posthoc_rows.append({
                        **common, "Group1": g1, "Group2": g2,
                        "Metric_Label": metric_label, "Metric1": metric1, "Metric2": metric2,
                        "Metric_Difference": metric_diff,
                        "Metric_CI_Lower": ci_mean[0] if metric_label == "Mean" else np.nan,
                        "Metric_CI_Upper": ci_mean[1] if metric_label == "Mean" else np.nan,
                        "Effect_Size": effect, "Mean1": np.mean(a), "Mean2": np.mean(b),
                        "Mean_Difference": np.mean(a) - np.mean(b),
                        "Mean_CI_Lower": ci_mean[0], "Mean_CI_Upper": ci_mean[1],
                        "Median1": np.median(a), "Median2": np.median(b),
                        "Median_Difference": np.median(a) - np.median(b),
                        "Median_CI_Lower": ci_median[0], "Median_CI_Upper": ci_median[1],
                        "P_Value": float(pvalue), "Significant_Difference": bool(pvalue < alpha),
                        "P_Value_adj": np.nan, "Significant_adj": False,
                        "Adjustment_Method": p_adj_method,
                    })

        if include_variances and len(levels) >= 2:
            for g1, g2 in itertools.combinations(levels, 2):
                a, b = grouped[g1], grouped[g2]
                var1 = float(np.var(a, ddof=1)) if len(a) > 1 else np.nan
                var2 = float(np.var(b, ddof=1)) if len(b) > 1 else np.nan
                p_pair_levene = np.nan
                if _levene_is_defined([a, b]):
                    try:
                        _, p_pair_levene = stats.levene(a, b, center="median")
                        p_pair_levene = float(p_pair_levene)
                    except Exception:
                        pass
                f_valid = (
                    diagnostics[g1]["normal"] is True
                    and diagnostics[g2]["normal"] is True
                    and np.isfinite(var1) and np.isfinite(var2)
                    and var1 > 0 and var2 > 0
                )
                if f_valid:
                    f_value = var1 / var2
                    cdf = stats.f.cdf(f_value, len(a) - 1, len(b) - 1)
                    survival = stats.f.sf(f_value, len(a) - 1, len(b) - 1)
                    p_f = float(min(1.0, 2 * min(cdf, survival)))
                    f_note = ""
                else:
                    f_value, p_f = np.nan, np.nan
                    f_note = "F-test requires two normal groups with positive sample variances."
                variance_rows.append({
                    "Category": label, **parent_info, "_Slice_ID": slice_id,
                    "Group1": g1, "Group2": g2, "Variance1": var1,
                    "Variance2": var2, "F_Value": f_value,
                    "Levene's Test P-Value": p_pair_levene,
                    "Levene's Test P-Value_adj": np.nan,
                    "F-Test P-Value": p_f, "F-Test P-Value_adj": np.nan,
                    "Significant Difference (Levene)": bool(
                        np.isfinite(p_pair_levene) and p_pair_levene < alpha
                    ),
                    "Significant Difference (Levene)_adj": False,
                    "Significant Difference (F-Test)": bool(np.isfinite(p_f) and p_f < alpha),
                    "Significant Difference (F-Test)_adj": False,
                    "Group1 Normal": diagnostics[g1]["normal"],
                    "Group2 Normal": diagnostics[g2]["normal"],
                    "F-Test Valid": f_valid, "F-Test Note": f_note,
                    "Adjustment_Method": p_adj_method,
                })

    def adjust_rows(rows, raw_column, adjusted_column, flag_column, only_unadjusted=False):
        for current_slice in sorted({row["_Slice_ID"] for row in rows}):
            indices = []
            for i, row in enumerate(rows):
                adjusted_value = row.get(adjusted_column, np.nan)
                needs_adjustment = (
                    adjusted_value is None
                    or isinstance(adjusted_value, (float, np.floating)) and np.isnan(adjusted_value)
                )
                if (
                    row["_Slice_ID"] == current_slice
                    and np.isfinite(row.get(raw_column, np.nan))
                    and (not only_unadjusted or needs_adjustment)
                ):
                    indices.append(i)
            if not indices:
                continue
            reject, adjusted, *_ = multipletests(
                [rows[i][raw_column] for i in indices], alpha=alpha,
                method=p_adj_method,
            )
            for i, pvalue, is_rejected in zip(indices, adjusted, reject):
                rows[i][adjusted_column] = float(pvalue)
                rows[i][flag_column] = bool(is_rejected)

    adjustable_posthoc = [
        row for row in posthoc_rows if row.get("Adjustment_Method") == p_adj_method
    ]
    adjust_rows(
        adjustable_posthoc, "P_Value", "P_Value_adj", "Significant_adj",
        only_unadjusted=True,
    )
    adjust_rows(
        variance_rows, "Levene's Test P-Value", "Levene's Test P-Value_adj",
        "Significant Difference (Levene)_adj",
    )
    adjust_rows(
        variance_rows, "F-Test P-Value", "F-Test P-Value_adj",
        "Significant Difference (F-Test)_adj",
    )

    main_df = pd.DataFrame(main_rows)
    ordered_main = _MAIN_BASE_COLUMNS + slice_cols
    main_df = main_df[
        [c for c in ordered_main if c in main_df]
        + [c for c in main_df if c not in ordered_main]
    ].set_index("Category")

    posthoc_df = pd.DataFrame(posthoc_rows)
    if posthoc_df.empty:
        posthoc_df = pd.DataFrame(columns=_POSTHOC_BASE_COLUMNS + slice_cols)
    else:
        posthoc_df = posthoc_df.drop(columns="_Slice_ID")
        ordered = _POSTHOC_BASE_COLUMNS + slice_cols
        for column in ordered:
            if column not in posthoc_df:
                posthoc_df[column] = np.nan
        posthoc_df = posthoc_df[
            [c for c in ordered if c in posthoc_df]
            + [c for c in posthoc_df if c not in ordered]
        ]

    variance_df = pd.DataFrame(variance_rows)
    if variance_df.empty:
        variance_df = pd.DataFrame(columns=_VARIANCE_BASE_COLUMNS + slice_cols)
    else:
        variance_df = variance_df.drop(columns="_Slice_ID")
        ordered = _VARIANCE_BASE_COLUMNS + slice_cols
        variance_df = variance_df[
            [c for c in ordered if c in variance_df]
            + [c for c in variance_df if c not in ordered]
        ]
    return main_df, posthoc_df, variance_df


def multi_level_analysis(
    df: pd.DataFrame,
    gp: List[str],
    values: str,
    *,
    alpha: float = 0.05,
    normality_test: str = "auto",
    p_adj_method: str = "holm",
    n_boot: int = 1000,
    estimand: str = "auto",
    quantile: Optional[float] = None,
    random_state: Any = None,
    normality_assumption: str = "auto",
    show_normality_plots: bool = True,
    normality_plot_max_cols: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare independent groups within optional parent slices.

    ``gp[:-1]`` defines parent slices and ``gp[-1]`` defines the groups
    compared within each slice. See the companion Markdown reference for the
    hypotheses, assumptions, equations, and interpretation.

    ``normality_assumption='auto'`` (the default) routes from Shapiro-Wilk or
    Anderson-Darling diagnostics. Set it to ``'normal'`` or ``'non_normal'``
    to route from a documented manual assumption. Manual mode displays grouped
    histograms and normal Q-Q plots by default; use
    ``show_normality_plots=False`` in batch code.
    """
    main, posthoc, _ = _multi_level_analysis_engine(
        df, gp, values, alpha=alpha, normality_test=normality_test,
        p_adj_method=p_adj_method, n_boot=n_boot, estimand=estimand,
        quantile=quantile, random_state=random_state,
        normality_assumption=normality_assumption,
        show_normality_plots=show_normality_plots,
        normality_plot_max_cols=normality_plot_max_cols,
        include_variances=False,
    )
    return main, posthoc

def multi_level_analysis_2(
    df: pd.DataFrame,
    gp: List[str],
    values: str,
    *,
    alpha: float = 0.05,
    normality_test: str = "auto",
    p_adj_method: str = "holm",
    n_boot: int = 1000,
    estimand: str = "auto",
    quantile: Optional[float] = None,
    random_state: Any = None,
    normality_assumption: str = "auto",
    show_normality_plots: bool = True,
    normality_plot_max_cols: int = 3,
):
    """Run :func:`multi_level_analysis` and add pairwise variance tests."""
    return _multi_level_analysis_engine(
        df, gp, values, alpha=alpha, normality_test=normality_test,
        p_adj_method=p_adj_method, n_boot=n_boot, estimand=estimand,
        quantile=quantile, random_state=random_state,
        normality_assumption=normality_assumption,
        show_normality_plots=show_normality_plots,
        normality_plot_max_cols=normality_plot_max_cols,
        include_variances=True,
    )


def plot_multi_level_qq(
    df: pd.DataFrame,
    gp: List[str],
    values: str,
    *,
    max_cols: int = 3,
    include_histogram: bool = False,
    show: bool = True,
) -> Dict[Tuple[Any, ...], Any]:
    """Plot normal Q–Q diagnostics for every comparison group in each slice.

    ``gp[:-1]`` defines parent slices and ``gp[-1]`` defines the groups shown
    in panels. Missing grouping values, missing responses, and nonfinite
    responses are removed using the same policy as :func:`multi_level_analysis`.

    The returned dictionary maps each parent-slice tuple to its Matplotlib
    figure. With no parent columns the sole key is ``()``. Set ``show=False``
    for tests, scripts, or callers that want to display/save figures later.

    Set ``include_histogram=True`` to add a histogram and fitted normal-density
    reference above every Q-Q panel. The default remains Q-Q-only for backward
    compatibility.

    Q–Q plots complement normality tests; they do not change automatic routing
    and require human interpretation. Singleton and constant samples are drawn
    and explicitly annotated as visually untestable.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not isinstance(gp, list) or not gp or not all(isinstance(c, str) for c in gp):
        raise ValueError("gp must be a non-empty list of column names")
    if len(set(gp)) != len(gp):
        raise ValueError("gp must not contain duplicate columns")
    if not isinstance(values, str):
        raise TypeError("values must be a column name")
    missing = [column for column in gp + [values] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if values in gp:
        raise ValueError("values must not also be a grouping column")
    if not pd.api.types.is_numeric_dtype(df[values]) or pd.api.types.is_bool_dtype(df[values]):
        raise TypeError("values must identify a numeric, non-boolean column")
    if isinstance(max_cols, bool) or not isinstance(max_cols, (int, np.integer)) or max_cols <= 0:
        raise ValueError("max_cols must be a positive integer")
    if not isinstance(show, (bool, np.bool_)):
        raise TypeError("show must be boolean")
    if not isinstance(include_histogram, (bool, np.bool_)):
        raise TypeError("include_histogram must be boolean")

    finite = np.isfinite(df[values].astype(float).to_numpy())
    complete = df[gp + [values]].notna().all(axis=1).to_numpy() & finite
    work = df.loc[complete, gp + [values]].copy()
    if work.empty:
        raise ValueError("No complete finite observations remain after cleaning")

    slice_cols, by = gp[:-1], gp[-1]
    if slice_cols:
        group_key = slice_cols[0] if len(slice_cols) == 1 else slice_cols
        raw_slices = list(work.groupby(group_key, sort=False, observed=True))
    else:
        raw_slices = [((), work)]

    figures: Dict[Tuple[Any, ...], Any] = {}
    for parent_key, sub in raw_slices:
        if not isinstance(parent_key, tuple):
            parent_key = (parent_key,)
        levels = list(pd.unique(sub[by]))
        ncols = min(int(max_cols), len(levels))
        group_rows = int(ceil(len(levels) / ncols))
        panel_rows = 2 if include_histogram else 1
        figure = Figure(
            figsize=(
                (5.0 if include_histogram else 4.8) * ncols,
                (7.2 if include_histogram else 4.0) * group_rows,
            ),
            constrained_layout=True,
        )
        FigureCanvasAgg(figure)
        axes = figure.subplots(panel_rows * group_rows, ncols, squeeze=False)

        for index, level in enumerate(levels):
            row, column = divmod(index, ncols)
            qq_axis = axes[panel_rows * row + (1 if include_histogram else 0), column]
            sample = sub.loc[sub[by] == level, values].to_numpy(dtype=float)
            if include_histogram:
                histogram_axis = axes[panel_rows * row, column]
                histogram_axis.hist(
                    sample, bins="auto", density=True, alpha=0.7,
                    color="tab:blue", edgecolor="white", label="Observed",
                )
                if len(sample) >= 2 and np.ptp(sample) > 0:
                    sample_mean = float(np.mean(sample))
                    sample_std = float(np.std(sample, ddof=1))
                    x_grid = np.linspace(
                        float(np.min(sample)), float(np.max(sample)), 200
                    )
                    histogram_axis.plot(
                        x_grid,
                        stats.norm.pdf(x_grid, loc=sample_mean, scale=sample_std),
                        color="tab:red", linewidth=1.5,
                        label="Fitted normal density",
                    )
                else:
                    histogram_axis.text(
                        0.03, 0.97,
                        "Singleton: shape is untestable" if len(sample) == 1
                        else "Constant sample: shape is untestable",
                        transform=histogram_axis.transAxes, va="top",
                    )
                histogram_axis.set_title(
                    f"Histogram: {by}={level} (n={len(sample)})"
                )
                histogram_axis.set_xlabel(values)
                histogram_axis.set_ylabel("Density")
                histogram_axis.grid(True, alpha=0.25)
                histogram_axis.legend(loc="best")

            theoretical, ordered = stats.probplot(sample, dist="norm", fit=False)
            theoretical = np.asarray(theoretical, dtype=float)
            ordered = np.asarray(ordered, dtype=float)
            qq_axis.scatter(
                theoretical, ordered, s=28, alpha=0.8,
                label="Observed quantiles",
            )

            if len(sample) >= 2 and np.ptp(sample) > 0:
                slope, intercept = np.polyfit(theoretical, ordered, 1)
                endpoints = np.array([theoretical.min(), theoretical.max()])
                qq_axis.plot(
                    endpoints, intercept + slope * endpoints,
                    color="tab:red", linewidth=1.5, label="Fitted reference line",
                )
            elif len(sample) == 1:
                qq_axis.axhline(sample[0], color="tab:red", linewidth=1.2)
                qq_axis.text(
                    0.03, 0.97, "Singleton: distribution shape is untestable",
                    transform=qq_axis.transAxes, va="top",
                )
            else:
                qq_axis.axhline(sample[0], color="tab:red", linewidth=1.2)
                qq_axis.text(
                    0.03, 0.97, "Constant sample: distribution shape is untestable",
                    transform=qq_axis.transAxes, va="top",
                )

            qq_axis.set_title(
                f"Normal Q-Q: {by}={level} (n={len(sample)})"
                if include_histogram else f"{by}={level} (n={len(sample)})"
            )
            qq_axis.set_xlabel("Theoretical normal quantiles")
            qq_axis.set_ylabel("Ordered observed values")
            qq_axis.grid(True, alpha=0.25)
            qq_axis.legend(loc="best")

        for index in range(len(levels), group_rows * ncols):
            row, column = divmod(index, ncols)
            for panel in range(panel_rows):
                axes[panel_rows * row + panel, column].set_visible(False)

        if slice_cols:
            slice_label = " | ".join(
                f"{column}={value}" for column, value in zip(slice_cols, parent_key)
            )
        else:
            slice_label = "Overall"
        title = (
            f"Normality diagnostics - histogram and Q-Q - {slice_label}"
            if include_histogram else f"Normal Q–Q plots — {slice_label}"
        )
        figure.suptitle(title, fontsize=14)
        figures[parent_key] = figure

    if show:
        rendered = []
        for figure in figures.values():
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
            rendered.append(Image(data=buffer.getvalue()))
        display(*rendered)
    return figures


def _mixed_formula_name(column: str) -> str:
    """Quote a DataFrame column for use in a Patsy formula."""
    return f"Q({column!r})"


def _mixed_wald_test(contrast, beta, covariance):
    """Return a chi-square Wald statistic, degrees of freedom, and p-value."""
    contrast = np.atleast_2d(np.asarray(contrast, dtype=float))
    estimate = contrast @ np.asarray(beta, dtype=float)
    contrast_cov = contrast @ np.asarray(covariance, dtype=float) @ contrast.T
    degrees = int(np.linalg.matrix_rank(contrast_cov))
    if degrees == 0 or not np.isfinite(contrast_cov).all():
        return np.nan, 0, np.nan
    statistic = float(estimate.T @ np.linalg.pinv(contrast_cov) @ estimate)
    return statistic, degrees, float(stats.chi2.sf(statistic, degrees))


def mixed_level_analysis(
    df: pd.DataFrame,
    gp: List[str],
    values: str,
    subject: str,
    *,
    batch: Optional[str] = None,
    batch_effect: str = "fixed",
    covariates: Optional[List[str]] = None,
    interactions: Optional[Sequence[Sequence[str]]] = None,
    random_slope: Optional[str] = None,
    alpha: float = 0.05,
    p_adj_method: str = "holm",
    reml: bool = False,
    maxiter: int = 1000,
    show_diagnostic_plots: bool = False,
) -> Tuple[Any, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit a repeated-device linear mixed model and adjusted group contrasts.

    ``gp[:-1]`` defines reporting rows and ``gp[-1]`` is compared within each
    row. All ``gp`` columns are categorical fixed effects. ``subject`` supplies
    the repeated-observation random intercept. A fixed batch effect is suitable
    for conclusions about the observed batches; ``batch_effect='random'`` fits
    batch and device-within-batch random intercepts.

    Returns ``(fit, omnibus, adjusted_means, pairwise, diagnostics)``. Estimated
    means and contrasts are population-level fixed-effect predictions. Numeric
    covariates are held at their sample means, and a fixed batch effect is
    averaged equally over its observed levels.

    This intentionally limited helper does not infer the experimental design,
    fit generalized outcomes, model serial correlation/carryover, or perform
    multivariate inference.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not isinstance(gp, list) or not gp or not all(isinstance(c, str) for c in gp):
        raise ValueError("gp must be a non-empty list of column names")
    if len(set(gp)) != len(gp):
        raise ValueError("gp must not contain duplicate columns")
    if not isinstance(values, str) or not isinstance(subject, str):
        raise TypeError("values and subject must be column names")
    if values in gp or subject in gp or subject == values:
        raise ValueError("values, subject, and grouping columns must be distinct")
    if batch is not None and not isinstance(batch, str):
        raise TypeError("batch must be None or a column name")
    if batch is not None and batch in gp + [values, subject]:
        raise ValueError("batch must be distinct from values, subject, and gp")

    covariates = [] if covariates is None else covariates
    if not isinstance(covariates, list) or not all(
        isinstance(column, str) for column in covariates
    ):
        raise ValueError("covariates must be a list of column names")
    if len(set(covariates)) != len(covariates):
        raise ValueError("covariates must not contain duplicates")
    reserved = set(gp + [values, subject] + ([batch] if batch else []))
    if reserved.intersection(covariates):
        raise ValueError("covariates must be distinct from gp, values, subject, and batch")

    interactions = [] if interactions is None else interactions
    if not isinstance(interactions, (list, tuple)):
        raise ValueError("interactions must be a sequence of column-name sequences")
    valid_fixed = set(gp + covariates)
    normalized_interactions = []
    for interaction in interactions:
        if (
            not isinstance(interaction, (list, tuple))
            or len(interaction) < 2
            or not all(isinstance(column, str) for column in interaction)
            or len(set(interaction)) != len(interaction)
            or not set(interaction).issubset(valid_fixed)
        ):
            raise ValueError(
                "each interaction must contain at least two distinct gp/covariate columns"
            )
        normalized_interactions.append(tuple(interaction))

    batch_effect = str(batch_effect).lower()
    if batch_effect not in {"fixed", "random"}:
        raise ValueError("batch_effect must be 'fixed' or 'random'")
    if batch is None and batch_effect == "random":
        raise ValueError("batch_effect='random' requires a batch column")
    if random_slope is not None:
        if not isinstance(random_slope, str) or random_slope not in covariates:
            raise ValueError("random_slope must be None or a numeric covariate")
        if batch_effect == "random":
            raise ValueError(
                "device random slopes are not supported together with random batch effects"
            )
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)):
        raise ValueError("alpha must be numeric and strictly between 0 and 1")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be numeric and strictly between 0 and 1")
    try:
        multipletests([1.0], method=p_adj_method)
    except Exception as exc:
        raise ValueError(f"Unsupported p_adj_method: {p_adj_method}") from exc
    if not isinstance(reml, (bool, np.bool_)):
        raise TypeError("reml must be boolean")
    if not isinstance(show_diagnostic_plots, (bool, np.bool_)):
        raise TypeError("show_diagnostic_plots must be boolean")
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter <= 0:
        raise ValueError("maxiter must be a positive integer")

    required = gp + [values, subject] + covariates + ([batch] if batch else [])
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    for column in [values] + covariates:
        if not pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_bool_dtype(df[column]):
            raise TypeError(f"{column} must be a numeric, non-boolean column")

    # copy=True: pandas 3 (copy-on-write) returns a read-only view otherwise
    complete = df[required].notna().all(axis=1).to_numpy(copy=True)
    for column in [values] + covariates:
        complete &= np.isfinite(df[column].astype(float).to_numpy())
    work = df.loc[complete, required].copy()
    if work.empty:
        raise ValueError("No complete finite observations remain after cleaning")
    for column in gp + ([batch] if batch else []):
        if isinstance(work[column].dtype, pd.CategoricalDtype):
            work[column] = work[column].cat.remove_unused_categories()
    rows_dropped = len(df) - len(work)
    subject_counts = work.groupby(subject, observed=True).size()
    if subject_counts.size < 2:
        raise ValueError("At least two subjects are required")
    if int(subject_counts.max()) < 2:
        raise ValueError("At least one subject must have repeated observations")
    by = gp[-1]
    if work[by].nunique(dropna=True) < 2:
        raise ValueError(f"{by} must contain at least two observed levels")
    if batch is not None and batch_effect == "random":
        batches_per_subject = work.groupby(subject, observed=True)[batch].nunique()
        if (batches_per_subject > 1).any():
            raise ValueError("random-batch mode requires each subject to belong to one batch")

    factor_terms = {
        column: f"C({_mixed_formula_name(column)}, Sum)" for column in gp
    }
    numeric_terms = {column: _mixed_formula_name(column) for column in covariates}
    term_for = {**factor_terms, **numeric_terms}
    fixed_terms = [term_for[column] for column in gp + covariates]
    fixed_terms.extend(
        ":".join(term_for[column] for column in interaction)
        for interaction in normalized_interactions
    )
    if batch is not None and batch_effect == "fixed":
        fixed_terms.append(f"C({_mixed_formula_name(batch)}, Sum)")
    formula = f"{_mixed_formula_name(values)} ~ " + " + ".join(fixed_terms)

    if batch is not None and batch_effect == "random":
        model = smf.mixedlm(
            formula,
            data=work,
            groups=work[batch],
            re_formula="1",
            vc_formula={"Device": f"0 + C({_mixed_formula_name(subject)})"},
            missing="raise",
        )
    else:
        re_formula = "1" if random_slope is None else f"~ {_mixed_formula_name(random_slope)}"
        model = smf.mixedlm(
            formula,
            data=work,
            groups=work[subject],
            re_formula=re_formula,
            missing="raise",
        )
    try:
        fit = model.fit(reml=bool(reml), method="lbfgs", maxiter=int(maxiter), disp=False)
    except Exception as exc:
        raise RuntimeError(f"Mixed model could not be fitted: {type(exc).__name__}: {exc}") from exc

    fixed_names = list(fit.fe_params.index)
    beta = fit.fe_params.to_numpy(dtype=float)
    fixed_covariance = fit.cov_params().loc[fixed_names, fixed_names].to_numpy(dtype=float)
    # statsmodels 0.15 renamed data.design_info to data.model_spec (same patsy object)
    model_data = fit.model.data
    design_info = (model_data.design_info if hasattr(model_data, "design_info")
                   else model_data.model_spec)

    omnibus_rows = []
    for term_name, term_slice in design_info.term_name_slices.items():
        if term_name == "Intercept":
            continue
        indices = list(range(term_slice.start, term_slice.stop))
        contrast = np.zeros((len(indices), len(beta)), dtype=float)
        contrast[np.arange(len(indices)), indices] = 1.0
        statistic, degrees, pvalue = _mixed_wald_test(
            contrast, beta, fixed_covariance
        )
        omnibus_rows.append({
            "Term": term_name,
            "Wald_Chi2": statistic,
            "DF": degrees,
            "P_Value": pvalue,
            "Significant": bool(np.isfinite(pvalue) and pvalue < alpha),
            "Test": "Fixed-effect coefficient-block Wald test",
        })
    omnibus_df = pd.DataFrame(omnibus_rows).set_index("Term")

    covariate_means = {
        column: float(work[column].mean()) for column in covariates
    }
    batch_levels = (
        list(pd.unique(work[batch]))
        if batch is not None and batch_effect == "fixed"
        else [None]
    )
    observed_combinations = [
        tuple(row) for row in work[gp].drop_duplicates().itertuples(index=False, name=None)
    ]
    design_vectors = {}
    for combination in observed_combinations:
        base = dict(zip(gp, combination))
        grid_rows = []
        for batch_level in batch_levels:
            row = {**base, **covariate_means}
            if batch is not None and batch_effect == "fixed":
                row[batch] = batch_level
            grid_rows.append(row)
        grid = pd.DataFrame(grid_rows)
        matrix = build_design_matrices(
            [design_info], grid, return_type="dataframe"
        )[0]
        design_vectors[combination] = matrix.to_numpy(dtype=float).mean(axis=0)

    z_critical = float(stats.norm.ppf(1 - alpha / 2))
    estimates = {}
    for combination, vector in design_vectors.items():
        estimate = float(vector @ beta)
        variance = float(vector @ fixed_covariance @ vector)
        standard_error = sqrt(max(0.0, variance))
        estimates[combination] = (
            estimate,
            standard_error,
            estimate - z_critical * standard_error,
            estimate + z_critical * standard_error,
        )

    parent_columns = gp[:-1]
    parent_keys = []
    for combination in observed_combinations:
        parent_key = combination[:-1]
        if parent_key not in parent_keys:
            parent_keys.append(parent_key)

    adjusted_rows, pairwise_rows = [], []
    for slice_id, parent_key in enumerate(parent_keys):
        combinations = [
            combination for combination in observed_combinations
            if combination[:-1] == parent_key
        ]
        levels = [combination[-1] for combination in combinations]
        parent_info = dict(zip(parent_columns, parent_key))
        category = "Overall" if not parent_columns else " > ".join(map(str, parent_key))
        row = {
            "Category": category,
            **parent_info,
            "Comparison_Factor": by,
            "Comparison Test": "Mixed-model slice Wald test",
            "Analysis_Status": "OK" if len(levels) >= 2 else "Not testable",
            "Analysis_Note": "" if len(levels) >= 2 else "At least two levels are required.",
        }
        for combination, level in zip(combinations, levels):
            estimate, standard_error, lower, upper = estimates[combination]
            mask = np.ones(len(work), dtype=bool)
            for column, value in zip(gp, combination):
                mask &= work[column].to_numpy() == value
            row[f"{level} Adjusted Mean"] = estimate
            row[f"{level} SE"] = standard_error
            row[f"{level} CI Lower"] = lower
            row[f"{level} CI Upper"] = upper
            row[f"{level} Observations"] = int(mask.sum())
            row[f"{level} Devices"] = int(work.loc[mask, subject].nunique())

        if len(combinations) >= 2:
            reference = design_vectors[combinations[0]]
            contrast = np.vstack([
                design_vectors[combination] - reference
                for combination in combinations[1:]
            ])
            statistic, degrees, pvalue = _mixed_wald_test(
                contrast, beta, fixed_covariance
            )
        else:
            statistic, degrees, pvalue = np.nan, 0, np.nan
        row.update({
            "Test Statistic": statistic,
            "DF": degrees,
            "P_Value (Group Comparison)": pvalue,
            "Significant Difference": bool(np.isfinite(pvalue) and pvalue < alpha),
        })
        adjusted_rows.append(row)

        slice_pair_indices = []
        for first, second in itertools.combinations(combinations, 2):
            level1, level2 = first[-1], second[-1]
            contrast = design_vectors[first] - design_vectors[second]
            difference = float(contrast @ beta)
            variance = float(contrast @ fixed_covariance @ contrast)
            standard_error = sqrt(max(0.0, variance))
            if standard_error > 0:
                z_value = difference / standard_error
                pvalue = float(2 * stats.norm.sf(abs(z_value)))
            else:
                z_value, pvalue = np.nan, np.nan
            pairwise_rows.append({
                "Category": category,
                **parent_info,
                "Group1": level1,
                "Group2": level2,
                "Adjusted_Mean1": estimates[first][0],
                "Adjusted_Mean2": estimates[second][0],
                "Difference": difference,
                "SE": standard_error,
                "CI_Lower": difference - z_critical * standard_error,
                "CI_Upper": difference + z_critical * standard_error,
                "Z_Value": z_value,
                "P_Value": pvalue,
                "P_Value_adj": np.nan,
                "Significant_adj": False,
                "Adjustment_Method": p_adj_method,
                "_Slice_ID": slice_id,
            })
            slice_pair_indices.append(len(pairwise_rows) - 1)
        valid_indices = [
            index for index in slice_pair_indices
            if np.isfinite(pairwise_rows[index]["P_Value"])
        ]
        if valid_indices:
            reject, adjusted, *_ = multipletests(
                [pairwise_rows[index]["P_Value"] for index in valid_indices],
                alpha=alpha,
                method=p_adj_method,
            )
            for index, adjusted_p, rejected in zip(valid_indices, adjusted, reject):
                pairwise_rows[index]["P_Value_adj"] = float(adjusted_p)
                pairwise_rows[index]["Significant_adj"] = bool(rejected)

    adjusted_df = pd.DataFrame(adjusted_rows).set_index("Category")
    pairwise_df = pd.DataFrame(pairwise_rows)
    if pairwise_df.empty:
        pairwise_df = pd.DataFrame(columns=[
            "Category", *parent_columns, "Group1", "Group2",
            "Adjusted_Mean1", "Adjusted_Mean2", "Difference", "SE",
            "CI_Lower", "CI_Upper", "Z_Value", "P_Value", "P_Value_adj",
            "Significant_adj", "Adjustment_Method",
        ])
    else:
        pairwise_df = pairwise_df.drop(columns="_Slice_ID")

    try:
        residuals = np.asarray(fit.resid, dtype=float)
    except Exception:
        residuals = work[values].to_numpy(dtype=float) - np.asarray(fit.fittedvalues)
    residual_normality = _normality_result(residuals, "auto", alpha)
    random_intercept_variance = (
        float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size else np.nan
    )
    device_variance_component = (
        float(np.asarray(fit.vcomp).ravel()[0])
        if batch_effect == "random" and np.asarray(fit.vcomp).size
        else np.nan
    )
    diagnostics_df = pd.DataFrame([{
        "Formula": formula,
        "Converged": bool(fit.converged),
        "REML": bool(reml),
        "Observations": int(len(work)),
        "Subjects": int(subject_counts.size),
        "Min Observations per Subject": int(subject_counts.min()),
        "Max Observations per Subject": int(subject_counts.max()),
        "Rows_Dropped": int(rows_dropped),
        "Residual_Mean": float(np.mean(residuals)),
        "Residual_Std": float(np.std(residuals, ddof=1)),
        "Residual_Normality_Test": residual_normality["test"],
        "Residual_Normality_P_Value": residual_normality["pvalue"],
        "Random_Intercept_Variance": random_intercept_variance,
        "Device_Variance_Component": device_variance_component,
        "Residual_Variance": float(fit.scale),
        "Analysis_Status": "OK" if fit.converged else "Warning",
        "Analysis_Note": "" if fit.converged else "Optimizer did not report convergence.",
    }])

    if show_diagnostic_plots:
        residual_frame = pd.DataFrame({
            "Residual set": "Conditional residuals",
            "Residual": residuals,
        })
        plot_multi_level_qq(
            residual_frame,
            ["Residual set"],
            "Residual",
            include_histogram=True,
            show=True,
        )
    return fit, omnibus_df, adjusted_df, pairwise_df, diagnostics_df


def calc_stat(df, column_name):
    """
    Helper function to calculate statistics for the given column
    """
    def rsd(x):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / np.mean(x) * 100

    def q05(x):
        return x.quantile(0.05)

    def q95(x):
        return x.quantile(0.95)

    n = column_name.count()
    mean = column_name.mean()
    std = column_name.std()
    if n >= 2:
        t_val = stats.t.ppf(0.975, df=n - 1)
        se = std / np.sqrt(n)
        ci_low = mean - t_val * se
        ci_high = mean + t_val * se
    else:
        ci_low = np.nan
        ci_high = np.nan

    agg_funcs = {
        'count': n,
        'mean': mean,
        'std': std,
        'rsd': rsd(column_name),
        'median': column_name.median(),
        'min': column_name.min(),
        'max': column_name.max(),
        'q05': q05(column_name),
        'q95': q95(column_name),
        'CI_low_95': ci_low,
        'CI_high_95': ci_high
    }

    return pd.Series(agg_funcs)

def statistics_analysis(data_frame, split_by, columns):
    """
    Main function to perform statistics analysis on a dataframe, 
    given the split_by columns and metrics columns
    """
    all_results = []
    count_df = data_frame.groupby(split_by).size().reset_index(name='count')
    all_results.append(count_df)

    for col in columns:
        stats_df = data_frame.groupby(split_by).apply(lambda group: calc_stat(group, group[col]))
        stats_df = stats_df.drop('count', axis=1)
        stats_df.columns = [f"{col}_{metric}" for metric in stats_df.columns]
        stats_df = stats_df.reset_index()
        
        all_results.append(stats_df)

    final_df = all_results[0]
    for df in all_results[1:]:
        final_df = pd.merge(final_df, df, on=split_by)

    return final_df

def plot_correlation_heatmap(data_frame):
    numeric_cols = data_frame.select_dtypes(include=np.number).columns.tolist()
    select_layout = Layout(width='400px', height='200px')
    x_select = widgets.SelectMultiple(options=numeric_cols, description='X', value=[], layout=select_layout)
    y_select = widgets.SelectMultiple(options=numeric_cols, description='Y', value=[], layout=select_layout)
    row_dropdown = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Rows', value=None)
    col_dropdown = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Columns', value=None)
    annotations_option = widgets.Checkbox(value=True, description='Show Annotations')
    percent_annotations_option = widgets.Checkbox(value=False, description='Annotations in %')
    absolute_values_option = widgets.Checkbox(value=False, description='Absolute Values')
    cmap_selector = widgets.Dropdown(options=['viridis', 'plasma', 'inferno', 'magma', 'cividis'], description='Color Map', value='viridis')
    fig_width_selector = widgets.IntSlider(value=10, min=5, max=40, step=1, description='Fig Width')
    fig_height_selector = widgets.IntSlider(value=10, min=5, max=40, step=1, description='Fig Height')
    error_label = Label()
    plot_output = widgets.Output()

    def update_heatmap(*args):
        x_columns = x_select.value
        y_columns = y_select.value
        row = row_dropdown.value
        col = col_dropdown.value
        fig_width = fig_width_selector.value
        fig_height = fig_height_selector.value
        absolute_values = absolute_values_option.value
        percent_annotations = percent_annotations_option.value

        plot_output.clear_output()
        error_label.value = ''
        with plot_output:
            if x_columns and y_columns:
                corr = data_frame[list(x_columns) + list(y_columns)].corr(numeric_only=True).loc[list(x_columns), list(y_columns)]
                if absolute_values:
                    corr = corr.abs()

                if percent_annotations:
                   fmt=".2%"
                else:
                   fmt=".2g"   
                if row or col:
                    if (row and row not in data_frame.columns) or (col and col not in data_frame.columns):
                        error_label.value = 'Error: Invalid row or column selection.'
                        return

                    row_categories = data_frame[row].unique() if row else [None]
                    col_categories = data_frame[col].unique() if col else [None]
                    num_rows = len(row_categories)
                    num_cols = len(col_categories)

                    fig, axs = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height), sharex=True, sharey=True)
                    if num_rows == 1 and num_cols == 1:  # Handle single subplot case
                        axs = [axs]

                    for i, row_val in enumerate(row_categories):
                        for j, col_val in enumerate(col_categories):
                            ax = axs[i, j] if num_rows > 1 and num_cols > 1 else axs[max(i, j)]
                            if row and col:
                                df_filtered = data_frame[(data_frame[row] == row_val) & (data_frame[col] == col_val)]
                            elif row:
                                df_filtered = data_frame[data_frame[row] == row_val]
                            elif col:
                                df_filtered = data_frame[data_frame[col] == col_val]

                            if df_filtered[list(x_columns) + list(y_columns)].dropna().empty:
                                ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
                            else:
                                filtered_corr = df_filtered.corr(numeric_only=True).loc[list(x_columns), list(y_columns)]
                                if absolute_values:
                                    filtered_corr = filtered_corr.abs()
                                sns.heatmap(filtered_corr, ax=ax, annot=annotations_option.value,fmt=fmt, cmap=cmap_selector.value, cbar=False)
                            ax.set_title(f"Row: {row_val}, Column: {col_val}")
                    plt.tight_layout()
                else:
                    plt.figure(figsize=(fig_width, fig_height))
                    sns.heatmap(corr, annot=annotations_option.value,fmt=fmt, cmap=cmap_selector.value)
                    plt.title("Correlation Heatmap")
                plt.show()

    x_select.observe(update_heatmap, names='value')
    y_select.observe(update_heatmap, names='value')
    row_dropdown.observe(update_heatmap, names='value')
    col_dropdown.observe(update_heatmap, names='value')
    annotations_option.observe(update_heatmap, names='value')
    percent_annotations_option.observe(update_heatmap, names='value')
    absolute_values_option.observe(update_heatmap, names='value')
    cmap_selector.observe(update_heatmap, names='value')
    fig_width_selector.observe(update_heatmap, names='value')
    fig_height_selector.observe(update_heatmap, names='value')

    display(HBox([x_select, y_select, row_dropdown, col_dropdown]))
    display(HBox([annotations_option, percent_annotations_option, cmap_selector, absolute_values_option, fig_width_selector, fig_height_selector]))
    display(error_label)
    display(plot_output)

def histogram_subplot_plot(data_frame):
    var = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Variable', value=None)
    hue = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Hue', value=None)
    subplot_col = widgets.Dropdown(options=[None] + list(data_frame.columns), description='Subplot Column', value=None)
    bins_slider = widgets.IntSlider(value=30, min=1, max=100, step=1, description='Bins')
    plot_output = widgets.Output()

    def common_filtering(change_var, change_hue, bins, subplot_column):
        if change_var is not None and pd.api.types.is_numeric_dtype(data_frame[change_var]):
            plot_output.clear_output()
            with plot_output:
                if subplot_column is not None and data_frame[subplot_column].nunique() > 1:
                    unique_values = data_frame[subplot_column].unique()
                    fig, axes = plt.subplots(1, len(unique_values), figsize=(5 * len(unique_values), 5), sharey=True)
                    for ax, value in zip(axes, unique_values):
                        sns.histplot(data_frame[data_frame[subplot_column] == value], x=change_var, hue=change_hue, kde=True, bins=bins, element="step", palette="Spectral", ax=ax)
                        ax.set_title(f'{subplot_column} = {value}')
                    plt.tight_layout()
                else:
                    sns.histplot(data_frame, x=change_var, hue=change_hue, kde=True, bins=bins, element="step", palette="Spectral")
                plt.show()

    def dropdown_var(change):
        common_filtering(change.new, hue.value, bins_slider.value, subplot_col.value)

    def dropdown_hue(change):
        common_filtering(var.value, change.new, bins_slider.value, subplot_col.value)

    def slider_bins(change):
        common_filtering(var.value, hue.value, change.new, subplot_col.value)

    def dropdown_subplot_col(change):
        common_filtering(var.value, hue.value, bins_slider.value, change.new)

    var.observe(dropdown_var, names='value')
    hue.observe(dropdown_hue, names='value')
    bins_slider.observe(slider_bins, names='value')
    subplot_col.observe(dropdown_subplot_col, names='value')

    display(var)
    display(hue)
    display(subplot_col)
    display(bins_slider)
    display(plot_output)

def calculate_PTIT(data,g=0.95,p=0.95):
    y=data['target']
    dose = np.unique(data['place_holder_1'])[0]
    def rsd(x):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / np.mean(x) * 100
    def rsd_t(x,dose):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / dose * 100

    def getK(x, g=0.95,p=0.95):  # g-confidence level ,p - percentile for the TI to estimate
        n = len(x)
        zp = stats.norm.ppf(p) 
        t = stats.nct.ppf(g, df=n - 1., nc=np.sqrt(n) * zp)
        k = t / np.sqrt(n)
        return k

    def PTIT(x,g=0.95,p=0.95):
        k= getK(x, g=0.95,p=0.95)
        sample_mean=np.mean(x)
        sample_std =np.std(x, ddof=1)
        return [sample_mean - k*sample_std,sample_mean + k*sample_std]
    
    performance_PTIT = PTIT(y,g=0.95,p=0.95)
    agg_funcs = {
        'count': y.count(),
        'mean': y.mean(),
        'std': y.std(),
        'rsd': rsd(y),
        'rsd_T': rsd_t(y,dose),
        'k-factor': getK(y, g=0.95,p=0.95),
        'LPTIT':performance_PTIT[0],
        'UPTIT':performance_PTIT[1],
        'LPTIT%': np.round((1-performance_PTIT[0]/dose)*100,2),
        'UPTIT%': np.round((performance_PTIT[1]/dose-1)*100,2)

    }

    return pd.Series(agg_funcs)

def statistics_PTIT(data_frame, split_by):
    stats_df = data_frame.groupby(split_by).apply(lambda group: calculate_PTIT(group[['target','place_holder_1']]))
    stats_df.columns = [f"{'target'}_{metric}" for metric in stats_df.columns]
    stats_df = stats_df.reset_index()

    return stats_df

def filter_common(df,by ='FW_LOG' , common = 'place_holder_2'):
    common_lots = df.groupby(by)[common].apply(set).reset_index()
    common_lots = common_lots[common].apply(lambda x: list(x))
    common_lots = set.intersection(*map(set, common_lots))
    filtered_df = df[df[common].isin(common_lots)]
    removed_df = df[~df[common].isin(common_lots)]
    return filtered_df, removed_df

def filter_common_mull_df(df1, df2, by='place_holder_2'):
    common_lots = set(df1[by]).intersection(set(df2[by]))
    filtered_df1 = df1[df1[by].isin(common_lots)]
    filtered_df2 = df2[df2[by].isin(common_lots)]
    removed_df1 = df1[~df1[by].isin(common_lots)]
    removed_df2 = df2[~df2[by].isin(common_lots)]
    return filtered_df1, filtered_df2, removed_df1, removed_df2

def box_plot_with_annotation(df, x, y, hue, title, stat, figsize=(25, 10)):
    plt.figure(figsize=figsize)
    boxplot = sns.boxplot(data=df, x=x, y=y, hue=hue, showmeans=True,
                          meanprops={"marker":"*", "markerfacecolor":"white",
                                     "markeredgecolor":"black", "markersize":"8"},
                          palette='tab10')
    plt.title(title)
    
    
    # Aggregate data for annotation
    grouped_data = df.groupby([x, hue, stat]).agg(counts=(stat, 'size'), mean_val=(y, 'mean')).reset_index()
    unique_x = df[x].unique()
    unique_hue = df[hue].unique()
    unique_stat = df[stat].unique()
    
    for i, x_val in enumerate(unique_x):
        for j, hue_val in enumerate(unique_hue):
            for k, stat_val in enumerate(unique_stat):
                note_data = grouped_data[(grouped_data[x] == x_val) & (grouped_data[hue] == hue_val) & (grouped_data[stat] == stat_val)]
                if not note_data.empty:
                    annotation_text = f'{stat_val} ,Count: {note_data.counts.values[0]}, Mean: {note_data.mean_val.values[0]:.2f}'
                    y_position = df[(df[x] == x_val) & (df[hue] == hue_val)][y].max()*1.02 + (df[y].max() * 0.015*k)
                    plt.text(i + j * 0.2 - 0.1, y_position, annotation_text, ha='center', va='top', fontsize=8)
    
    plt.show()

# ---------------------------------------------------------------------
def box_plot(df, x, y, hue, title, figsize=(25, 10)):
    plt.figure(figsize=figsize)
    boxplot = sns.boxplot(data=df, x=x, y=y, hue=hue, showmeans=True,
                        meanprops={"marker":"*", "markerfacecolor":"white",
                                    "markeredgecolor":"black", "markersize":"8"},
                        palette='tab10')
    plt.title(title)
    
    plt.show()

def annotate_catplot(df, x, y, col=None, hue=None, title=None, figsize=(25, 10), sharey=False, width=0.8,kind='box', fontsize=12,annotate=True ,hlines: dict = {800:['r' ,'--'], 1000:['purple','-'], 1200:['g','--']}):
    """
    Creates a catplot with annotations showing mean, standard deviation, and RSD for each group.
    Faceting column and hue grouping are optional. Legend (if hue is provided) is placed inside the plot.

    Parameters:
        df (pd.DataFrame): DataFrame containing the data.
        x (str): Column name for the x-axis variable.
        y (str): Column name for the y-axis variable.
        col (str, optional): Column name for faceting.
        hue (str, optional): Column name for hue grouping.
        title (str, optional): Title for the entire plot.
        figsize (tuple, optional): Figure size as (width, height).
        hlines (dict, optional): Dictionary specifying horizontal lines to add, where keys are y-values and values are [color, linestyle].
    Returns:
        None: Displays the plot.
    """
    # Compute statistics per group
    grouping_cols = ( [col] if col else [] ) + [x] + ([hue] if hue else [])
    stats = df.groupby(grouping_cols)[y].agg(
        mean='mean',
        std='std',
        count='size',
        median='median'
    ).reset_index()
    stats['rsd'] = (stats['std'] / stats['mean']) * 100

    x_order = sorted(df[x].unique())
    hue_order = sorted(df[hue].unique()) if hue else None

    # Build kind-specific kwargs
    kind_kwargs = {}
    if kind == 'box':
        kind_kwargs['showmeans'] = True
        kind_kwargs['width'] = width
        # color of the mean marker
        kind_kwargs['meanprops'] = {"marker":"*", "markerfacecolor":"red", "markeredgecolor":"black", "markersize":"10"}
        # 
    elif kind == 'violin':
        kind_kwargs['inner'] = 'quartile'

    # Create the plot
    if col:
        g = sns.catplot(
            x=x,
            y=y,
            data=df,
            col=col,
            col_wrap=2,
            kind=kind,
            aspect=figsize[0]/figsize[1],
            height=figsize[1],
            hue=hue if hue else x,
            order=x_order,
            hue_order=hue_order,
            palette='tab20',
            legend_out=False,
            sharey=sharey,
            **({'split': True} if kind == 'violin' else {}),
            **kind_kwargs,
        )
    else:
        g = sns.catplot(
            x=x,
            y=y,
            data=df,
            kind=kind,
            aspect=figsize[0]/figsize[1],
            height=figsize[1],
            hue=hue if hue else x,
            order=x_order,
            hue_order=hue_order,
            palette='tab20',
            legend_out=False,
            sharey=sharey,
            **({'split': True} if kind == 'violin' else {}),
            **kind_kwargs,
        )

    if annotate:
        # Annotation logic
        if col:
            for ax in g.axes.flat:
                # Extract facet value from the subplot title
                col_val = ax.get_title().split(' = ')[-1]
                # Handle dtypes if needed
                facet_stats = stats[stats[col].astype(str) == col_val]
                for i, setpoint in enumerate(x_order):
                    subset_stats = facet_stats[facet_stats[x] == setpoint]
                    if hue:
                        n_hue = len(hue_order)
                        for j, hue_val in enumerate(hue_order):
                            hue_stats = subset_stats[subset_stats[hue] == hue_val]
                            if not hue_stats.empty:
                                mean = hue_stats['mean'].values[0]
                                std = hue_stats['std'].values[0]
                                rsd = hue_stats['rsd'].values[0]
                                count = hue_stats['count'].values[0]
                                y_location = mean
                                # Dynamically align x location
                                hue_offset = width * (j - (n_hue - 1) / 2) / n_hue
                                x_pos = i + hue_offset
                                ax.text(
                                    x_pos,
                                    y_location,
                                    rf"$\bar{{x}}$: {mean:.1f}" "\n"
                                    rf"$\sigma$: {std:.1f}" "\n"
                                    rf"RSD: {rsd:.1f}%" "\n"
                                    rf"N: {count}",
                                    ha='center',
                                    va='center',
                                    fontsize=7,
                                    color='blue',
                                    bbox=dict(facecolor='white', alpha=0.2, edgecolor='k')
                                )
                    else:
                        if not subset_stats.empty:
                            mean = subset_stats['mean'].values[0]
                            std = subset_stats['std'].values[0]
                            rsd = subset_stats['rsd'].values[0]
                            count = subset_stats['count'].values[0]
                            y_location = mean
                            ax.text(
                                i,
                                y_location,
                                rf"$\bar{{x}}$: {mean:.1f}" "\n"
                                rf"$\sigma$: {std:.1f}" "\n"
                                rf"RSD: {rsd:.1f}%" "\n"
                                rf"N: {count}",
                                ha='center',
                                va='center',
                                fontsize=7,
                                color='blue',
                                bbox=dict(facecolor='white', alpha=0.2, edgecolor='k')
                            )
                # Rotate x-axis labels for readability
                for label in ax.get_xticklabels():
                    label.set_rotation(75)
                    label.set_ha('right')
        else:
            ax = g.ax
            for i, setpoint in enumerate(x_order):
                subset_stats = stats[stats[x] == setpoint]
                if hue:
                    n_hue = len(hue_order)
                    for j, hue_val in enumerate(hue_order):
                        hue_stats = subset_stats[subset_stats[hue] == hue_val]
                        if not hue_stats.empty:
                            mean = hue_stats['mean'].values[0]
                            std = hue_stats['std'].values[0]
                            rsd = hue_stats['rsd'].values[0]
                            count = hue_stats['count'].values[0]
                            y_location = mean
                            hue_offset = width * (j - (n_hue - 1) / 2) / n_hue
                            x_pos = i + hue_offset
                            ax.text(
                                x_pos,
                                y_location,
                                rf"$\bar{{x}}$: {mean:.1f}" "\n"
                                rf"$\sigma$: {std:.1f}" "\n"
                                rf"RSD: {rsd:.1f}%" "\n"
                                rf"N: {count}",
                                ha='center',
                                va='center',
                                fontsize=fontsize,
                                color='blue',
                                bbox=dict(facecolor='white', alpha=0.2, edgecolor='k')
                            )
                else:
                    if not subset_stats.empty:
                        mean = subset_stats['mean'].values[0]
                        std = subset_stats['std'].values[0]
                        rsd = subset_stats['rsd'].values[0]
                        count = subset_stats['count'].values[0]
                        y_location = mean
                        ax.text(
                            i,
                            y_location,
                            rf"$\bar{{x}}$: {mean:.1f}" "\n"
                            rf"$\sigma$: {std:.1f}" "\n"
                            rf"RSD: {rsd:.1f}%" "\n"
                            rf"N: {count}",
                            ha='center',
                            va='center',
                            fontsize=fontsize,
                            color='blue',
                            bbox=dict(facecolor='white', alpha=0.2, edgecolor='k')
                        )
        # Rotate x-axis labels for readability
        for label in ax.get_xticklabels():
            label.set_rotation(0)
            label.set_ha('right')
            # size
            label.set_fontsize(fontsize=14)

    # Add horizontal reference lines at 800 and 1200
    if hlines:
        for ax in g.axes.flat:
            for y_value, (color, linestyle) in hlines.items():
                ax.axhline(y_value, color=color, linestyle=linestyle, linewidth=1, label=str(y_value))


    # Reposition legend (if hue is provided)
    # if hue:
    #     if col:
    #         g._legend.set_bbox_to_anchor((0.95, 0.5))
    #         g._legend.set_loc("center left")
    #     else:
    #         ax.legend(loc='center left', bbox_to_anchor=(0.95, 0.5))
    
    if title:
        plt.suptitle(title)

    plt.tight_layout()
    plt.show()


def calculate_PTIT_V2(data, g=0.95, p=0.95, normalization='dose'):
    # check data shape
    if data.shape[0] < 5:
        print("DataFrame must contain at least two rows for PTIT calculation.")
        agg_funcs = {
        'count': data['target'].count(),
        'mean': np.nan,
        'std': np.nan,
        'rsd': np.nan,
        'rsd_T': np.nan,
        'k-factor': np.nan,
        'LPTIT': np.nan,
        'UPTIT': np.nan,
        'LPTIT%': np.nan,
        'UPTIT%': np.nan,
        'CI_low_95': np.nan,
        'CI_high_95': np.nan,
        'Normal': np.nan,
        'Normality_Test': np.nan,
        'Normality_Stat': np.nan,
        'Normality_PVal_or_Crit': np.nan,
        'Ppk': np.nan,
        'Ppk_req': np.nan
    }
        return pd.Series(agg_funcs)
    y = data['target']
    dose = np.unique(data['place_holder_1'])[0]
    mean_value = y.mean()

    if normalization == 'dose':
        norm_factor = dose
    elif normalization == 'mean':
        norm_factor = mean_value
    else:
        raise ValueError("Normalization must be either 'dose' or 'mean'")

    def rsd(x):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / np.mean(x) * 100
    
    def rsd_t(x, norm_factor):
        if len(x) <= 1:
            return np.nan
        else:
            return np.std(x, ddof=1) / norm_factor * 100

    def getK(x, g=0.95, p=0.95):
        n = len(x)
        zp = stats.norm.ppf(p)
        t = stats.nct.ppf(g, df=n - 1, nc=np.sqrt(n) * zp)
        k = t / np.sqrt(n)
        return k

    def PTIT(x, g=0.95, p=0.95):
        k = getK(x, g=g, p=p)
        sample_mean = np.mean(x)
        sample_std = np.std(x, ddof=1)
        return [sample_mean - k * sample_std, sample_mean + k * sample_std]

    performance_PTIT = PTIT(y, g=g, p=p)
    
    # Normality check
    def _normality_test(x, alpha=0.05, normality_test="auto"):
        n = len(x)
        if n < 3:
            return True, "N/A (n<3)", np.nan, np.nan, np.nan
        test = (
            "anderson" if (normality_test == "auto" and n > 50)
            else "shapiro" if normality_test == "auto"
            else normality_test.lower()
        )
        if test == "shapiro":
            stat_val, p_val = stats.shapiro(x)
            return p_val > alpha, "Shapiro-Wilk", stat_val, p_val, alpha
        stat_val, crit, sig = stats.anderson(x)
        crit_5 = crit[sig == 5][0]
        return stat_val < crit_5, "Anderson-Darling", stat_val, crit_5, np.nan

    is_normal, norm_test_name, norm_stat, norm_pval_or_crit, norm_alpha = _normality_test(y)

    # Bootstrap Confidence Intervals
    n = len(y)
    n_boot = 1000
    alpha_ci = 0.05
    rng = np.random.default_rng()
    boot_means = [np.mean(rng.choice(y.values, n, replace=True)) for _ in range(n_boot)]
    CI_low, CI_high = np.percentile(boot_means, [100 * alpha_ci / 2, 100 * (1 - alpha_ci / 2)])

    LSL = {250:100 ,500:250,750:450,1000:650}
    USL = {250:400,500:750,750:1000 ,1000:1250}

    agg_funcs = {
        'count': y.count(),
        'mean': y.mean(),
        'std': y.std(ddof=1),
        'rsd': rsd(y),
        'rsd_T': rsd_t(y, dose),
        'k-factor': getK(y, g=g, p=p),
        'LPTIT': performance_PTIT[0],
        'UPTIT': performance_PTIT[1],
        'LPTIT%': np.round((1-performance_PTIT[0] / norm_factor) * 100, 2),
        'UPTIT%': np.round((performance_PTIT[1] / norm_factor - 1) * 100, 2),
        'CI_low_95': CI_low,
        'CI_high_95': CI_high,
        'Normal': is_normal,
        'Normality_Test': norm_test_name,
        'Normality_Stat': norm_stat,
        'Normality_PVal_or_Crit': norm_pval_or_crit,
        'Ppk': min(y.mean() - LSL[int(dose)],USL[int(dose)]-y.mean()) / (3 * y.std(ddof=1)),
        'Ppk_req': set_ppk_value(y.count(), conf=0.95, RL=0.8)
    }

    return pd.Series(agg_funcs)


def plot_histograms(data_frame, stats_df, split_by, display_samples=False, fig_size=(12, 10),bins = 20,hue=None):

    unique_setpoints = data_frame[split_by[0]].unique()
    unique_cart = data_frame[split_by[1]].unique() if len(split_by) > 1 else [None]
    # Use ±20% for LSL/USL
    LSL = {250:100, 500:250, 750:450, 1000:650}
    USL = {250:400, 500:750, 750:1000, 1000:1250}
    fig, axes = plt.subplots(len(unique_setpoints), len(unique_cart), sharey=False, figsize=fig_size)
    if len(unique_setpoints) == 1 and len(unique_cart) == 1:
        axes = [[axes]]
    elif len(unique_setpoints) == 1:
        axes = [axes]
    elif len(unique_cart) == 1:
        axes = [[ax] for ax in axes]
    for i, setpoint in enumerate(unique_setpoints):
        for j, cart in enumerate(unique_cart):
            subset = data_frame.loc[data_frame[split_by[0]] == setpoint]
            if cart is not None:
                subset = subset.loc[subset[split_by[1]] == cart]
            try:
                ax = axes[i][j]
            except IndexError:
                continue

            if not subset.empty:
                if hue and hue in subset.columns:
                    sns.histplot(data=subset, x='target', hue=hue, bins=bins, kde=True, ax=ax, label=f'{setpoint}, {cart}' if cart else f'{setpoint}', edgecolor='black',
                                 stat='density', alpha=0.6, linewidth=0.8)
                else:
                    sns.histplot(subset['target'], bins=bins, kde=True, ax=ax, label=f'{setpoint}, {cart}' if cart else f'{setpoint}', edgecolor='black',
                                 stat='density', alpha=0.6, linewidth=0.8)
                    

                stats_row = stats_df.loc[stats_df[split_by[0]] == setpoint]
                if cart is not None:
                    stats_row = stats_row.loc[stats_row[split_by[1]] == cart]

                if not stats_row.empty:
                    LPTIT = stats_row.iloc[0]['target_LPTIT']
                    UPTIT = stats_row.iloc[0]['target_UPTIT']
                    LPTIT_percent = stats_row.iloc[0]['target_LPTIT%']
                    UPTIT_percent = stats_row.iloc[0]['target_UPTIT%']
                    mean = stats_row.iloc[0]['target_mean']
                    std = stats_row.iloc[0]['target_std']
                    rsd = stats_row.iloc[0]['target_rsd']
                    Ppk_res = stats_row.iloc[0]['target_Ppk']
                    Ppk_req = stats_row.iloc[0]['target_Ppk_req']
                    PpkTest_res = 'Pass' if Ppk_res > Ppk_req else 'Fail'
                    is_normal = stats_row.iloc[0]['target_Normal']
                    normality_str = 'Normal' if is_normal else 'Non-Normal'
                    norm_test_name = stats_row.iloc[0].get('target_Normality_Test', 'N/A')
                    norm_stat = stats_row.iloc[0].get('target_Normality_Stat', np.nan)
                    norm_pval_or_crit = stats_row.iloc[0].get('target_Normality_PVal_or_Crit', np.nan)


                    ax.axvline(800, color='r', linestyle='-', linewidth=3, label=f'LPTIT: 800')
                    ax.axvline(1200, color='g', linestyle='-', linewidth=3, label=f'UPTIT: 1200')
                    ax.axvline(LPTIT, color='b', linestyle='--', linewidth=2, label=f'LPTIT: {LPTIT:.2f}')
                    ax.axvline(UPTIT, color='y', linestyle='--', linewidth=2, label=f'UPTIT: {UPTIT:.2f}')
                    # add mean and std areas
                    ax.axvspan(mean - std, mean + std, color='yellow', alpha=0.3, label='Mean ± 1 Std')
                    ax.axvspan(mean - 2 * std, mean + 2 * std, color='gray', alpha=0.2, label='Mean ± 2 Std')
                    ax.axvline(mean, color='purple', linestyle='--', linewidth=3, label=f'Mean: {mean:.2f}')
                    ax.axvline(setpoint, color='purple', linestyle='-', linewidth=2, label=f'Setpoint: {setpoint:.2f}') 
                    if norm_test_name == 'Shapiro-Wilk':
                        norm_detail = f'{norm_test_name}: W={norm_stat:.4f}, p={norm_pval_or_crit:.4f}'
                    elif norm_test_name == 'Anderson-Darling':
                        norm_detail = f'{norm_test_name}: A²={norm_stat:.4f}, crit(5%)={norm_pval_or_crit:.4f}'
                    else:
                        norm_detail = norm_test_name
                    ax.set_title(f'Setpoint: {setpoint}, Lot: {cart if cart else "N/A"} ,Samples: {len(subset)}\n'
                                 f'({mean:.2f}, {std:.2f}, {rsd:.2f}%)\n'
                                 f'LPTIT%: {LPTIT_percent:.2f}, UPTIT%: {UPTIT_percent:.2f}\n'
                                 f'Ppk_res: {Ppk_res:.2f}, Ppk_req: {Ppk_req:.2f}, PpkTest: {PpkTest_res}\n'
                                 f'Normality: {normality_str} | {norm_detail}', 
                                 fontsize=9)
                    ax.set_xlabel('target')
                    ax.set_ylabel('Density')
                    ax.legend(loc='upper right', fontsize=8)
            else:
                ax.set_visible(False)
    plt.tight_layout()
    plt.show()
    if display_samples:
        fig = plt.figure(figsize=(20, 12))
        ax1 = fig.add_subplot(111)
        ax1.set(title='THC values [\u03BCg]', xlabel='test number', ylabel='target')
        ax1.grid(color='k', linestyle='-.', linewidth=0.5)

        dosage_cut = data_frame.groupby('place_holder_1')
        unique_log_carts = np.unique(data_frame['place_holder_2'])
        unique_devices = np.unique(data_frame['place_holder_3'])

        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', '#32CD32', '#EE82EE',
                '#5F9EA0', '#A0522D', '#DC143C', '#191970', '#4169E1']
        color_map = {log_cart: color for log_cart, color in zip(unique_log_carts, itertools.cycle(colors))}
        markers = ['o', 's', 'p', '*', '+', 'x', 'D', 'd', '^', 'v', '<', '>', '1', '2', '3', '4', '8', 'h', 'H', '|', '_', '.']
        marker_map = {dev: marker for dev, marker in zip(unique_devices, itertools.cycle(markers))}

        labels_plotted = set()
        for reqDosage, DF_data in dosage_cut:
            THC_data = np.array(DF_data['target'])
            label_main = 'Requested={}\u03BCg, ~N({},{}%)'.format(
                int(reqDosage), int(np.mean(THC_data)),
                int(np.std(THC_data) / reqDosage * 100 + 0.5)
            )
            ax1.plot(THC_data, label=label_main,linestyle=':')

            label_span = '20% error span'
            if label_span not in labels_plotted:
                ax1.axhspan(reqDosage * 0.8, reqDosage * 1.2, alpha=0.2,
                            color=plt.gca().lines[-1].get_color(), label=label_span)
                labels_plotted.add(label_span)
            else:
                ax1.axhspan(reqDosage * 0.8, reqDosage * 1.2, alpha=0.2,
                            color=plt.gca().lines[-1].get_color())

            dev_list = np.array(DF_data['place_holder_3'])
            for dev in np.unique(dev_list):
                dev_mask = dev_list == dev
                for log_cart in np.unique(DF_data.loc[dev_mask, 'place_holder_2']):
                    label_marker = f'Sn{dev}_Cart{log_cart}'
                    if label_marker in labels_plotted:
                        label_marker_use = None
                    else:
                        label_marker_use = label_marker
                        labels_plotted.add(label_marker)
                    
                    # Use numpy's logical indexing without pandas boolean series
                    log_cart_mask = DF_data['place_holder_2'].values == log_cart
                    combined_mask = np.logical_and(dev_mask, log_cart_mask)
                    idx = np.where(combined_mask)[0]
                    
                    ax1.plot(idx,
                            THC_data[combined_mask],
                            color=color_map[log_cart],
                            marker=marker_map[dev],
                            fillstyle='none',
                            markersize=14,
                            linestyle='none',
                            label=label_marker_use)
            for x, THC in enumerate(THC_data):
                    if x%5 == 0:
                        if reqDosage < 200:
                            off, rot, alg = -40, -90, 'top'
                        elif reqDosage < 370:
                            off, rot, alg = -40, -60, 'top'
                        elif reqDosage < 650:
                            off, rot, alg = 40, 60, 'bottom'
                        else:
                            off, rot, alg = 40, 90, 'bottom'
                        ax1.text(x, THC+off, DF_data['Enviromental'].iloc[x], fontsize=7, fontweight='bold', rotation=rot,
                            horizontalalignment='center', verticalalignment=alg,  bbox={'facecolor':'yellow', 'alpha': 0.4, 'pad': 0.5})

        # Keep auto ticks but add dosage reference lines
        for dose_val in np.unique(data_frame['place_holder_1']):
            ax1.axhline(dose_val, color='k', linestyle='--', linewidth=1, alpha=0.5)

        # Remove duplicate legend entries by constructing a dictionary
        handles, labels = ax1.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if len(by_label) > 100:
            ax1.set_position([0.3, 0.00, 0.7, 1])
            ax1.legend(by_label.values(), by_label.keys(),
                    bbox_to_anchor=(-0.3, 0), loc='lower left', borderaxespad=0., fontsize=8, ncol=2)
        else:
            ax1.set_position([0.2, 0.00, 0.8, 1])
            ax1.legend(by_label.values(), by_label.keys(),
                    bbox_to_anchor=(-0.2, 0), loc='lower left', borderaxespad=0., fontsize=8)
        ax1.grid(axis='y', color='k', linestyle='-.', linewidth=1)
        plt.tight_layout()
        plt.show()



def statistics_PTIT_V2(data_frame, split_by, normalization='mean', show_plot=False ,display_samples=False,fig_size=(12, 10), disp_env=False,bins=20,sort_by='place_holder_1', hue_by=None):
    data_frame['Enviromental'] = None
    data_frame.sort_values(by=sort_by, inplace=True, ignore_index=True)
    stats_df = data_frame.groupby(split_by).apply(lambda group: calculate_PTIT_V2(group[['target', 'place_holder_1']], normalization=normalization))
    stats_df.columns = [f"target_{metric}" for metric in stats_df.columns]
    stats_df = stats_df.reset_index()
    display(stats_df)
    if show_plot:
        plot_histograms(data_frame, stats_df, split_by,display_samples,fig_size,bins,hue=hue_by)
    
    return stats_df

def detect_outliers_by_category(df, group_cols, measurement_col, target_col=None, method="iqr", relative_error_bounds=(None, None)):
    """
    Detects outliers in a measurement column based on categorical splits defined by group columns.
    Provides flexibility to detect outliers using the IQR method or relative error.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        group_cols (list): List of columns to group by (e.g., ['place_holder_2', ''place_holder_3'']).
        measurement_col (str): The measurement column (e.g., 'target').
        target_col (str, optional): The target column to calculate relative error against (e.g., 'Target_target').
            If target_col is 'mean', relative error is calculated using the group mean. Required if method='relative_error'.
        method (str): Outlier detection method ('iqr' or 'relative_error'). Default is 'iqr'.
        relative_error_bounds (tuple): Lower and upper bounds for relative error (e.g., (-0.2, 0.2) for -20% to +20%). Required if method='relative_error'.

    Returns:
        filtered_df (pd.DataFrame): DataFrame excluding outliers.
        outliers_df (pd.DataFrame): DataFrame containing only the outliers.
    """
    if method not in ["iqr", "relative_error"]:
        raise ValueError("Invalid method. Choose 'iqr' or 'relative_error'.")

    if method == "relative_error" and (relative_error_bounds == (None, None)):
        raise ValueError("For 'relative_error', provide 'relative_error_bounds'.")

    filtered_rows = []
    outlier_rows = []

    # Group by the specified columns
    grouped = df.groupby(group_cols)

    for group, group_data in grouped:
        if method == "iqr":
            # Calculate IQR
            Q1 = group_data[measurement_col].quantile(0.25)
            Q3 = group_data[measurement_col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            is_outlier = (group_data[measurement_col] < lower_bound) | (group_data[measurement_col] > upper_bound)
        elif method == "relative_error":
            lower_bound, upper_bound = relative_error_bounds

            if target_col == "mean":
                group_mean = group_data[measurement_col].mean()
                relative_error = (group_data[measurement_col]-group_mean) / group_mean
            else:
                relative_error = (group_data[measurement_col]-group_data[target_col]) / group_data[target_col]

            is_outlier = (relative_error < lower_bound) | (relative_error > upper_bound)
        outlier_rows.append(group_data[is_outlier])
        filtered_rows.append(group_data[~is_outlier])

    filtered_df = pd.concat(filtered_rows).reset_index(drop=True)
    outliers_df = pd.concat(outlier_rows).reset_index(drop=True)

    return filtered_df, outliers_df


def setPpkValue(N, conf=0.95, RL=0.8, printout=False):
    alpha = 1 - conf
    Zp = scipy.stats.norm.ppf(1 - alpha / 2)
    Ppk, RL_temp, step, ii = 0.5, 0.5, 0.25, 0
    while np.abs(RL_temp - RL) > 1e-5:
        ii += 1
        Ppk += step
        RL_temp = scipy.special.erf(3 * Ppk / np.sqrt(2))
        if (RL_temp - RL > 0 and step > 0) or (RL_temp - RL < 0 and step < 0):
            step = -step / 2
    if printout:
        print('Ppk numeric search - Steps={}, Ppk={}'.format(ii, Ppk))
    Ppk_temp, Ppk_est, step, ii = 0, 0.5, 0.25, 0
    while np.abs(Ppk_temp - Ppk) > 1e-5:
        ii += 1
        Ppk_est += step
        Ppk_temp = Ppk_est - Zp * np.sqrt(1 / (9 * N) + Ppk_est ** 2 / (2 * (N - 1)))
        if (Ppk_temp - Ppk > 0 and step > 0) or (Ppk_temp - Ppk < 0 and step < 0):
            step = -step / 2
    if printout:
        print('Ppk_est numeric search - Steps={}, Ppk_est={}'.format(ii, Ppk_est))
    return Ppk_est


from scipy.stats import norm
from scipy.special import erf
from scipy.optimize import brentq

def set_ppk_value(N, conf=0.95, RL=0.8, *, return_all=False):
    """Compute required sample Ppk to hit a reliability goal with a given confidence.

    Parameters
    ----------
    N : int
        Sample size (N >= 2).
    conf : float, optional
        Confidence level for the lower bound (default 0.95).
    RL : float, optional
        Target reliability level (default 0.80).
    return_all : bool, optional
        If True, also return the underlying 'true' Ppk and iterations.

    Returns
    -------
    Ppk_est : float
        Required observed Ppk on the sample.
    (optional) Ppk_true : float
        True Ppk corresponding to RL.
    """
    if N < 2 or not 0 < conf < 1 or not 0 < RL < 1:
        raise ValueError("Inputs out of range")

    # Phase 1: invert RL → Ppk_true
    f1 = lambda ppk: erf(3 * ppk / np.sqrt(2)) - RL
    Ppk_true = brentq(f1, 0, 10)

    # Phase 2: find sample-size-adjusted Ppk_est
    Zp = norm.ppf(1 - (1 - conf) / 2)
    def lower_ci(ppk_est):
        return ppk_est - Zp * np.sqrt(1 / (9 * N) + ppk_est ** 2 / (2 * (N - 1)))

    f2 = lambda ppk_est: lower_ci(ppk_est) - Ppk_true
    Ppk_est = brentq(f2, Ppk_true, 10)

    return (Ppk_est, Ppk_true) if return_all else Ppk_est
