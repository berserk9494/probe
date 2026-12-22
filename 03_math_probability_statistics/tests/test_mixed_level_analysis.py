"""Regression tests for repeated-device mixed-effects analysis."""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tools


ROOT = Path(__file__).resolve().parents[2]
APPLICATION_NOTEBOOK = (
    ROOT / "03_math_probability_statistics" / "06_multi_level_statistical_analysis.ipynb"
)
MODEL_FAMILY_FOUNDATION = (
    ROOT / "03_math_probability_statistics" / "06_statistical_test_foundations"
    / "07_glm_lmm_glmm.ipynb"
)


def repeated_device_frame(seed=712):
    """Balanced repeated-device experiment with known duration effects."""
    rng = np.random.default_rng(seed)
    rows = []
    duration_effect = {"D1": 0.0, "D2": 2.0, "D3": 5.0}
    for device_number in range(12):
        device = f"Device-{device_number + 1:02d}"
        batch = "B1" if device_number < 6 else "B2"
        device_effect = rng.normal(0, 1.2)
        for environment in ["A", "B"]:
            for configuration in ["K1", "K2"]:
                for duration in ["D1", "D2", "D3"]:
                    for replicate in range(2):
                        signal = (
                            20.0
                            + (1.5 if environment == "B" else 0.0)
                            + (0.8 if configuration == "K2" else 0.0)
                            + duration_effect[duration]
                            + (1.0 if environment == "B" and duration == "D3" else 0.0)
                            + (0.4 if batch == "B2" else 0.0)
                            + 0.03 * replicate
                        )
                        rows.append({
                            "DeviceID": device,
                            "Batch": batch,
                            "Environment": environment,
                            "Configuration": configuration,
                            "Duration": duration,
                            "TrialOrder": replicate + 1,
                            "Output": signal + device_effect + rng.normal(0, 0.35),
                        })
    return pd.DataFrame(rows)


def fit_repeated(frame, **kwargs):
    return tools.mixed_level_analysis(
        frame,
        ["Environment", "Configuration", "Duration"],
        "Output",
        "DeviceID",
        batch="Batch",
        batch_effect="fixed",
        covariates=["TrialOrder"],
        interactions=[("Environment", "Duration")],
        **kwargs,
    )


def test_mixed_model_returns_adjusted_layout_and_correct_contrast_direction():
    frame = repeated_device_frame()
    fit, omnibus, adjusted, pairwise, diagnostics = fit_repeated(frame)

    assert fit.converged
    assert len(adjusted) == 4
    assert set(zip(adjusted["Environment"], adjusted["Configuration"])) == {
        ("A", "K1"), ("A", "K2"), ("B", "K1"), ("B", "K2")
    }
    for level in ["D1", "D2", "D3"]:
        assert f"{level} Adjusted Mean" in adjusted.columns
        assert f"{level} CI Lower" in adjusted.columns
        assert f"{level} CI Upper" in adjusted.columns
        assert (adjusted[f"{level} CI Lower"] <= adjusted[f"{level} Adjusted Mean"]).all()
        assert (adjusted[f"{level} Adjusted Mean"] <= adjusted[f"{level} CI Upper"]).all()

    assert len(pairwise) == 4 * 3
    d1_d3 = pairwise[(pairwise["Group1"] == "D1") & (pairwise["Group2"] == "D3")]
    assert len(d1_d3) == 4
    assert (d1_d3["Difference"] < 0).all()
    assert pairwise["P_Value"].between(0, 1).all()
    assert pairwise["P_Value_adj"].between(0, 1).all()
    assert (pairwise["CI_Lower"] <= pairwise["Difference"]).all()
    assert (pairwise["Difference"] <= pairwise["CI_Upper"]).all()

    assert not omnibus.empty
    assert omnibus["P_Value"].dropna().between(0, 1).all()
    assert diagnostics.loc[0, "Observations"] == len(frame)
    assert diagnostics.loc[0, "Subjects"] == frame["DeviceID"].nunique()
    assert diagnostics.loc[0, "Converged"]


def test_mixed_model_drops_invalid_rows_without_mutating_input():
    frame = repeated_device_frame()
    contaminated = pd.concat([
        frame,
        pd.DataFrame([{
            "DeviceID": "Device-01", "Batch": "B1", "Environment": "A",
            "Configuration": "K1", "Duration": "D1", "TrialOrder": np.nan,
            "Output": np.inf,
        }]),
    ], ignore_index=True)
    original = contaminated.copy(deep=True)
    _, _, _, _, diagnostics = fit_repeated(contaminated)
    pd.testing.assert_frame_equal(contaminated, original)
    assert diagnostics.loc[0, "Rows_Dropped"] == 1


def test_mixed_model_manual_diagnostic_display_uses_existing_plotter(monkeypatch):
    calls = []
    monkeypatch.setattr(
        tools,
        "plot_multi_level_qq",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {},
    )
    fit_repeated(repeated_device_frame(), show_diagnostic_plots=True)
    assert len(calls) == 1
    assert calls[0][1]["include_histogram"] is True
    assert calls[0][1]["show"] is True


@pytest.mark.parametrize(
    "mutator, match",
    [
        (lambda frame: {"gp": []}, "gp"),
        (lambda frame: {"subject": "Environment"}, "distinct"),
        (lambda frame: {"batch_effect": "unknown"}, "batch_effect"),
        (lambda frame: {"batch": None, "batch_effect": "random"}, "requires"),
        (lambda frame: {"covariates": ["TrialOrder", "TrialOrder"]}, "duplicates"),
        (lambda frame: {"interactions": [("Environment", "missing")]}, "interaction"),
        (lambda frame: {"random_slope": "TrialOrder"}, "random_slope"),
        (lambda frame: {"alpha": 1}, "alpha"),
        (lambda frame: {"maxiter": 0}, "maxiter"),
        (lambda frame: {"show_diagnostic_plots": 1}, "show_diagnostic_plots"),
    ],
)
def test_mixed_model_validation(mutator, match):
    frame = repeated_device_frame()
    call = {
        "df": frame,
        "gp": ["Environment", "Configuration", "Duration"],
        "values": "Output",
        "subject": "DeviceID",
        **mutator(frame),
    }
    with pytest.raises((TypeError, ValueError), match=match):
        tools.mixed_level_analysis(**call)


def test_mixed_model_random_slope_requires_numeric_covariate():
    frame = repeated_device_frame()
    with pytest.raises(TypeError, match="DurationMinutes"):
        tools.mixed_level_analysis(
            frame.assign(DurationMinutes="long"),
            ["Environment", "Configuration", "Duration"],
            "Output",
            "DeviceID",
            covariates=["DurationMinutes"],
            random_slope="DurationMinutes",
        )


def test_mixed_model_supports_numeric_device_random_slope():
    frame = repeated_device_frame().assign(
        DurationMinutes=lambda data: data["Duration"].map(
            {"D1": 10.0, "D2": 20.0, "D3": 40.0}
        )
    )
    device_number = frame["DeviceID"].str.extract(r"(\d+)$")[0].astype(int)
    frame["Output"] += 0.05 * (device_number - 6.5) * frame["DurationMinutes"]
    fit, _, adjusted, pairwise, diagnostics = tools.mixed_level_analysis(
        frame,
        ["Environment"],
        "Output",
        "DeviceID",
        batch="Batch",
        batch_effect="fixed",
        covariates=["DurationMinutes"],
        interactions=[("Environment", "DurationMinutes")],
        random_slope="DurationMinutes",
    )
    assert fit.converged
    assert fit.cov_re.shape == (2, 2)
    assert len(adjusted) == 1
    assert len(pairwise) == 1
    assert diagnostics.loc[0, "Random_Intercept_Variance"] >= 0


def test_mixed_model_supports_random_batch_and_nested_device_intercepts():
    frame = repeated_device_frame()
    device_number = frame["DeviceID"].str.extract(r"(\d+)$")[0].astype(int)
    batch_number = (device_number - 1) // 3 + 1
    frame["Batch"] = "B" + batch_number.astype(str)
    frame["Output"] += 1.2 * (batch_number - 2.5)
    fit, _, adjusted, pairwise, diagnostics = tools.mixed_level_analysis(
        frame,
        ["Environment", "Configuration", "Duration"],
        "Output",
        "DeviceID",
        batch="Batch",
        batch_effect="random",
        interactions=[("Environment", "Duration")],
    )
    assert fit.converged
    assert len(adjusted) == 4
    assert len(pairwise) == 12
    assert diagnostics.loc[0, "Device_Variance_Component"] >= 0


def test_mixed_api_is_separate_from_independent_helpers():
    parameters = inspect.signature(tools.mixed_level_analysis).parameters
    assert parameters["subject"].default is inspect.Parameter.empty
    assert parameters["batch_effect"].default == "fixed"
    assert parameters["random_slope"].default is None
    source = inspect.getsource(tools.mixed_level_analysis)
    assert "smf.mixedlm" in source
    assert "multi_level_analysis(" not in source


def test_mixed_helper_and_direct_foundation_examples_are_documented_separately():
    application = APPLICATION_NOTEBOOK.read_text(encoding="utf-8")
    foundation = MODEL_FAMILY_FOUNDATION.read_text(encoding="utf-8")
    for term in (
        "tools.mixed_level_analysis(",
        "mixed_adjusted",
        "show_diagnostic_plots=True",
        "Environment × Configuration",
    ):
        assert term in application
    for term in (
        "Linear mixed-effects models (LMM)",
        "smf.mixedlm(",
        "random intercept",
        "Wald statistics",
        "conditional residuals",
    ):
        assert term in foundation
    assert "tools.mixed_level_analysis(" not in foundation
