"""Shared deterministic fixtures for multi-level statistical analysis."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def case_catalog():
    frame = pd.read_csv(DATA_DIR / "multi_level_cases.csv")
    expected = json.loads((DATA_DIR / "expected_routes.json").read_text(encoding="utf-8"))
    return frame, expected


@pytest.fixture
def frame_factory():
    """Build non-random data from theoretical distribution quantiles."""
    def make(distribution="normal", offsets=(0.0, 0.0), scales=None, sizes=40):
        k = len(offsets)
        if scales is None:
            scales = (1.0,) * k
        if isinstance(sizes, int):
            sizes = (sizes,) * k
        rows = []
        for index, (offset, scale, n) in enumerate(zip(offsets, scales, sizes)):
            probabilities = (np.arange(n) + 0.5) / n
            if distribution == "normal":
                base = stats.norm.ppf(probabilities)
            elif distribution == "exponential":
                base = stats.expon.ppf(probabilities)
            elif distribution == "t":
                base = stats.t.ppf(probabilities, df=2.5)
            elif distribution == "lognormal":
                base = stats.lognorm.ppf(probabilities, s=0.8)
            elif distribution == "tied":
                base = np.round(stats.norm.ppf(probabilities), 0)
            elif distribution == "constant":
                base = np.zeros(n)
            else:
                raise ValueError(distribution)
            group = chr(ord("A") + index)
            rows.extend({"group": group, "value": offset + scale * x} for x in base)
        return pd.DataFrame(rows)
    return make
