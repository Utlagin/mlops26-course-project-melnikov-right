import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import train as tr  # noqa: E402


@pytest.fixture
def small_df():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "listing_id": range(n),
        "snapshot_date": "2025-01-01",
        "latitude": rng.uniform(52.3, 52.4, n),
        "longitude": rng.uniform(4.8, 5.0, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.choice([1.0, 2.0, 3.0], n),
        "minimum_nights": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["A", "B", "C"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 400, n),
    })
    df.loc[0, "bedrooms"] = np.nan
    df.loc[1, "beds"] = np.nan
    return df


@pytest.fixture
def xy(small_df):
    X = small_df[tr.NUM_FEATURES + tr.CAT_FEATURES]
    y = small_df[tr.TARGET]
    return X, y


@pytest.fixture
def fitted_pipeline(xy):
    X, y = xy
    pipeline = tr.build_pipeline(n_estimators=5, max_depth=3)
    pipeline.fit(X, y)
    return pipeline
