import io
import pickle

import numpy as np
import pandas as pd

import train as tr


class FakeS3:
    def __init__(self, csv_bytes):
        self.csv_bytes = csv_bytes

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.csv_bytes)}


def test_read_s3_csv_with_mock(monkeypatch, small_df):
    csv_bytes = small_df.to_csv(index=False).encode("utf-8")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setattr(tr.boto3, "client", lambda *args, **kwargs: FakeS3(csv_bytes))

    df = tr.read_s3_csv("bucket", "key.csv")

    assert df.shape == small_df.shape
    assert tr.TARGET in df.columns


def test_features_are_present_and_split_works(small_df):
    from sklearn.model_selection import train_test_split

    X = small_df[tr.NUM_FEATURES + tr.CAT_FEATURES]
    y = small_df[tr.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    assert len(X_train) == 48
    assert len(X_test) == 12
    assert len(y_train) == len(X_train)
    assert "price" not in X.columns


def test_pipeline_prediction_count(fitted_pipeline, xy):
    X, _ = xy
    pred = fitted_pipeline.predict(X)

    assert len(pred) == len(X)
    assert not np.isnan(pred).any()
    assert (pred > 0).all()


def test_pipeline_preprocessing_output(fitted_pipeline, xy):
    X, _ = xy
    transformed = fitted_pipeline.named_steps["preprocessor"].transform(X)

    assert transformed.shape[0] == len(X)
    # 7 числовых признаков + категории после OneHot
    assert transformed.shape[1] > len(tr.NUM_FEATURES)


def test_pipeline_handles_missing_values_and_unknown_category(fitted_pipeline, xy):
    X, _ = xy
    row = X.iloc[[0]].copy()
    row["bathrooms"] = np.nan
    row["property_type"] = "Something never seen"

    pred = fitted_pipeline.predict(row)

    assert len(pred) == 1
    assert np.isfinite(pred).all()


def test_pipeline_save_and_load(fitted_pipeline, xy, tmp_path):
    X, _ = xy
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)

    assert np.allclose(fitted_pipeline.predict(X), loaded.predict(X))
