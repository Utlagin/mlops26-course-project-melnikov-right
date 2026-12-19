import pickle

import pytest
from fastapi.testclient import TestClient

import api

VALID_REQUEST = {
    "latitude": 52.37,
    "longitude": 4.90,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "A",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(monkeypatch, tmp_path, fitted_pipeline):
    with open(tmp_path / "model.pkl", "wb") as f:
        pickle.dump(fitted_pipeline, f)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    # with запускает lifespan, то есть загрузку модели при старте
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_price(client):
    response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert "price" in body
    assert isinstance(body["price"], float)
    assert body["price"] > 0


def test_predict_accepts_missing_optional_fields(client):
    request = dict(VALID_REQUEST)
    del request["bedrooms"]
    del request["beds"]
    response = client.post("/predict", json=request)
    assert response.status_code == 200


def test_predict_rejects_incomplete_request(client):
    request = dict(VALID_REQUEST)
    del request["latitude"]
    response = client.post("/predict", json=request)
    assert response.status_code == 422
