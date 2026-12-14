import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.predictor import UNITS

GOOD = {"corner": "tt", "Vdd": 1.8, "Temperature": 25, "wd": 4}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models": 17}


@pytest.mark.real_models
def test_matches_saved_results(client):
    """Regression check against earlier model output, not against HSPICE."""
    ref = pd.read_csv(Path(__file__).parent / "fixtures" / "variation_testing_results.csv")
    predictor = client.app.state.predictor
    got = pd.DataFrame(predictor.predict(ref.to_dict(orient="records")))
    for name in UNITS:
        assert got[name].to_numpy() == pytest.approx(
            ref[f"{name}(predicted)"].to_numpy(), rel=2e-3), name


@pytest.mark.parametrize("change", [
    {"Vdd": 0}, {"Vdd": 3.0}, {"Temperature": 200}, {"wd": 0}, {"corner": "xx"}])
def test_rejects_out_of_range(client, change):
    assert client.post("/v1/predict", json={**GOOD, **change}).status_code == 422


def test_legacy_route(client):
    body = client.post("/predict", json=GOOD).json()
    assert set(json.loads(body["prediction"])[0]) == set(UNITS)


@pytest.mark.parametrize("var,start,stop,step,n", [
    ("Vdd", 1.62, 1.98, 0.04, 10), ("temperature", -40, 125, 15, 12), ("wd", 2, 14, 0.5, 25)])
def test_sweeps(client, var, start, stop, step, n):
    r = client.post("/v1/sweep", json={"variable": var, "start": start, "stop": stop, "step": step})
    points = r.json()["points"]
    assert len(points) == n and points[-1]["inputs"][var] == pytest.approx(stop)
