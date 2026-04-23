"""
E2E training test via the HTTP API. Trains 1 epoch on simulated data,
then verifies the saved trio (.h5 + .preprocessor.pkl + .manifest.json),
model listing, forecast, and delete.
"""
import time

import pytest


def _wait_for_job(client, job_id: str, timeout_s: float = 180):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = client.get(f"/api/trainings/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.5)
    pytest.fail(f"job {job_id} did not complete within {timeout_s}s")


def test_training_and_forecast_flow(client, tmp_model_dir):
    req = {
        "model_type": "lstm",
        "epochs": 1,
        "batch_size": 128,
        "sequence_length": 20,
        "forecast_horizon": 3,
        "use_simulated": True,
    }
    r = client.post("/api/trainings", json=req)
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    body = _wait_for_job(client, job_id)
    assert body["status"] == "completed", body
    assert body["result"]["metrics"]["mae"] > 0

    # Trio saved in tmp MODEL_DIR
    saved = sorted(tmp_model_dir.iterdir())
    assert any(p.name.endswith(".manifest.json") for p in saved)
    assert any(p.name.endswith(".preprocessor.pkl") for p in saved)
    assert any(p.name.endswith(".h5") and "best_model" not in p.name for p in saved)

    # Listed via API
    r = client.get("/api/models")
    assert r.status_code == 200
    models = r.json()
    assert len(models) >= 1
    model_name = models[-1]["name"]

    # Forecast works
    r = client.post(
        f"/api/models/{model_name}/forecast",
        json={"history_points": 20},
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["forecast"]) == 3
    assert len(body["history"]) == 20

    # Delete cleans up the trio
    r = client.delete(f"/api/models/{model_name}")
    assert r.status_code == 204
    r = client.get("/api/models")
    assert model_name not in {m["name"] for m in r.json()}


def test_training_invalid_config(client):
    r = client.post("/api/trainings", json={"epochs": 0})
    assert r.status_code == 422


def test_forecast_unknown_model(client):
    r = client.post("/api/models/unknown-model/forecast", json={})
    assert r.status_code == 404
