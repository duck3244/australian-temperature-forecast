"""Start a multi-epoch training, cancel immediately, verify it ends in cancelled state."""
import time


def test_cancel_running_job(client):
    r = client.post(
        "/api/trainings",
        json={
            "model_type": "lstm",
            "epochs": 20,
            "batch_size": 256,
            "sequence_length": 15,
            "forecast_horizon": 2,
            "use_simulated": True,
        },
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # Request cancel promptly
    time.sleep(0.3)
    c = client.post(f"/api/trainings/{job_id}/cancel")
    assert c.status_code == 202
    assert c.json()["cancel_requested"] is True

    # Wait for job to end in 'cancelled' state
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        s = client.get(f"/api/trainings/{job_id}").json()
        if s["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.3)
    assert s["status"] == "cancelled", s


def test_cancel_nonexistent_job(client):
    r = client.post("/api/trainings/does-not-exist/cancel")
    assert r.status_code == 404


def test_cancel_completed_job_conflict(client):
    # Run a tiny training to completion
    r = client.post(
        "/api/trainings",
        json={
            "model_type": "lstm",
            "epochs": 1,
            "batch_size": 256,
            "sequence_length": 15,
            "forecast_horizon": 2,
            "use_simulated": True,
        },
    )
    job_id = r.json()["job_id"]
    # Wait for completion
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        s = client.get(f"/api/trainings/{job_id}").json()
        if s["status"] == "completed":
            break
        time.sleep(0.3)
    assert s["status"] == "completed"

    # Cancel a completed job → 409
    r = client.post(f"/api/trainings/{job_id}/cancel")
    assert r.status_code == 409
