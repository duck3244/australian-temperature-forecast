"""Verifies GET /api/trainings after a successful training run."""
import time


def test_list_trainings_includes_recent_job(client):
    # Start a quick training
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
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # Wait for completion
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        s = client.get(f"/api/trainings/{job_id}").json()
        if s["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert s["status"] == "completed", s

    # List endpoint must include this job
    r = client.get("/api/trainings")
    assert r.status_code == 200
    jobs = r.json()
    assert any(j["job_id"] == job_id for j in jobs)
    mine = next(j for j in jobs if j["job_id"] == job_id)
    assert mine["config"]["model_type"] == "lstm"
    assert mine["config"]["epochs"] == 1
    assert mine["metrics"] is not None
    assert mine["started_at"] and mine["finished_at"]
