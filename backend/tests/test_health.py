def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["gpu_enabled"] is False  # conftest forces CPU
    assert body["tf_version"].startswith("2.")
