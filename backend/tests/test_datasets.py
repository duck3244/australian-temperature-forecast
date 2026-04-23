def test_list_datasets(client):
    r = client.get("/api/datasets")
    assert r.status_code == 200
    items = r.json()
    assert isinstance(items, list)
    names = {d["name"] for d in items}
    # The repo ships these CSVs under backend/data
    assert "australian_temperature_data.csv" in names


def test_preview_existing(client):
    r = client.get(
        "/api/datasets/australian_temperature_data.csv/preview",
        params={"max_points": 50},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "australian_temperature_data.csv"
    assert body["sampled"] <= 50
    assert len(body["points"]) == body["sampled"]
    first = body["points"][0]
    assert "date" in first and "temperature" in first


def test_preview_not_found(client):
    r = client.get("/api/datasets/does-not-exist.csv/preview")
    assert r.status_code == 404


def test_preview_validation(client):
    r = client.get(
        "/api/datasets/australian_temperature_data.csv/preview",
        params={"max_points": 1},  # below ge=10
    )
    assert r.status_code == 422
