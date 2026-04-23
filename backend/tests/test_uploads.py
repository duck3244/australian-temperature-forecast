import io
from pathlib import Path

import pandas as pd
import pytest


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture
def clean_upload_files():
    """Track temp uploads so each test's artifacts get removed."""
    from app.core.settings import DATA_DIR

    before = {p.name for p in DATA_DIR.iterdir()}
    yield DATA_DIR
    for p in DATA_DIR.iterdir():
        if p.name not in before:
            p.unlink()


def test_upload_success(client, clean_upload_files):
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=10, freq="D"),
        "Temperature": [20.0 + i * 0.1 for i in range(10)],
    })
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("custom.csv", _csv_bytes(df), "text/csv")},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["name"] == "custom.csv"
    assert body["row_count"] == 10
    assert (clean_upload_files / "custom.csv").exists()


def test_upload_rejects_non_csv(client):
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("image.png", b"\x89PNG", "image/png")},
    )
    assert r.status_code == 422


def test_upload_rejects_missing_columns(client, clean_upload_files):
    df = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("bogus.csv", _csv_bytes(df), "text/csv")},
    )
    assert r.status_code == 422
    assert "date" in r.json()["detail"].lower()


def test_upload_conflict_on_existing(client, clean_upload_files):
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=3, freq="D"),
        "Temperature": [10.0, 11.0, 12.0],
    })
    files = {"file": ("dup.csv", _csv_bytes(df), "text/csv")}
    r1 = client.post("/api/datasets/upload", files=files)
    assert r1.status_code == 201
    # second upload with same name
    r2 = client.post(
        "/api/datasets/upload",
        files={"file": ("dup.csv", _csv_bytes(df), "text/csv")},
    )
    assert r2.status_code == 409


def test_upload_strips_path_components(client, clean_upload_files):
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=3, freq="D"),
        "Temperature": [1.0, 2.0, 3.0],
    })
    r = client.post(
        "/api/datasets/upload",
        files={"file": ("../evil.csv", _csv_bytes(df), "text/csv")},
    )
    # Path is stripped; saved as 'evil.csv' under DATA_DIR
    assert r.status_code == 201
    assert r.json()["name"] == "evil.csv"
    assert (clean_upload_files / "evil.csv").exists()
    # Did NOT escape DATA_DIR
    assert not (clean_upload_files.parent / "evil.csv").exists()
