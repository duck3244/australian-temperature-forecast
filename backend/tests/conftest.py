"""
Test configuration:
- Force CPU-only TF before any import
- Redirect MODEL_DIR to a tmp directory so training tests don't pollute models/
- Provide a FastAPI TestClient fixture
"""
import os
import sys
import tempfile
from pathlib import Path

# Must be set before tensorflow / app imports.
os.environ["USE_GPU"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("SEED", "42")

_TMP_MODELS = tempfile.mkdtemp(prefix="test-models-")
os.environ["MODEL_DIR"] = _TMP_MODELS

# Backend root is this file's grandparent (backend/tests/conftest.py → backend/)
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Boot the FastAPI app once per session (TF import is expensive)."""
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def tmp_model_dir() -> Path:
    return Path(_TMP_MODELS)
