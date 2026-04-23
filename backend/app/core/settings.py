import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ["DATA_DIR"]) if "DATA_DIR" in os.environ else BACKEND_DIR / "data"
MODEL_DIR = Path(os.environ["MODEL_DIR"]) if "MODEL_DIR" in os.environ else BACKEND_DIR / "models"

# CORS — dev defaults; tighten or move to env in production
CORS_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

for d in (DATA_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
