"""
Forecast service — loads a saved model + preprocessor and runs inference.

Model files live under MODEL_DIR as a trio:
  {name}.h5                 — Keras model
  {name}.preprocessor.pkl   — pickled DataPreprocessor (with fit scaler)
  {name}.manifest.json      — metadata
"""
from __future__ import annotations

import json
import logging
import pickle
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from threading import Lock

import pandas as pd

from app.core.settings import DATA_DIR, MODEL_DIR
from data_generator import AustralianTemperatureGenerator
from data_preprocessor import DataLoader

log = logging.getLogger(__name__)

_LOAD_LOCK = Lock()
_MAX_CACHE = 3
_cache: "OrderedDict[str, tuple]" = OrderedDict()  # name -> (model, preprocessor, manifest)


def list_model_names() -> list[str]:
    """Return names of models that have a complete trio (model+preprocessor+manifest)."""
    names: list[str] = []
    for manifest_path in sorted(MODEL_DIR.glob("*.manifest.json")):
        base = manifest_path.with_suffix("").with_suffix("")  # strip .manifest.json
        if (base.with_suffix(".h5").exists()
                and base.with_suffix(".preprocessor.pkl").exists()):
            names.append(base.name)
    return names


def read_manifest(name: str) -> dict:
    path = MODEL_DIR / f"{name}.manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"No manifest for model '{name}'")
    with open(path) as f:
        return json.load(f)


def delete_model(name: str) -> None:
    base = MODEL_DIR / name
    removed = []
    for suffix in (".h5", ".preprocessor.pkl", ".manifest.json"):
        p = base.with_suffix(suffix)
        if p.exists():
            p.unlink()
            removed.append(p.name)
    _cache.pop(name, None)
    log.info("deleted model '%s': %s", name, removed)


def _load(name: str):
    """Load model+preprocessor+manifest with LRU caching."""
    with _LOAD_LOCK:
        if name in _cache:
            _cache.move_to_end(name)
            return _cache[name]

        manifest = read_manifest(name)
        base = MODEL_DIR / name

        # Lazy TF import so it stays out of the app startup path unless needed
        from tensorflow.keras.models import load_model

        model = load_model(str(base.with_suffix(".h5")), compile=False)
        with open(base.with_suffix(".preprocessor.pkl"), "rb") as f:
            preprocessor = pickle.load(f)

        while len(_cache) >= _MAX_CACHE:
            _cache.popitem(last=False)
        _cache[name] = (model, preprocessor, manifest)
        return _cache[name]


def _load_source_df(manifest: dict, dataset_name: str | None) -> pd.DataFrame:
    """Choose data for the input context: explicit dataset_name wins, otherwise
    the one listed in manifest.config, otherwise regenerate simulated data."""
    target = dataset_name or (manifest.get("config") or {}).get("dataset_name")
    if target:
        path = DATA_DIR / target
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {target}")
        return DataLoader.load_csv(str(path))
    # simulated fallback matches what cli.py/service does by default
    gen = AustralianTemperatureGenerator()
    return gen.generate_temperature_data()


def run_forecast(name: str, dataset_name: str | None = None,
                 history_points: int = 60) -> dict:
    """
    Run a forecast for the given model.

    Returns past context (for the chart) and predicted future points.
    """
    model, preprocessor, manifest = _load(name)
    df = _load_source_df(manifest, dataset_name)

    # Re-run feature engineering (fill MA/Std columns) with the preprocessor,
    # then scale using the fit scaler bound to the preprocessor.
    df = preprocessor.engineer_features(df)
    last_seq = preprocessor.get_last_sequence(df)

    future = model.predict(last_seq, verbose=0)
    future_temps = preprocessor.inverse_transform(future).flatten()

    last_date = pd.to_datetime(df["Date"].iloc[-1])
    horizon = preprocessor.forecast_horizon
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1), periods=horizon, freq="D"
    )

    tail = df[["Date", "Temperature"]].tail(history_points)

    return {
        "history": [
            {"date": pd.to_datetime(r["Date"]).strftime("%Y-%m-%d"),
             "temperature": float(r["Temperature"])}
            for _, r in tail.iterrows()
        ],
        "forecast": [
            {"date": d.strftime("%Y-%m-%d"), "temperature": float(t)}
            for d, t in zip(future_dates, future_temps)
        ],
        "model_name": name,
        "source_dataset": dataset_name or (manifest.get("config") or {}).get("dataset_name"),
    }
