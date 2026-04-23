"""
ForecastPipelineService — CLI와 API가 공유하는 전체 파이프라인.

(기존 cli.py의 AustralianTemperaturePipeline에서 추출. 서버 맥락에서
사용하기 위해 progress_callback 훅을 추가했고, 파일/데이터 경로는
app.core.settings.DATA_DIR / MODEL_DIR을 사용한다.)
"""
from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from tensorflow.keras import callbacks as keras_callbacks

from app.core.settings import DATA_DIR, MODEL_DIR
from data_generator import AustralianTemperatureGenerator
from data_preprocessor import DataLoader, DataPreprocessor
from evaluator import ModelEvaluator
from model_builder import LSTMModelBuilder

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict], None] | None


@dataclass
class TrainingConfig:
    model_type: str = "lstm"  # lstm | bilstm | gru
    sequence_length: int = 60
    forecast_horizon: int = 7
    lstm_units: list[int] = field(default_factory=lambda: [128, 64, 32])
    epochs: int = 50
    batch_size: int = 32

    # Data source (exactly one path is taken):
    dataset_name: str | None = None   # CSV under DATA_DIR
    kaggle_country: str | None = None
    use_simulated: bool = False


class _EpochEventCallback(keras_callbacks.Callback):
    """Keras 콜백 → 외부 progress_callback으로 이벤트 전달 + 취소 플래그 검사."""

    def __init__(
        self,
        on_event: ProgressCallback,
        total_epochs: int,
        should_cancel: Callable[[], bool] | None = None,
    ):
        super().__init__()
        self.on_event = on_event
        self.total_epochs = total_epochs
        self.should_cancel = should_cancel

    def on_epoch_end(self, epoch: int, logs: dict | None = None):
        if self.on_event is not None:
            logs = logs or {}
            self.on_event(
                {
                    "type": "epoch",
                    "epoch": epoch + 1,
                    "total_epochs": self.total_epochs,
                    "loss": float(logs.get("loss", 0.0)),
                    "val_loss": float(logs.get("val_loss", 0.0)),
                    "mae": float(logs.get("mae", 0.0)),
                    "val_mae": float(logs.get("val_mae", 0.0)),
                }
            )
        # Checked at epoch boundary — Keras stops after the current epoch.
        if self.should_cancel is not None and self.should_cancel():
            self.model.stop_training = True


class CancelledError(RuntimeError):
    """Raised by the pipeline when a cancel request is honoured."""


class ForecastPipelineService:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.df: pd.DataFrame | None = None
        self.preprocessor: DataPreprocessor | None = None
        self.model = None
        self.history = None

    # ---------- public ----------

    def run(
        self,
        on_event: ProgressCallback = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict:
        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise CancelledError("cancelled by client")

        self._emit(on_event, {"type": "stage", "stage": "data_load"})
        self.df = self._load_data()
        check_cancel()

        self._emit(on_event, {"type": "stage", "stage": "preprocess"})
        splits = self._preprocess()
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
        check_cancel()

        self._emit(on_event, {"type": "stage", "stage": "build_model"})
        self.model = self._build_model(X_train.shape[1:])
        check_cancel()

        self._emit(
            on_event,
            {"type": "stage", "stage": "train", "samples": int(len(X_train))},
        )
        self.history = self._train(X_train, y_train, X_val, y_val, on_event, should_cancel)
        # If fit exited early due to cancel, raise — we won't evaluate/save.
        check_cancel()

        self._emit(on_event, {"type": "stage", "stage": "evaluate"})
        metrics = self._evaluate(X_test, y_test)

        self._emit(on_event, {"type": "stage", "stage": "forecast"})
        forecast = self._forecast_future()

        self._emit(on_event, {"type": "stage", "stage": "save"})
        model_path = self._save_model(metrics=metrics)

        return {
            "metrics": metrics,
            "forecast": forecast,
            "model_path": model_path,
            "history": {k: [float(v) for v in vs] for k, vs in self.history.history.items()},
        }

    # ---------- steps ----------

    def _load_data(self) -> pd.DataFrame:
        cfg = self.config
        if cfg.dataset_name:
            path = DATA_DIR / cfg.dataset_name
            if not path.exists():
                raise FileNotFoundError(f"Dataset not found: {cfg.dataset_name}")
            # Kaggle-style raw CSVs need preparation; simple CSVs load directly.
            if cfg.kaggle_country:
                from kaggle_data_loader import KaggleClimateDataLoader
                loader = KaggleClimateDataLoader()
                df = loader.load_csv(str(path))
                df = loader.prepare_global_temperature_data(df, country=cfg.kaggle_country)
                df = loader.handle_missing_values(df, method="interpolate")
                date_span = (df["Date"].max() - df["Date"].min()).days
                if len(df) < date_span * 0.5:
                    df = loader.resample_to_daily(df)
                return df
            return DataLoader.load_csv(str(path))

        if cfg.use_simulated:
            gen = AustralianTemperatureGenerator()
            df = gen.generate_temperature_data()
            return df

        raise ValueError("TrainingConfig must set dataset_name or use_simulated")

    def _preprocess(self):
        self.preprocessor = DataPreprocessor(
            sequence_length=self.config.sequence_length,
            forecast_horizon=self.config.forecast_horizon,
        )
        self.df = self.preprocessor.engineer_features(self.df)
        return self.preprocessor.prepare_datasets(self.df)

    def _build_model(self, input_shape):
        builder = LSTMModelBuilder(
            sequence_length=self.config.sequence_length,
            forecast_horizon=self.config.forecast_horizon,
            lstm_units=self.config.lstm_units,
        )
        return builder.get_model(model_type=self.config.model_type, input_shape=input_shape)

    def _train(self, X_train, y_train, X_val, y_val,
               on_event: ProgressCallback,
               should_cancel: Callable[[], bool] | None = None):
        cb_list = [
            keras_callbacks.EarlyStopping(
                monitor="val_loss", patience=15, restore_best_weights=True, verbose=0
            ),
            keras_callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=10, min_lr=1e-7, verbose=0
            ),
            keras_callbacks.ModelCheckpoint(
                filepath=str(MODEL_DIR / "best_model.h5"),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            ),
            _EpochEventCallback(
                on_event, total_epochs=self.config.epochs, should_cancel=should_cancel
            ),
        ]
        return self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=cb_list,
            verbose=0,
        )

    def _evaluate(self, X_test, y_test) -> dict:
        y_pred = self.model.predict(X_test, verbose=0)
        y_test_orig = self.preprocessor.inverse_transform(y_test)
        y_pred_orig = self.preprocessor.inverse_transform(y_pred)
        evaluator = ModelEvaluator()
        return evaluator.comprehensive_evaluation(y_test_orig, y_pred_orig)

    def _forecast_future(self) -> dict:
        last_seq = self.preprocessor.get_last_sequence(self.df)
        future_pred = self.model.predict(last_seq, verbose=0)
        future_temps = self.preprocessor.inverse_transform(future_pred).flatten()

        last_date = self.df["Date"].iloc[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=self.config.forecast_horizon,
            freq="D",
        )
        return {
            "dates": [d.strftime("%Y-%m-%d") for d in future_dates],
            "temperatures": [float(t) for t in future_temps],
        }

    def _save_model(self, metrics: dict | None = None) -> str:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = MODEL_DIR / f"model_{timestamp}"
        model_path = base.with_suffix(".h5")
        self.model.save(str(model_path))

        # Preprocessor holds the fit scaler + feature columns — needed for forecast.
        with open(base.with_suffix(".preprocessor.pkl"), "wb") as f:
            pickle.dump(self.preprocessor, f)

        manifest = {
            "name": base.name,
            "model_path": model_path.name,
            "preprocessor_path": base.with_suffix(".preprocessor.pkl").name,
            "config": asdict(self.config),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "last_date": (
                self.df["Date"].iloc[-1].strftime("%Y-%m-%d") if self.df is not None else None
            ),
            "metrics": (metrics or {}).get("basic_metrics", {}),
        }
        with open(base.with_suffix(".manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

        return str(model_path)

    @staticmethod
    def _emit(on_event: ProgressCallback, event: dict) -> None:
        if on_event is not None:
            on_event(event)
        else:
            log.info("pipeline event: %s", event)
