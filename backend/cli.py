"""
cli.py — CLI 진입점. FastAPI와 동일한 GPU 스위치 및 서비스 레이어 사용.
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# GPU 스위치는 TF import 전에 실행되어야 한다
from app.core.logging import setup_logging
from app.core.gpu import configure_gpu
from app.core.seed import configure_determinism

setup_logging()
configure_gpu()
configure_determinism()

from app.services.pipeline import ForecastPipelineService, TrainingConfig


def _print_event(event: dict) -> None:
    kind = event.get("type")
    if kind == "stage":
        print(f"▶ {event['stage']}")
    elif kind == "epoch":
        print(
            f"  epoch {event['epoch']:>3}/{event['total_epochs']}"
            f"  loss={event['loss']:.4f}  val_loss={event['val_loss']:.4f}"
            f"  mae={event['mae']:.4f}  val_mae={event['val_mae']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Australian temperature forecast CLI")
    parser.add_argument("--model", choices=["lstm", "bilstm", "gru"], default="lstm")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=60)
    parser.add_argument("--forecast-horizon", type=int, default=7)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--dataset", help="CSV filename under backend/data/")
    src.add_argument("--simulated", action="store_true", help="Use synthetic data")
    parser.add_argument("--country", help="Kaggle country filter (e.g. Australia)")
    args = parser.parse_args()

    config = TrainingConfig(
        model_type=args.model,
        sequence_length=args.sequence_length,
        forecast_horizon=args.forecast_horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_name=args.dataset,
        kaggle_country=args.country,
        use_simulated=args.simulated or args.dataset is None,
    )

    service = ForecastPipelineService(config)
    result = service.run(on_event=_print_event)

    print("\n=== metrics ===")
    print(json.dumps(result["metrics"]["basic_metrics"], indent=2))
    print("\n=== forecast ===")
    for d, t in zip(result["forecast"]["dates"], result["forecast"]["temperatures"]):
        print(f"  {d}: {t:.2f}°C")
    print(f"\nmodel saved: {result['model_path']}")


if __name__ == "__main__":
    main()
