"""
GPU switch shared by FastAPI and CLI entry points.

Controlled by env var USE_GPU:
  - "0" / "false" / "no"  → hide all GPUs (CPU-only)
  - anything else / unset → use GPU if available, with memory growth enabled
"""
import logging
import os

log = logging.getLogger(__name__)


def _truthy(value: str | None) -> bool:
    if value is None:
        return True
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def configure_gpu() -> dict:
    """
    Apply the USE_GPU switch. Must run BEFORE any heavy TF op.
    Returns a small status dict for logging/diagnostics.
    """
    use_gpu = _truthy(os.environ.get("USE_GPU"))

    if not use_gpu:
        # Must be set before tensorflow imports devices
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        log.info("GPU disabled (USE_GPU=%s). Running on CPU.", os.environ.get("USE_GPU"))
        return {"gpu_enabled": False, "devices": []}

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        log.warning("USE_GPU requested but no GPU detected; continuing on CPU.")
        return {"gpu_enabled": False, "devices": []}

    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError as e:
            log.warning("Could not set memory growth on %s: %s", g.name, e)

    log.info("GPU enabled. Devices: %s", [g.name for g in gpus])
    return {"gpu_enabled": True, "devices": [g.name for g in gpus]}
