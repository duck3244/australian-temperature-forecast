"""
Deterministic setup shared by CLI and FastAPI.

Must be called after configure_gpu() (so CUDA_VISIBLE_DEVICES is set) but
before any Keras layer or tf.data pipeline is instantiated — op determinism
needs to be enabled before ops register their kernels.

Note on reproducibility scope
-----------------------------
This configures TF / NumPy / Python seeds + TF op determinism. Data generation,
preprocessing, and initial model weights become bit-identical across runs.

Training loss on CPU LSTM + Adam can still drift by ~0.1-0.2% across fresh
processes due to floating-point reduction order inside TF's multi-threaded
CPU kernels. For strict reproducibility, pin TF intra/inter-op threads to 1
(not enabled here — it slows training materially). Acceptable for MVP.

Key env vars (set before the process starts for full effect):
  SEED=42                  — application seed (default 42)
  PYTHONHASHSEED=42        — Python hash randomization
  TF_ENABLE_ONEDNN_OPTS=0  — optional, disables oneDNN FP reordering
"""
import logging
import os
import random

log = logging.getLogger(__name__)


def _read_seed(default: int = 42) -> int:
    raw = os.environ.get("SEED")
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("invalid SEED=%r; falling back to %d", raw, default)
        return default


def configure_determinism() -> int:
    """
    Seed Python/NumPy/TF and enable deterministic TF ops.
    Returns the seed used.
    """
    seed = _read_seed()
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    import tensorflow as tf
    # set_random_seed covers Python/NumPy/TF global + per-op seeds (TF 2.7+)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        # TF < 2.9 — fall back to env vars only
        log.warning("tf.config.experimental.enable_op_determinism unavailable")

    log.info("determinism configured (seed=%d)", seed)
    return seed
