"""
Passive Face Anti-Spoofing (Liveness Detection) Module
======================================================
Uses lightweight MobileNetV3 passive anti-spoofing classifier
(anti-spoof-mn3.onnx, ~3.0M params, trained on CelebA-Spoof, input 128x128 RGB).

Context-aware cropping (1.4x expanded square bbox) preserves screen borders,
paper edges, and background cues as recommended by [42], [43].
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "ml_model" / "weights"

# Official anti-spoof-mn3.onnx BGR normalization parameters (kprokofi / Open Model Zoo)
# Model weights expect BGR channel order with mean=[107.8395, 119.5950, 151.2405]
_MEAN_BGR = np.array([107.8395, 119.5950, 151.2405], dtype=np.float32).reshape(1, 1, 3)
_STD_BGR = np.array([55.0035, 56.4570, 63.0105], dtype=np.float32).reshape(1, 1, 3)

_fas_session = None
_fas_lock = threading.Lock()


def _get_weights_path() -> Path:
    env_dir = os.getenv("MODELS_DIR")
    base = Path(env_dir) if env_dir else _DEFAULT_WEIGHTS_DIR
    if not base.is_absolute():
        base = (Path(__file__).resolve().parents[2] / base).resolve()
    return base / "anti-spoof-mn3.onnx"


def get_fas_session():
    """Lazy-load MobileNetV3 anti-spoofing ONNX session (thread-safe)."""
    global _fas_session
    if _fas_session is None:
        with _fas_lock:
            if _fas_session is None:
                import onnxruntime as ort

                path = _get_weights_path()
                if not path.exists():
                    import sys

                    ml_dir = Path(__file__).resolve().parents[3] / "ml_model"
                    if str(ml_dir) not in sys.path:
                        sys.path.insert(0, str(ml_dir))
                    from download_models import download_all

                    download_all(path.parent)
                _fas_session = ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
    return _fas_session


def crop_face_with_context(
    bgr_image: np.ndarray, bbox: Sequence[float], scale: float = 1.4
) -> np.ndarray:
    """
    Extract a square context-expanded crop around a face bounding box [x1, y1, x2, y2].
    Pads with border replication when the expanded box crosses frame boundaries.
    """
    h, w = bgr_image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(bw, bh) * scale

    nx1 = int(round(cx - side / 2.0))
    ny1 = int(round(cy - side / 2.0))
    nx2 = int(round(cx + side / 2.0))
    ny2 = int(round(cy + side / 2.0))

    pad_left = max(0, -nx1)
    pad_top = max(0, -ny1)
    pad_right = max(0, nx2 - w)
    pad_bottom = max(0, ny2 - h)

    cx1 = max(0, nx1)
    cy1 = max(0, ny1)
    cx2 = min(w, nx2)
    cy2 = min(h, ny2)

    crop = bgr_image[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return cv2.resize(bgr_image, (128, 128), interpolation=cv2.INTER_AREA)

    if any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom)):
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE,
        )
    return crop


def predict_liveness(
    bgr_image: np.ndarray,
    bbox: Sequence[float],
    threshold: float | None = None,
) -> dict:
    """
    Run passive face anti-spoofing on a detected face region.

    Returns:
        {
          "is_live": bool,
          "liveness_score": float (0..1, probability of bona fide / real),
          "spoof_score": float (0..1, probability of presentation attack),
          "threshold": float,
          "liveness_ms": float,
        }
    """
    t0 = time.perf_counter()
    thr = (
        threshold
        if threshold is not None
        else float(os.getenv("LIVENESS_THRESHOLD", "0.65"))
    )

    session = get_fas_session()
    crop = crop_face_with_context(bgr_image, bbox, scale=1.2)
    resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm = (resized - _MEAN_BGR) / _STD_BGR
    tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 128, 128) BGR

    inp_name = session.get_inputs()[0].name
    out = session.run(None, {inp_name: tensor})[0][0]  # [p_real, p_spoof]

    # Safety softmax if custom fine-tuned model outputs raw logits
    if not (0.0 <= float(out[0]) <= 1.0 and 0.0 <= float(out[1]) <= 1.0 and abs(float(out.sum()) - 1.0) < 1e-2):
        e = np.exp(out - np.max(out))
        probs = e / np.sum(e)
    else:
        probs = out

    live_prob = float(probs[0])
    spoof_prob = float(probs[1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "is_live": live_prob >= thr,
        "liveness_score": round(live_prob, 4),
        "spoof_score": round(spoof_prob, 4),
        "threshold": thr,
        "liveness_ms": round(elapsed_ms, 2),
    }
