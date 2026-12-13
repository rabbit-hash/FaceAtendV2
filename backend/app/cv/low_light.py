"""
Low-Light Check & Zero-DCE++ Enhancement Module
===============================================
Reference: Li et al., "Learning to Enhance Low-Light Image via Zero-Reference
Deep Curve Estimation," IEEE TPAMI 2022 (~10K parameters).

Runs zero_dce_pp.onnx on ONNX Runtime CPUExecutionProvider.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "ml_model" / "weights"

_session = None
_session_lock = threading.Lock()


def _get_weights_path() -> Path:
    env_dir = os.getenv("MODELS_DIR")
    base = Path(env_dir) if env_dir else _DEFAULT_WEIGHTS_DIR
    if not base.is_absolute():
        base = (Path(__file__).resolve().parents[2] / base).resolve()
    return base / "zero_dce_pp.onnx"


def get_zero_dce_session():
    """Lazy-load Zero-DCE++ ONNX Runtime session (thread-safe)."""
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                import onnxruntime as ort

                path = _get_weights_path()
                if not path.exists():
                    # Auto-download and export if missing
                    import sys

                    ml_dir = Path(__file__).resolve().parents[3] / "ml_model"
                    if str(ml_dir) not in sys.path:
                        sys.path.insert(0, str(ml_dir))
                    from download_models import download_all

                    download_all(path.parent)
                _session = ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
    return _session


def compute_mean_luma(bgr_image: np.ndarray) -> float:
    """Compute mean grayscale luminance (0-255) of a BGR image."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def enhance_with_zero_dce_pp(bgr_image: np.ndarray, max_side: int = 640) -> np.ndarray:
    """
    Enhance a dim BGR image using Zero-DCE++ ONNX (~10K params).
    Downscales large frames before curve estimation for fast CPU inference,
    or runs directly if within max_side.
    """
    session = get_zero_dce_session()
    orig_h, orig_w = bgr_image.shape[:2]

    work = bgr_image
    resized = False
    if max(orig_h, orig_w) > max_side:
        scale = max_side / max(orig_h, orig_w)
        work = cv2.resize(
            bgr_image,
            (max(16, int(orig_w * scale)), max(16, int(orig_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        resized = True

    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)

    inp_name = session.get_inputs()[0].name
    out = session.run(None, {inp_name: tensor})[0]  # (1, 3, H, W)
    out_rgb = np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 1.0)
    out_bgr = cv2.cvtColor((out_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    if resized:
        out_bgr = cv2.resize(out_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return out_bgr


def apply_low_light_stage(
    bgr_image: np.ndarray,
    mode: str = "auto",
    luma_threshold: float | None = None,
) -> Tuple[np.ndarray, dict]:
    """
    Execute the Low-Light Check + Zero-DCE++ stage.

    Args:
        bgr_image: Input BGR frame.
        mode: "auto" (enhance if mean_luma < threshold), "on" (force enhance), or "off".
        luma_threshold: Mean luma threshold (0-255). Defaults to LOW_LIGHT_LUMA_THRESHOLD env or 75.0.

    Returns:
        (output_bgr_image, telemetry_dict)
    """
    t0 = time.perf_counter()
    mean_luma = compute_mean_luma(bgr_image)
    thr = (
        luma_threshold
        if luma_threshold is not None
        else float(os.getenv("LOW_LIGHT_LUMA_THRESHOLD", "75.0"))
    )
    mode_norm = (mode or "auto").lower().strip()
    is_dim = mean_luma < thr
    should_enhance = mode_norm == "on" or (mode_norm == "auto" and is_dim)

    enhanced = False
    out_img = bgr_image
    luma_after = mean_luma

    if should_enhance:
        try:
            out_img = enhance_with_zero_dce_pp(bgr_image)
            enhanced = True
            luma_after = compute_mean_luma(out_img)
        except Exception as exc:
            print(f"[Zero-DCE++] Enhancement failed, falling back to original frame: {exc}")
            out_img = bgr_image
            enhanced = False

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_img, {
        "mode": mode_norm,
        "mean_luma_before": round(mean_luma, 2),
        "mean_luma_after": round(luma_after, 2),
        "is_dim": is_dim,
        "enhanced": enhanced,
        "enhance_ms": round(elapsed_ms, 2),
    }
