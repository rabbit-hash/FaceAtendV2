"""
Lightweight Face Detection, 112x112 Alignment & Multi-Model Recognition Registry
================================================================================
Supports the three pretrained face recognition models compared in Proposal Kelompok 12:
  - M1: buffalo_s        (InsightFace Buffalo_S baseline, ArcFace w600k_mbf)
  - M2: edgeface_xs      (EdgeFace-XS gamma=0.6, 1.77M params, IJCB 2023 compact track)
  - M3: ghostfacenet_v2  (GhostFaceNet lightweight FP32 ONNX, 112x112 -> 512-d)

All three models operate on 112x112 5-point aligned face crops produced by
InsightFace's SCRFD detector + norm_crop, and output L2-normalized 512-d embeddings.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

SUPPORTED_MODELS = ("buffalo_s", "edgeface_xs", "ghostfacenet_v2")

MODEL_METADATA = {
    "buffalo_s": {
        "label": "Buffalo_S (Baseline)",
        "params": "~13M (MobileFaceNet + SCRFD)",
        "input_size": 112,
        "embedding_dim": 512,
    },
    "edgeface_xs": {
        "label": "EdgeFace-XS (1.77M)",
        "params": "1.77M",
        "input_size": 112,
        "embedding_dim": 512,
    },
    "ghostfacenet_v2": {
        "label": "GhostFaceNetV2",
        "params": "60-275 MFLOPs",
        "input_size": 112,
        "embedding_dim": 512,
    },
}

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "ml_model" / "weights"

_insight_app = None
_insight_lock = threading.Lock()
_onnx_sessions: Dict[str, object] = {}
_onnx_lock = threading.Lock()


@dataclass
class DetectedFace:
    bbox: List[float]
    det_score: float
    kps: Optional[np.ndarray]
    aligned_112: np.ndarray  # BGR 112x112 aligned face crop
    buffalo_embedding: Optional[List[float]] = None


def _get_weights_dir() -> Path:
    env_dir = os.getenv("MODELS_DIR")
    base = Path(env_dir) if env_dir else _DEFAULT_WEIGHTS_DIR
    if not base.is_absolute():
        base = (Path(__file__).resolve().parents[2] / base).resolve()
    return base


def _l2_normalize(vec: np.ndarray) -> List[float]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.tolist()


def get_insight_app():
    """Lazy-load InsightFace buffalo_s (SCRFD detector + 5pt kps + ArcFace recognizer)."""
    global _insight_app
    if _insight_app is None:
        with _insight_lock:
            if _insight_app is None:
                from insightface.app import FaceAnalysis

                _insight_app = FaceAnalysis(
                    name="buffalo_s", providers=["CPUExecutionProvider"]
                )
                # 640x640 det_size improves multi-face group detection (5 students in 720p)
                det_size = int(os.getenv("FACE_DET_SIZE", "640"))
                _insight_app.prepare(ctx_id=0, det_size=(det_size, det_size))
    return _insight_app


def _get_onnx_session(model_name: str):
    if model_name not in ("edgeface_xs", "ghostfacenet_v2"):
        raise ValueError(f"Unsupported ONNX recognizer: {model_name}")

    if model_name not in _onnx_sessions:
        with _onnx_lock:
            if model_name not in _onnx_sessions:
                import onnxruntime as ort

                filename = (
                    "edgeface_xs_gamma_06.onnx"
                    if model_name == "edgeface_xs"
                    else "ghostface_fp32.onnx"
                )
                path = _get_weights_dir() / filename
                if not path.exists():
                    import sys

                    ml_dir = Path(__file__).resolve().parents[3] / "ml_model"
                    if str(ml_dir) not in sys.path:
                        sys.path.insert(0, str(ml_dir))
                    from download_models import download_all

                    download_all(path.parent)
                _onnx_sessions[model_name] = ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
    return _onnx_sessions[model_name]


def _align_face_112(bgr_image: np.ndarray, bbox: Sequence[float], kps: Optional[np.ndarray]) -> np.ndarray:
    """Align face to 112x112 using 5-point landmarks (ArcFace template) or bbox fallback."""
    if kps is not None:
        try:
            from insightface.utils import face_align

            aligned = face_align.norm_crop(bgr_image, landmark=kps, image_size=112)
            if aligned is not None and aligned.shape[:2] == (112, 112):
                return aligned
        except Exception:
            pass

    h, w = bgr_image.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))
    crop = bgr_image[y1:y2, x1:x2]
    if crop.size == 0:
        return cv2.resize(bgr_image, (112, 112), interpolation=cv2.INTER_AREA)
    return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)


def detect_and_align_faces(
    bgr_image: np.ndarray,
    max_faces: int = 10,
    min_det_score: float = 0.45,
) -> tuple[List[DetectedFace], float]:
    """
    Detect all faces using SCRFD ONLY (without running Buffalo_S recognition)
    and align each face to 112x112 via 5-point landmarks.
    Separating SCRFD detection from recognition guarantees fair, apples-to-apples
    embedding latency measurement across Buffalo_S, EdgeFace-XS, and GhostFaceNetV2 (RQ2).
    """
    t0 = time.perf_counter()
    app = get_insight_app()

    # Preserve good resolution for 5-person group captures (up to 1280px width)
    img = bgr_image
    scale_back = 1.0
    h, w = img.shape[:2]
    if w > 1280:
        scale_back = w / 1280.0
        img = cv2.resize(img, (1280, int(h / scale_back)), interpolation=cv2.INTER_AREA)

    detected: List[DetectedFace] = []
    det_model = getattr(app, "det_model", None)
    if det_model is not None:
        bboxes, kpss = det_model.detect(img, max_num=0, metric="default")
        if bboxes is not None and len(bboxes) > 0:
            for i in range(bboxes.shape[0]):
                det_score = float(bboxes[i, 4])
                if det_score < min_det_score:
                    continue
                bbox = [float(v) * scale_back for v in bboxes[i, :4]]
                kps_orig = (kpss[i] * scale_back) if kpss is not None else None
                aligned = _align_face_112(bgr_image, bbox, kps_orig)
                detected.append(
                    DetectedFace(
                        bbox=bbox,
                        det_score=det_score,
                        kps=kps_orig,
                        aligned_112=aligned,
                        buffalo_embedding=None,
                    )
                )
    else:
        raw_faces = app.get(img) or []
        for f in raw_faces:
            det_score = float(getattr(f, "det_score", 1.0))
            if det_score < min_det_score:
                continue
            bbox = [float(v) * scale_back for v in f.bbox[:4]]
            kps = getattr(f, "kps", None)
            kps_orig = (kps * scale_back) if kps is not None else None
            aligned = _align_face_112(bgr_image, bbox, kps_orig)
            detected.append(
                DetectedFace(
                    bbox=bbox,
                    det_score=det_score,
                    kps=kps_orig,
                    aligned_112=aligned,
                    buffalo_embedding=None,
                )
            )

    # Sort highest detection score first, cap at max_faces, then order left-to-right
    detected.sort(key=lambda d: d.det_score, reverse=True)
    detected = detected[:max_faces]
    detected.sort(key=lambda d: d.bbox[0])

    detect_ms = (time.perf_counter() - t0) * 1000.0
    return detected, round(detect_ms, 2)


def extract_embedding_for_model(
    aligned_112_bgr: np.ndarray,
    model_name: str,
    cached_buffalo_emb: Optional[List[float]] = None,
) -> tuple[List[float], float]:
    """
    Extract an L2-normalized 512-d face embedding from an aligned 112x112 BGR face
    using the specified model (buffalo_s | edgeface_xs | ghostfacenet_v2).
    """
    model_key = (model_name or "buffalo_s").lower().strip()
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {SUPPORTED_MODELS}")

    t0 = time.perf_counter()

    if model_key == "buffalo_s":
        app = get_insight_app()
        rec_model = app.models.get("recognition")
        if rec_model is not None:
            emb = rec_model.get_feat(aligned_112_bgr)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return _l2_normalize(emb), round(elapsed_ms, 2)
        if cached_buffalo_emb is not None:
            return cached_buffalo_emb, round((time.perf_counter() - t0) * 1000.0, 2)
        faces = app.get(aligned_112_bgr)
        if faces and getattr(faces[0], "embedding", None) is not None:
            return _l2_normalize(faces[0].embedding), round((time.perf_counter() - t0) * 1000.0, 2)
        raise RuntimeError("Buffalo_S failed to extract embedding from aligned face")

    session = _get_onnx_session(model_key)
    rgb = cv2.cvtColor(aligned_112_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if model_key == "edgeface_xs":
        # EdgeFace-XS ONNX: NCHW (1, 3, 112, 112), RGB normalized to [-1, 1]
        norm = (rgb / 255.0 - 0.5) / 0.5
        tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
    else:
        # GhostFaceNetV2 ONNX: NHWC (1, 112, 112, 3), RGB normalized to [-1, 1]
        tensor = ((rgb - 127.5) * 0.0078125)[np.newaxis, ...]

    inp_name = session.get_inputs()[0].name
    out = session.run(None, {inp_name: tensor})[0][0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _l2_normalize(out), round(elapsed_ms, 2)


def get_weights_availability() -> Dict[str, dict]:
    wdir = _get_weights_dir()
    files = {
        "edgeface_xs": wdir / "edgeface_xs_gamma_06.onnx",
        "ghostfacenet_v2": wdir / "ghostface_fp32.onnx",
        "anti_spoof_mn3": wdir / "anti-spoof-mn3.onnx",
        "minifasnet_v2": wdir / "minifasnet_v2.onnx",
        "zero_dce_pp": wdir / "zero_dce_pp.onnx",
    }
    status = {
        "buffalo_s": {
            **MODEL_METADATA["buffalo_s"],
            "available": True,
            "loaded": _insight_app is not None,
        }
    }
    for k, p in files.items():
        meta = MODEL_METADATA.get(k, {"label": k})
        status[k] = {
            **meta,
            "available": p.exists() and p.stat().st_size > 1000,
            "file_size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0,
            "loaded": k in _onnx_sessions,
        }
    return status
