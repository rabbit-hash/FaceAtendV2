"""
Face Recognition Engine Facade — FaceAttend V2
==============================================
Delegates to the modular V2 CV layer (`app.cv`), while preserving all V1
helper signatures (`extract_embedding_from_image`, `embedding_to_str`,
`str_to_embedding`, `cosine_similarity`, `recognize_against_students`, etc.)
for seamless backward compatibility.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Dict, List, Optional

import cv2
import numpy as np
from dotenv import load_dotenv

from .cv.pipeline import (
    SUPPORTED_MODELS,
    cosine_similarity,
    decode_bgr_image,
    extract_all_model_embeddings,
    get_models_status,
    parse_student_embeddings,
    process_frame_v2,
)
from .cv.recognizers import get_insight_app

load_dotenv()

THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.35"))
MATCH_MARGIN = float(os.getenv("FACE_MATCH_MARGIN", "0.03"))

# Legacy alias used by some unit tests
face_app = None


def _decode_any_image(image_input) -> Optional[np.ndarray]:
    if isinstance(image_input, str) and image_input.startswith("data:image"):
        try:
            payload = image_input.split(",", 1)[1]
            raw = base64.b64decode(payload)
            arr = np.frombuffer(raw, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            return None
    return decode_bgr_image(image_input)


def detect_face(image_input):
    """Detect faces using InsightFace app (helper preserved for unit test compatibility)."""
    img = _decode_any_image(image_input)
    if img is None:
        return None
    app = face_app if face_app is not None else get_insight_app()
    faces = app.get(img)
    return faces if faces else None


def extract_embedding_from_image(image_input, model_name: str = "buffalo_s") -> Optional[List[float]]:
    """Extract a single 512-d face embedding (primary face) for the requested model."""
    embs = extract_all_model_embeddings(image_input, models=(model_name,))
    if not embs or model_name not in embs:
        return None
    return embs[model_name]


def embedding_to_str(embedding: List[float]) -> str:
    """Serialize embedding list to JSON string."""
    return json.dumps(embedding)


def embeddings_dict_to_str(embeddings: Dict[str, List[float]]) -> str:
    """Serialize multi-model embeddings dict to JSON string."""
    return json.dumps(embeddings)


def str_to_embedding(s: Optional[str]) -> Optional[List[float]]:
    """Deserialize embedding list from JSON string."""
    if not s:
        return None
    try:
        data = json.loads(s)
        return data if isinstance(data, list) else None
    except Exception:
        return None


def calculate_similarity(a, b) -> float:
    """Alias for cosine_similarity (preserved for unit tests)."""
    return cosine_similarity(a, b)


def recognize_against_students(
    image_input,
    students: list,
    model_name: str = "buffalo_s",
    liveness_enabled: bool = False,
) -> tuple[Optional[int], float]:
    """
    Backward-compatible single-face recognition wrapper around `process_frame_v2`.
    Returns `(best_student_id | None, best_score)`.
    """
    result = process_frame_v2(
        image_input=image_input,
        students=students,
        model_name=model_name,
        liveness_enabled=liveness_enabled,
        low_light_mode="off",
        max_faces=5,
    )
    faces = result.get("faces") or []
    if not faces:
        return None, 0.0
    recognized = [f for f in faces if f.get("recognized")]
    if recognized:
        best = max(recognized, key=lambda x: x["score"])
        return best["student_id"], float(best["score"])
    best_any = max(faces, key=lambda x: x["score"])
    return None, float(best_any["score"])


def recognize_face(image_input, students: list, **kwargs):
    """V2 multi-face recognition entry point."""
    return process_frame_v2(image_input=image_input, students=students, **kwargs)


__all__ = [
    "SUPPORTED_MODELS",
    "THRESHOLD",
    "MATCH_MARGIN",
    "face_app",
    "get_insight_app",
    "detect_face",
    "extract_embedding_from_image",
    "extract_all_model_embeddings",
    "embedding_to_str",
    "embeddings_dict_to_str",
    "str_to_embedding",
    "parse_student_embeddings",
    "cosine_similarity",
    "calculate_similarity",
    "recognize_against_students",
    "recognize_face",
    "process_frame_v2",
    "get_models_status",
]
