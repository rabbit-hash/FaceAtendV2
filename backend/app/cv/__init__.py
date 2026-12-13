"""
FaceAttend V2 — Computer Vision Layer
=====================================
Modular CV pipeline matching Figure 2 of Proposal Kelompok 12:
  1. Low-Light Check + Zero-DCE++ enhancement (low_light.py)
  2. Multi-Face Detection & 112x112 Alignment (recognizers.py)
  3. Passive Face Anti-Spoofing via MobileNetV3 (anti_spoofing.py)
  4. Lightweight Face Embedding Models: Buffalo_S, EdgeFace-XS, GhostFaceNetV2 (recognizers.py)
  5. End-to-End Multi-Face Pipeline + Latency Telemetry (pipeline.py)
"""

from .pipeline import (
    SUPPORTED_MODELS,
    compute_sharpness,
    extract_all_model_embeddings,
    get_models_status,
    process_frame_v2,
)

__all__ = [
    "SUPPORTED_MODELS",
    "compute_sharpness",
    "extract_all_model_embeddings",
    "get_models_status",
    "process_frame_v2",
]
