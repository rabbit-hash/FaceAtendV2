"""
FaceAttend V2 — End-to-End Multi-Face Computer Vision Pipeline
==============================================================
Pipeline order (Proposal Kelompok 12, Fig. 2):
  1. Image decoding & sharpness scoring
  2. Low-Light Check + Zero-DCE++ (auto | on | off)
  3. Multi-Face Detection & 112x112 5-point Alignment (SCRFD)
  4. Passive Face Anti-Spoofing per face (MobileNetV3-Small)
  5. Lightweight Face Embedding extraction per live face (Buffalo_S | EdgeFace-XS | GhostFaceNetV2)
  6. Cosine Similarity Matching (greedy 1-to-1 assignment across group faces)
  7. Detailed per-stage latency telemetry (ms)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .anti_spoofing import predict_liveness
from .low_light import apply_low_light_stage, compute_mean_luma, enhance_with_zero_dce_pp
from .recognizers import (
    SUPPORTED_MODELS,
    _align_face_112,
    detect_and_align_faces,
    extract_embedding_for_model,
    get_weights_availability,
)


def decode_bgr_image(image_input: Any) -> Optional[np.ndarray]:
    """Decode bytes, file path, or numpy ndarray into a BGR numpy array."""
    if isinstance(image_input, np.ndarray):
        return image_input
    if isinstance(image_input, (bytes, bytearray)):
        arr = np.frombuffer(image_input, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if isinstance(image_input, str):
        return cv2.imread(image_input)
    return None


def compute_sharpness(bgr_image: np.ndarray) -> float:
    """Compute Laplacian variance as a sharpness metric (used for sharpest-of-3 selection)."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


def parse_student_embeddings(student) -> Dict[str, List[float]]:
    """
    Read multi-model embeddings dict from a Student ORM object, with backward
    compatibility for V1's single `face_embedding` column (treated as `buffalo_s`).
    """
    result: Dict[str, List[float]] = {}
    multi_raw = getattr(student, "face_embeddings", None)
    if multi_raw:
        try:
            parsed = json.loads(multi_raw) if isinstance(multi_raw, str) else multi_raw
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if isinstance(v, list) and len(v) > 0:
                        result[k] = v
        except Exception:
            pass

    legacy_raw = getattr(student, "face_embedding", None)
    if "buffalo_s" not in result and legacy_raw:
        try:
            parsed_legacy = json.loads(legacy_raw) if isinstance(legacy_raw, str) else legacy_raw
            if isinstance(parsed_legacy, list) and len(parsed_legacy) > 0:
                result["buffalo_s"] = parsed_legacy
        except Exception:
            pass
    return result


def extract_all_model_embeddings(
    image_input: Any,
    models: Sequence[str] = SUPPORTED_MODELS,
) -> Optional[Dict[str, List[float]]]:
    """
    Single-shot enrolment helper: given 1 frontal photo, detect the primary face,
    align it to 112x112, and extract embeddings for all requested models.
    """
    img = decode_bgr_image(image_input)
    if img is None:
        return None

    faces, _ = detect_and_align_faces(img, max_faces=1)
    if not faces:
        return None

    primary = faces[0]
    embeddings: Dict[str, List[float]] = {}
    for m in models:
        try:
            emb, _ = extract_embedding_for_model(
                primary.aligned_112,
                model_name=m,
                cached_buffalo_emb=primary.buffalo_embedding if m == "buffalo_s" else None,
            )
            embeddings[m] = emb
        except Exception as exc:
            print(f"[Enrolment] Failed extracting embedding for model '{m}': {exc}")

    return embeddings if embeddings else None


def get_models_status() -> dict:
    return {
        "supported_models": ["auto", *SUPPORTED_MODELS],
        "ensemble_models": list(SUPPORTED_MODELS),
        "default_model": os.getenv("DEFAULT_FR_MODEL", "auto"),
        "default_threshold": float(os.getenv("FACE_MATCH_THRESHOLD", "0.35")),
        "default_margin": float(os.getenv("FACE_MATCH_MARGIN", "0.03")),
        "liveness_enabled": os.getenv("LIVENESS_ENABLED", "true").lower() == "true",
        "liveness_threshold": float(os.getenv("LIVENESS_THRESHOLD", "0.50")),
        "low_light_mode": os.getenv("LOW_LIGHT_MODE", "auto"),
        "models": get_weights_availability(),
    }


def _match_single_model_candidates(
    emb: List[float],
    candidates: List[Tuple[int, List[float]]],
    thr: float,
    margin: float,
) -> dict:
    if not candidates:
        return {"student_id": None, "score": 0.0, "recognized": False, "gap": 0.0}
    scored = [(sid, cosine_similarity(emb, ref_emb)) for sid, ref_emb in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    best_sid, best_sc = scored[0]
    second_sc = scored[1][1] if len(scored) > 1 else 0.0
    gap = best_sc - second_sc
    ok = best_sc >= thr and gap >= margin
    return {
        "student_id": best_sid if ok else None,
        "best_candidate_id": best_sid,
        "score": round(float(best_sc), 4),
        "gap": round(float(gap), 4),
        "recognized": ok,
    }


def process_frame_v2(
    image_input: Any,
    students: Sequence[Any],
    model_name: Optional[str] = None,
    liveness_enabled: Optional[bool] = None,
    liveness_threshold: Optional[float] = None,
    low_light_mode: Optional[str] = None,
    match_threshold: Optional[float] = None,
    match_margin: Optional[float] = None,
    max_faces: int = 10,
) -> dict:
    """
    Run the complete FaceAttend V2 pipeline on a frame (supports 1 to N faces in group capture).
    When `model_name` is "auto" (or "all"), runs ALL 3 lightweight models
    (buffalo_s, edgeface_xs, ghostfacenet_v2) automatically and combines them via
    consensus + confidence ensemble while reporting per-model latency and scores.
    """
    t_total = time.perf_counter()
    img = decode_bgr_image(image_input)
    if img is None:
        return {
            "error": "invalid_image",
            "faces": [],
            "telemetry": {"total_backend_ms": 0.0},
        }

    req_model = (model_name or os.getenv("DEFAULT_FR_MODEL", "auto")).lower().strip()
    run_all = req_model in ("auto", "all", "ensemble")
    active_models: Tuple[str, ...] = (
        SUPPORTED_MODELS
        if run_all
        else (req_model if req_model in SUPPORTED_MODELS else ("buffalo_s",))
    )
    reported_model = "auto" if run_all else active_models[0]

    use_liveness = (
        liveness_enabled
        if liveness_enabled is not None
        else os.getenv("LIVENESS_ENABLED", "true").lower() == "true"
    )
    ll_mode = low_light_mode or os.getenv("LOW_LIGHT_MODE", "auto")
    thr = (
        match_threshold
        if match_threshold is not None
        else float(os.getenv("FACE_MATCH_THRESHOLD", "0.35"))
    )
    margin = (
        match_margin
        if match_margin is not None
        else float(os.getenv("FACE_MATCH_MARGIN", "0.03"))
    )

    sharpness = round(compute_sharpness(img), 2)

    # 1. Low-Light Check + Zero-DCE++ (global frame check)
    proc_img, ll_info = apply_low_light_stage(img, mode=ll_mode)

    # 2. Multi-Face Detection & 112x112 Alignment
    detected_faces, detect_ms = detect_and_align_faces(proc_img, max_faces=max_faces)

    # 2b. Backlight-Aware Auto Enhancement: if global frame looks bright (e.g., window behind head)
    #     but detected faces themselves are dark (face_luma < 95), run Zero-DCE++ in auto mode.
    if (ll_mode or "auto").lower().strip() == "auto" and not ll_info.get("enhanced") and detected_faces:
        h_img, w_img = proc_img.shape[:2]
        face_lumas = []
        for df in detected_faces:
            fx1 = max(0, int(df.bbox[0]))
            fy1 = max(0, int(df.bbox[1]))
            fx2 = min(w_img, int(df.bbox[2]))
            fy2 = min(h_img, int(df.bbox[3]))
            if fx2 > fx1 and fy2 > fy1:
                face_lumas.append(compute_mean_luma(proc_img[fy1:fy2, fx1:fx2]))
        if face_lumas:
            avg_face_luma = float(np.mean(face_lumas))
            ll_info["face_luma_before"] = round(avg_face_luma, 2)
            face_luma_thr = float(os.getenv("BACKLIGHT_FACE_LUMA_THRESHOLD", "95.0"))
            if avg_face_luma < face_luma_thr:
                t_bl = time.perf_counter()
                try:
                    proc_img = enhance_with_zero_dce_pp(proc_img)
                    bl_ms = (time.perf_counter() - t_bl) * 1000.0
                    ll_info["enhanced"] = True
                    ll_info["backlight_triggered"] = True
                    ll_info["enhance_ms"] = round(float(ll_info.get("enhance_ms", 0.0)) + bl_ms, 2)
                    ll_info["mean_luma_after"] = round(compute_mean_luma(proc_img), 2)
                    # Re-crop aligned 112x112 faces from enhanced image
                    for df in detected_faces:
                        df.aligned_112 = _align_face_112(proc_img, df.bbox, df.kps)
                except Exception as exc:
                    print(f"[Zero-DCE++] Backlight enhancement fallback: {exc}")

    # Build gallery candidates per active model
    candidates_by_model: Dict[str, List[Tuple[int, List[float]]]] = {m: [] for m in active_models}
    for s in students:
        embs = parse_student_embeddings(s)
        for m in active_models:
            if m in embs:
                candidates_by_model[m].append((s.id, embs[m]))

    models_with_candidates = [m for m in active_models if candidates_by_model[m]]

    total_liveness_ms = 0.0
    per_model_ms: Dict[str, float] = {m: 0.0 for m in active_models}
    face_results: List[dict] = []
    # Proposals for greedy 1-to-1 assignment: (sort_key, face_idx, student_id, final_score, winning_model)
    all_proposals: List[Tuple[Tuple[int, float], int, int, float, str]] = []

    # 3. Anti-Spoofing + Automatic Multi-Model Embedding & Consensus Matching per face
    for idx, df in enumerate(detected_faces):
        if use_liveness:
            fas = predict_liveness(proc_img, df.bbox, threshold=liveness_threshold)
            total_liveness_ms += fas["liveness_ms"]
        else:
            fas = {
                "is_live": True,
                "liveness_score": 1.0,
                "spoof_score": 0.0,
                "threshold": liveness_threshold or float(os.getenv("LIVENESS_THRESHOLD", "0.50")),
                "liveness_ms": 0.0,
            }

        entry = {
            "face_index": idx,
            "bbox": [round(v, 1) for v in df.bbox],
            "det_score": round(df.det_score, 4),
            "is_live": fas["is_live"],
            "liveness_score": fas["liveness_score"],
            "spoof_score": fas["spoof_score"],
            "mn3_score": fas.get("mn3_score"),
            "minifas_score": fas.get("minifas_score"),
            "student_id": None,
            "score": 0.0,
            "recognized": False,
            "winning_model": None,
            "per_model": {},
            "rejected_reason": None if fas["is_live"] else "spoof_detected",
        }
        face_results.append(entry)

        if not fas["is_live"] or not models_with_candidates:
            continue

        # Run every available model on this live aligned face
        votes: Dict[int, List[Tuple[str, float]]] = {}
        best_raw_score = 0.0
        for m in models_with_candidates:
            try:
                emb, rec_ms = extract_embedding_for_model(
                    df.aligned_112,
                    model_name=m,
                    cached_buffalo_emb=df.buffalo_embedding if m == "buffalo_s" else None,
                )
                per_model_ms[m] += rec_ms
                match = _match_single_model_candidates(emb, candidates_by_model[m], thr, margin)
                entry["per_model"][m] = {
                    "student_id": match["student_id"],
                    "score": match["score"],
                    "recognized": match["recognized"],
                    "latency_ms": rec_ms,
                }
                if match["score"] > best_raw_score:
                    best_raw_score = match["score"]
                if match["recognized"] and match["student_id"] is not None:
                    votes.setdefault(match["student_id"], []).append((m, match["score"]))
            except Exception as exc:
                print(f"[Pipeline] Model '{m}' failed on face #{idx}: {exc}")

        entry["score"] = round(best_raw_score, 4)

        if votes:
            # Ensemble consensus: prioritize highest vote count across models, then highest mean score
            ranked = sorted(
                votes.items(),
                key=lambda kv: (len(kv[1]), sum(sc for _, sc in kv[1]) / len(kv[1])),
                reverse=True,
            )
            win_sid, win_list = ranked[0]
            vote_count = len(win_list)
            mean_score = sum(sc for _, sc in win_list) / vote_count
            best_m = max(win_list, key=lambda x: x[1])[0]
            win_label = (
                f"ensemble({vote_count}/{len(models_with_candidates)}:{best_m})"
                if run_all
                else best_m
            )
            all_proposals.append(((vote_count, mean_score), idx, win_sid, mean_score, win_label))

    # 4. Greedy 1-to-1 assignment across group faces
    all_proposals.sort(key=lambda x: x[0], reverse=True)
    claimed_students = set()
    for _key, face_idx, win_sid, mean_score, win_label in all_proposals:
        if win_sid in claimed_students:
            continue
        claimed_students.add(win_sid)
        face_results[face_idx]["student_id"] = win_sid
        face_results[face_idx]["recognized"] = True
        face_results[face_idx]["score"] = round(float(mean_score), 4)
        face_results[face_idx]["winning_model"] = win_label

    total_rec_ms = sum(per_model_ms.values())
    total_ms = (time.perf_counter() - t_total) * 1000.0
    faces_live = sum(1 for f in face_results if f["is_live"])
    faces_spoof = sum(1 for f in face_results if not f["is_live"])
    faces_rec = sum(1 for f in face_results if f["recognized"])

    img_h, img_w = img.shape[:2]
    return {
        "model_used": reported_model,
        "models_evaluated": list(models_with_candidates),
        "frame_size": [int(img_w), int(img_h)],
        "faces": face_results,
        "summary": {
            "faces_detected": len(face_results),
            "faces_live": faces_live,
            "faces_spoof": faces_spoof,
            "faces_recognized": faces_rec,
            "candidates_available": max((len(v) for v in candidates_by_model.values()), default=0),
        },
        "low_light": ll_info,
        "telemetry": {
            "sharpness_score": sharpness,
            "mean_luma": ll_info["mean_luma_before"],
            "enhance_ms": ll_info["enhance_ms"],
            "detect_ms": detect_ms,
            "liveness_ms": round(total_liveness_ms, 2),
            "recognition_ms": round(total_rec_ms, 2),
            "per_model_ms": {m: round(v, 2) for m, v in per_model_ms.items()},
            "total_backend_ms": round(total_ms, 2),
        },
    }
