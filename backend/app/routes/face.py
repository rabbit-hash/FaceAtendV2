"""
Face Recognition & Anti-Spoofing Route — FaceAttend V2
======================================================
GET  /api/face/models    -> List supported FR models, weights availability & CV defaults
POST /api/face/recognize -> Multi-face group capture with:
  1. Optional Zero-DCE++ low-light enhancement (auto | on | off)
  2. Multi-face SCRFD detection + 112x112 5-point alignment
  3. Passive MobileNetV3 face anti-spoofing per detected face
  4. Selectable lightweight FR model (buffalo_s | edgeface_xs | ghostfacenet_v2)
  5. Batch attendance recording + per-stage latency telemetry + optional ExperimentLog
"""

from __future__ import annotations

import base64
import datetime
import json

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..auth import get_current_user, require_dosen
from ..cv.pipeline import (
    SUPPORTED_MODELS,
    get_models_status,
    parse_student_embeddings,
    process_frame_v2,
)
from ..database import get_db
from ..models import Attendance, AttendanceSession, Enrollment, ExperimentLog, Student

router = APIRouter()


def _decode_image(image_data: str) -> np.ndarray | None:
    """Decode base64 data URL into a numpy BGR array."""
    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _is_sqlite(db: Session) -> bool:
    try:
        bind = db.get_bind()
        return "sqlite" in str(bind.url).lower()
    except Exception:
        return True


@router.get("/models")
def list_cv_models(current_user=Depends(get_current_user)):
    """Return supported FaceAttend V2 CV models, weights status, and defaults."""
    return get_models_status()


@router.post("/recognize")
async def recognize_face(
    data: dict,
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """
    FaceAttend V2 Multi-Face Attendance Endpoint.

    Body:
      {
        "image": "<base64 data URL>",
        "session_id": <int>,
        "model_name": "buffalo_s" | "edgeface_xs" | "ghostfacenet_v2",   # optional
        "liveness_enabled": true,                                         # optional
        "liveness_threshold": 0.5,                                        # optional
        "low_light_mode": "auto" | "on" | "off",                          # optional
        "match_threshold": 0.35,                                          # optional
        "trigger_type": "high_five" | "thumbs_up" | "smile" | "manual",   # optional
        "trigger_response_ms": 420.5,                                     # optional
        "lighting_condition": "normal" | "dim",                           # optional
        "lux_value": 240.0,                                               # optional
        "experiment_type": "E2_recognition" | "E3_antispoof",             # optional
        "ground_truth_label": "bona_fide" | "print" | "replay" | "...",   # optional
        "log_experiment": false                                           # optional
      }
    """
    image_data = data.get("image")
    session_id = data.get("session_id")

    if not image_data or not session_id:
        raise HTTPException(status_code=400, detail="image dan session_id wajib diisi")

    model_name = (data.get("model_name") or "").strip().lower() or None
    allowed_model_opts = ("auto", "all", "ensemble", *SUPPORTED_MODELS)
    if model_name and model_name not in allowed_model_opts:
        raise HTTPException(
            status_code=400,
            detail=f"model_name tidak valid. Pilihan: {', '.join(allowed_model_opts)}",
        )

    liveness_enabled = data.get("liveness_enabled")
    if liveness_enabled is not None:
        liveness_enabled = bool(liveness_enabled)
    liveness_threshold = data.get("liveness_threshold")
    if liveness_threshold is not None:
        liveness_threshold = float(liveness_threshold)
    low_light_mode = data.get("low_light_mode")
    match_threshold = data.get("match_threshold")
    if match_threshold is not None:
        match_threshold = float(match_threshold)

    # ── Validasi sesi ─────────────────────────────────────
    session = (
        db.query(AttendanceSession).filter(AttendanceSession.id == session_id).first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Sesi tidak ditemukan")
    if session.status != "open":
        raise HTTPException(status_code=400, detail="Sesi sudah ditutup")

    schedule = session.schedule
    if not schedule or not schedule.course:
        raise HTTPException(status_code=400, detail="Jadwal tidak memiliki mata kuliah")

    course_id = schedule.course_id

    # ── Load mahasiswa enrolled di MK ini ─────────────────
    enrolled_students = (
        db.query(Student)
        .join(Enrollment, Enrollment.student_id == Student.id)
        .filter(Enrollment.course_id == course_id)
        .distinct()
        .all()
    )

    if not enrolled_students:
        return {
            "recognized": False,
            "reason": "no_enrollment",
            "message": "Tidak ada mahasiswa terdaftar di mata kuliah ini",
            "faces": [],
        }

    target_model = model_name or get_models_status()["default_model"]
    is_auto_all = target_model in ("auto", "all", "ensemble")
    students_with_emb = [
        s
        for s in enrolled_students
        if (
            bool(parse_student_embeddings(s))
            if is_auto_all
            else target_model in parse_student_embeddings(s)
        )
    ]
    if not students_with_emb:
        return {
            "recognized": False,
            "reason": "no_face_model",
            "message": (
                "Belum ada data wajah untuk mahasiswa di kelas ini. "
                "Minta admin upload foto wajah terlebih dahulu."
            ),
            "faces": [],
        }

    # ── Decode gambar ─────────────────────────────────────
    frame = _decode_image(image_data)
    if frame is None:
        raise HTTPException(status_code=400, detail="Gagal decode gambar")

    # ── Jalankan pipeline CV V2 di threadpool ─────────────
    pipeline_out = await run_in_threadpool(
        process_frame_v2,
        frame,
        students_with_emb,
        model_name=target_model,
        liveness_enabled=liveness_enabled,
        liveness_threshold=liveness_threshold,
        low_light_mode=low_light_mode,
        match_threshold=match_threshold,
        max_faces=10,
    )

    faces_raw = pipeline_out.get("faces") or []
    telemetry = pipeline_out.get("telemetry") or {}
    low_light = pipeline_out.get("low_light") or {}
    summary = pipeline_out.get("summary") or {}
    frame_size = pipeline_out.get("frame_size") or [int(frame.shape[1]), int(frame.shape[0])]

    # Map student_id -> Student ORM object
    student_by_id = {s.id: s for s in enrolled_students}

    # Re-check session status (use row lock on PostgreSQL, normal query on SQLite)
    lock_sql = (
        "SELECT id, status FROM attendance_sessions WHERE id = :sid"
        if _is_sqlite(db)
        else "SELECT id, status FROM attendance_sessions WHERE id = :sid FOR UPDATE"
    )
    locked_session = db.execute(text(lock_sql), {"sid": session_id}).fetchone()
    if not locked_session or locked_session.status != "open":
        raise HTTPException(status_code=400, detail="Sesi sudah ditutup")

    now = datetime.datetime.now()
    attendance_status = "hadir"
    if schedule.start_time:
        late_threshold = datetime.datetime.combine(
            datetime.date.today(), schedule.start_time
        ) + datetime.timedelta(minutes=15)
        if now > late_threshold:
            attendance_status = "terlambat"

    # ── Record attendance for every live, recognized face ──
    enriched_faces = []
    recorded_students = []
    already_absent_students = []
    spoof_count = 0

    for f in faces_raw:
        item = dict(f)
        if not f["is_live"]:
            spoof_count += 1
            item.update(
                {
                    "name": None,
                    "nim": None,
                    "already_absent": False,
                    "status": "spoof_rejected",
                    "message": "Terdeteksi serangan spoofing (foto/layar)",
                }
            )
            enriched_faces.append(item)
            continue

        sid = f.get("student_id")
        if not f["recognized"] or not sid or sid not in student_by_id:
            item.update(
                {
                    "name": None,
                    "nim": None,
                    "already_absent": False,
                    "status": "unknown",
                    "message": "Wajah tidak dikenali",
                }
            )
            enriched_faces.append(item)
            continue

        student = student_by_id[sid]
        existing_att = (
            db.query(Attendance)
            .filter(
                Attendance.student_id == student.id,
                Attendance.session_id == session_id,
            )
            .first()
        )
        if existing_att:
            item.update(
                {
                    "name": student.name,
                    "nim": student.nim,
                    "already_absent": True,
                    "status": "sudah_absen",
                    "message": f"{student.name} sudah terekam di sesi ini",
                }
            )
            already_absent_students.append(item)
            enriched_faces.append(item)
            continue

        att = Attendance(
            student_id=student.id,
            schedule_id=schedule.id,
            session_id=session_id,
            check_in_time=now,
            status=attendance_status,
            model_used=f.get("winning_model") or target_model,
            confidence_score=float(f.get("score") or 0.0),
            liveness_score=float(f.get("liveness_score") or 1.0),
            low_light_enhanced=bool(low_light.get("enhanced", False)),
        )
        try:
            db.add(att)
            db.commit()
            item.update(
                {
                    "name": student.name,
                    "nim": student.nim,
                    "already_absent": False,
                    "status": attendance_status,
                    "message": f"{student.name} — {attendance_status}",
                }
            )
            recorded_students.append(item)
        except IntegrityError:
            db.rollback()
            item.update(
                {
                    "name": student.name,
                    "nim": student.nim,
                    "already_absent": True,
                    "status": "sudah_absen",
                    "message": f"{student.name} sudah terekam di sesi ini",
                }
            )
            already_absent_students.append(item)

        enriched_faces.append(item)

    # ── Optional Experiment Telemetry Logging (E1 / E2 / E3) ────
    # Only E2_recognition expands into 3 paired rows (1 per FR model: Buffalo_S,
    # EdgeFace-XS, GhostFaceNetV2). E1_trigger and E3_antispoof log strictly 1 row/trial.
    if data.get("log_experiment") or data.get("experiment_type"):
        exp_type = data.get("experiment_type") or "E2_recognition"
        primary_face = enriched_faces[0] if enriched_faces else {}
        per_model_ms = telemetry.get("per_model_ms") or {}
        evaluated_models = pipeline_out.get("models_evaluated") or [target_model]
        expand_per_model = is_auto_all and exp_type == "E2_recognition" and bool(evaluated_models)
        models_to_log = evaluated_models if expand_per_model else [target_model]
        base_overhead_ms = (
            float(telemetry.get("enhance_ms") or 0.0)
            + float(telemetry.get("detect_ms") or 0.0)
            + float(telemetry.get("liveness_ms") or 0.0)
        )

        default_false_trigger = (
            data.get("is_false_trigger")
            if data.get("is_false_trigger") is not None
            else (False if exp_type == "E1_trigger" else None)
        )

        for m_key in models_to_log:
            m_rec_ms = (
                float(per_model_ms.get(m_key, 0.0))
                if expand_per_model and m_key in per_model_ms
                else float(telemetry.get("recognition_ms") or 0.0)
            )
            m_total_ms = round(base_overhead_ms + m_rec_ms, 2) if expand_per_model else telemetry.get("total_backend_ms")
            m_primary = (primary_face.get("per_model") or {}).get(m_key, {}) if expand_per_model else {}
            m_rec_names = []
            if expand_per_model:
                for ef in enriched_faces:
                    pm = (ef.get("per_model") or {}).get(m_key)
                    if pm and pm.get("recognized") and pm.get("student_id") in student_by_id:
                        m_rec_names.append(student_by_id[pm["student_id"]].name)
            else:
                m_rec_names = [f["name"] for f in enriched_faces if f.get("name")]

            exp_log = ExperimentLog(
                experiment_type=exp_type,
                session_id=session_id,
                group_id=data.get("group_id"),
                participant_id=data.get("participant_id"),
                trial_no=data.get("trial_no"),
                attack_type=data.get("attack_type"),
                is_non_trigger=bool(data.get("is_non_trigger", False)),
                trigger_type=data.get("trigger_type") or "high_five",
                lighting_condition=data.get("lighting_condition")
                or ("dim" if low_light.get("is_dim") else "normal"),
                lux_value=data.get("lux_value"),
                model_name=m_key,
                zero_dce_enabled=bool(low_light.get("enhanced", False)),
                liveness_enabled=bool(
                    liveness_enabled
                    if liveness_enabled is not None
                    else get_models_status()["liveness_enabled"]
                ),
                trigger_response_ms=data.get("trigger_response_ms"),
                is_false_trigger=default_false_trigger,
                enhance_ms=telemetry.get("enhance_ms"),
                detect_ms=telemetry.get("detect_ms"),
                liveness_ms=telemetry.get("liveness_ms"),
                recognition_ms=round(m_rec_ms, 2),
                total_backend_ms=m_total_ms,
                faces_detected=summary.get("faces_detected", 0),
                faces_live=summary.get("faces_live", 0),
                faces_spoof=summary.get("faces_spoof", 0),
                faces_recognized=len(m_rec_names) if expand_per_model else summary.get("faces_recognized", 0),
                liveness_score=primary_face.get("liveness_score"),
                mn3_score=primary_face.get("mn3_score"),
                minifas_score=primary_face.get("minifas_score"),
                is_live_pred=primary_face.get("is_live"),
                recognition_score=m_primary.get("score", primary_face.get("score")),
                predicted_label=", ".join(m_rec_names) or None,
                ground_truth_label=data.get("ground_truth_label"),
                mean_luma=telemetry.get("mean_luma"),
                sharpness_score=telemetry.get("sharpness_score"),
                metadata_json=json.dumps(
                    {"faces": enriched_faces, "low_light": low_light}, ensure_ascii=False
                ),
            )
            db.add(exp_log)
        db.commit()

    # ── Build backward-compatible top-level summary fields ─
    if not enriched_faces:
        return {
            "recognized": False,
            "spoof_detected": False,
            "name": None,
            "nim": None,
            "score": 0.0,
            "message": "Tidak ada wajah terdeteksi di frame kamera.",
            "model_used": target_model,
            "frame_size": frame_size,
            "faces": [],
            "recorded": [],
            "summary": summary,
            "low_light": low_light,
            "telemetry": telemetry,
        }

    if recorded_students:
        first = recorded_students[0]
        names_str = ", ".join(r["name"] for r in recorded_students)
        msg = (
            f"{names_str} — {attendance_status.capitalize()}"
            if len(recorded_students) == 1
            else f"{len(recorded_students)} mahasiswa terekam: {names_str}"
        )
        if spoof_count > 0:
            msg += f" ({spoof_count} spoofing ditolak)"
        return {
            "recognized": True,
            "already_absent": False,
            "spoof_detected": spoof_count > 0,
            "name": first["name"],
            "nim": first["nim"],
            "status": first["status"],
            "score": first["score"],
            "liveness_score": first["liveness_score"],
            "message": msg,
            "model_used": target_model,
            "frame_size": frame_size,
            "faces": enriched_faces,
            "recorded": recorded_students,
            "already_absent_list": already_absent_students,
            "summary": summary,
            "low_light": low_light,
            "telemetry": telemetry,
        }

    if already_absent_students:
        first = already_absent_students[0]
        names_str = ", ".join(r["name"] for r in already_absent_students)
        return {
            "recognized": True,
            "already_absent": True,
            "spoof_detected": spoof_count > 0,
            "name": first["name"],
            "nim": first["nim"],
            "status": "sudah_absen",
            "score": first["score"],
            "liveness_score": first["liveness_score"],
            "message": f"{names_str} sudah terekam di sesi ini",
            "model_used": target_model,
            "frame_size": frame_size,
            "faces": enriched_faces,
            "recorded": [],
            "already_absent_list": already_absent_students,
            "summary": summary,
            "low_light": low_light,
            "telemetry": telemetry,
        }

    if spoof_count == len(enriched_faces):
        first = enriched_faces[0]
        return {
            "recognized": False,
            "spoof_detected": True,
            "reason": "spoof_detected",
            "name": None,
            "nim": None,
            "score": 0.0,
            "liveness_score": first["liveness_score"],
            "message": (
                f"Serangan spoofing terdeteksi! (liveness={first['liveness_score']:.2f}). "
                "Gunakan wajah asli, bukan foto atau layar."
            ),
            "model_used": target_model,
            "frame_size": frame_size,
            "faces": enriched_faces,
            "recorded": [],
            "summary": summary,
            "low_light": low_light,
            "telemetry": telemetry,
        }

    best_face = max(enriched_faces, key=lambda x: x.get("score", 0.0))
    return {
        "recognized": False,
        "spoof_detected": spoof_count > 0,
        "name": None,
        "nim": None,
        "score": best_face.get("score", 0.0),
        "liveness_score": best_face.get("liveness_score", 0.0),
        "message": "Wajah tidak dikenali. Pastikan pencahayaan cukup dan wajah terlihat jelas.",
        "model_used": target_model,
        "faces": enriched_faces,
        "recorded": [],
        "summary": summary,
        "low_light": low_light,
        "telemetry": telemetry,
    }
