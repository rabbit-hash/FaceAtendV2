"""
Experiment Telemetry & Export Route — FaceAttend V2 (Workplan Fase 1)
=====================================================================
Supports structured logging & separate CSV/JSON exports matching Workplan
Deliverables for E1, E2, E3 & Lux Meter:
  POST   /api/experiments/log                      -> Log E1, E2, E3, or lux_log trial
  GET    /api/experiments/logs                     -> Query experiment logs with filters
  GET    /api/experiments/summary                  -> Live summary stats (Rtime, FTR, Linf, APCER/BPCER/ACER)
  GET    /api/experiments/export/e1_triggers.csv   -> Workplan E1 CSV schema
  GET    /api/experiments/export/e2_recognition.csv -> Workplan E2 CSV schema
  GET    /api/experiments/export/e3_antispoofing.csv -> Workplan E3 CSV schema
  GET    /api/experiments/export/lux_log.csv       -> Workplan Lux meter CSV schema
  GET    /api/experiments/export.csv               -> Combined CSV (backward compatibility)
  GET    /api/experiments/export.json              -> Full structured JSON log
  DELETE /api/experiments/logs                     -> Clear logs (admin/dosen)
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from ..auth import require_dosen
from ..database import get_db
from ..models import ExperimentLog

router = APIRouter()

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_EXPORTS_DIR = _PROJECT_ROOT / "exports"

_ALL_FIELDS = [
    "id",
    "created_at",
    "experiment_type",
    "session_id",
    "group_id",
    "participant_id",
    "trial_no",
    "attack_type",
    "is_non_trigger",
    "trigger_type",
    "lighting_condition",
    "lux_value",
    "model_name",
    "zero_dce_enabled",
    "liveness_enabled",
    "trigger_response_ms",
    "is_false_trigger",
    "enhance_ms",
    "detect_ms",
    "liveness_ms",
    "recognition_ms",
    "total_backend_ms",
    "faces_detected",
    "faces_live",
    "faces_spoof",
    "faces_recognized",
    "liveness_score",
    "mn3_score",
    "minifas_score",
    "is_live_pred",
    "recognition_score",
    "predicted_label",
    "ground_truth_label",
    "mean_luma",
    "sharpness_score",
]

_E1_FIELDS = [
    "id",
    "created_at",
    "session_id",
    "group_id",
    "participant_id",
    "trial_no",
    "trigger_type",
    "lighting_condition",
    "lux_value",
    "is_non_trigger",
    "trigger_response_ms",
    "is_false_trigger",
]

_E2_FIELDS = [
    "id",
    "created_at",
    "session_id",
    "group_id",
    "participant_id",
    "trial_no",
    "lighting_condition",
    "lux_value",
    "model_name",
    "zero_dce_enabled",
    "enhance_ms",
    "detect_ms",
    "liveness_ms",
    "recognition_ms",
    "total_backend_ms",
    "faces_detected",
    "faces_live",
    "faces_recognized",
    "recognition_score",
    "predicted_label",
    "ground_truth_label",
    "mean_luma",
    "sharpness_score",
]

_E3_FIELDS = [
    "id",
    "created_at",
    "session_id",
    "group_id",
    "participant_id",
    "trial_no",
    "lighting_condition",
    "lux_value",
    "attack_type",
    "ground_truth_label",
    "zero_dce_enabled",
    "liveness_ms",
    "liveness_score",
    "mn3_score",
    "minifas_score",
    "is_live_pred",
    "mean_luma",
    "sharpness_score",
]

_LUX_FIELDS = [
    "id",
    "created_at",
    "session_id",
    "group_id",
    "lighting_condition",
    "lux_value",
    "mean_luma",
    "experiment_type",
]


def _serialize_row(r: ExperimentLog, fields: List[str]) -> dict:
    return {
        f: (
            r.created_at.isoformat()
            if f == "created_at" and r.created_at
            else getattr(r, f, None)
        )
        for f in fields
    }


def _csv_response(rows: List[ExperimentLog], fields: List[str], filename: str) -> StreamingResponse:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in rows:
        writer.writerow(_serialize_row(r, fields))
    csv_text = buf.getvalue()

    # Also persist a local copy inside workspace/exports/ for quick access
    try:
        _EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (_EXPORTS_DIR / filename).write_text(csv_text, encoding="utf-8")
    except Exception:
        pass

    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


def _apply_export_filters(
    q,
    trial_no: Optional[int] = None,
    group_id: Optional[str] = None,
    trigger_type: Optional[str] = None,
    lighting_condition: Optional[str] = None,
    attack_type: Optional[str] = None,
    zero_dce_enabled: Optional[bool] = None,
):
    if trial_no is not None:
        q = q.filter(ExperimentLog.trial_no == trial_no)
    if group_id:
        q = q.filter(ExperimentLog.group_id == group_id)
    if trigger_type:
        q = q.filter(ExperimentLog.trigger_type == trigger_type)
    if lighting_condition:
        q = q.filter(ExperimentLog.lighting_condition == lighting_condition)
    if attack_type:
        q = q.filter(ExperimentLog.attack_type == attack_type)
    if zero_dce_enabled is not None:
        q = q.filter(ExperimentLog.zero_dce_enabled == zero_dce_enabled)
    return q


def _build_export_filename(
    base: str,
    ext: str,
    trial_no: Optional[int] = None,
    group_id: Optional[str] = None,
    trigger_type: Optional[str] = None,
    lighting_condition: Optional[str] = None,
    attack_type: Optional[str] = None,
    zero_dce_enabled: Optional[bool] = None,
) -> str:
    parts = []
    if base:
        parts.append(base)
    if group_id:
        parts.append(group_id)
    if trial_no is not None:
        parts.append(f"trials{trial_no}")
    if trigger_type:
        parts.append(trigger_type)
    if attack_type:
        parts.append(attack_type)
    if lighting_condition:
        parts.append(lighting_condition)
    if zero_dce_enabled is not None:
        parts.append("dce_on" if zero_dce_enabled else "dce_off")
    if parts:
        return f"{'_'.join(parts)}.{ext}"
    return f"faceattend_v2_experiments.{ext}"


@router.post("/log")
def create_experiment_log(
    data: dict,
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Record a trigger (E1), recognition (E2), anti-spoof (E3), or lux meter log."""
    log = ExperimentLog(
        experiment_type=data.get("experiment_type") or "E1_trigger",
        session_id=data.get("session_id"),
        group_id=data.get("group_id"),
        participant_id=data.get("participant_id"),
        trial_no=data.get("trial_no"),
        attack_type=data.get("attack_type"),
        is_non_trigger=bool(data.get("is_non_trigger", False)),
        trigger_type=data.get("trigger_type"),
        lighting_condition=data.get("lighting_condition"),
        lux_value=data.get("lux_value"),
        model_name=data.get("model_name"),
        zero_dce_enabled=bool(data.get("zero_dce_enabled", False)),
        liveness_enabled=bool(data.get("liveness_enabled", True)),
        trigger_response_ms=data.get("trigger_response_ms"),
        is_false_trigger=data.get("is_false_trigger"),
        enhance_ms=data.get("enhance_ms"),
        detect_ms=data.get("detect_ms"),
        liveness_ms=data.get("liveness_ms"),
        recognition_ms=data.get("recognition_ms"),
        total_backend_ms=data.get("total_backend_ms"),
        faces_detected=int(data.get("faces_detected") or 0),
        faces_live=int(data.get("faces_live") or 0),
        faces_spoof=int(data.get("faces_spoof") or 0),
        faces_recognized=int(data.get("faces_recognized") or 0),
        liveness_score=data.get("liveness_score"),
        mn3_score=data.get("mn3_score"),
        minifas_score=data.get("minifas_score"),
        is_live_pred=data.get("is_live_pred"),
        recognition_score=data.get("recognition_score"),
        predicted_label=data.get("predicted_label"),
        ground_truth_label=data.get("ground_truth_label"),
        mean_luma=data.get("mean_luma"),
        sharpness_score=data.get("sharpness_score"),
        metadata_json=(
            json.dumps(data.get("metadata"), ensure_ascii=False)
            if data.get("metadata") is not None
            else None
        ),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return {"id": log.id, "message": "Experiment trial logged"}


@router.get("/logs")
def list_experiment_logs(
    experiment_type: Optional[str] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    participant_id: Optional[str] = Query(default=None),
    lighting_condition: Optional[str] = Query(default=None),
    model_name: Optional[str] = Query(default=None),
    trigger_type: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=5000),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    q = db.query(ExperimentLog)
    if experiment_type:
        q = q.filter(ExperimentLog.experiment_type == experiment_type)
    if group_id:
        q = q.filter(ExperimentLog.group_id == group_id)
    if participant_id:
        q = q.filter(ExperimentLog.participant_id == participant_id)
    if lighting_condition:
        q = q.filter(ExperimentLog.lighting_condition == lighting_condition)
    if model_name:
        q = q.filter(ExperimentLog.model_name == model_name)
    if trigger_type:
        q = q.filter(ExperimentLog.trigger_type == trigger_type)

    rows = q.order_by(ExperimentLog.id.desc()).limit(limit).all()
    return [_serialize_row(r, _ALL_FIELDS) for r in rows]


@router.get("/summary")
def experiment_summary(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Aggregate live metrics for RQ1 (Trigger), RQ2/RQ3 (FR + Low-Light), RQ4 (FAS)."""
    rows = db.query(ExperimentLog).all()

    e1_by_trigger = defaultdict(list)
    for r in rows:
        if r.experiment_type == "E1_trigger" and r.trigger_type:
            e1_by_trigger[r.trigger_type].append(r)

    trigger_summary = {}
    for trig, items in e1_by_trigger.items():
        rtimes = [i.trigger_response_ms for i in items if i.trigger_response_ms is not None and not i.is_non_trigger]
        ftr_flags = [i.is_false_trigger for i in items if i.is_false_trigger is not None]
        trigger_summary[trig] = {
            "trials": len(items),
            "mean_response_ms": round(mean(rtimes), 2) if rtimes else None,
            "sd_response_ms": round(stdev(rtimes), 2) if len(rtimes) > 1 else 0.0,
            "false_trigger_rate": (
                round(sum(1 for f in ftr_flags if f) / len(ftr_flags), 4)
                if ftr_flags
                else None
            ),
        }

    e2_groups = defaultdict(list)
    for r in rows:
        if r.model_name and r.total_backend_ms is not None:
            key = f"{r.model_name}|{r.lighting_condition or 'unknown'}|dce_{int(bool(r.zero_dce_enabled))}"
            e2_groups[key].append(r)

    model_summary = {}
    for key, items in e2_groups.items():
        latencies = [i.total_backend_ms for i in items if i.total_backend_ms is not None]
        rec_ms = [i.recognition_ms for i in items if i.recognition_ms is not None]
        scores = [i.recognition_score for i in items if i.recognition_score is not None]
        model_summary[key] = {
            "trials": len(items),
            "mean_total_ms": round(mean(latencies), 2) if latencies else None,
            "sd_total_ms": round(stdev(latencies), 2) if len(latencies) > 1 else 0.0,
            "mean_recognition_ms": round(mean(rec_ms), 2) if rec_ms else None,
            "mean_similarity": round(mean(scores), 4) if scores else None,
            "total_faces_detected": sum(i.faces_detected or 0 for i in items),
            "total_faces_recognized": sum(i.faces_recognized or 0 for i in items),
        }

    fas_by_light = defaultdict(
        lambda: {
            "attack_total": 0,
            "attack_accepted": 0,
            "print_total": 0,
            "print_accepted": 0,
            "replay_total": 0,
            "replay_accepted": 0,
            "bona_total": 0,
            "bona_rejected": 0,
        }
    )
    for r in rows:
        gt = (r.attack_type or r.ground_truth_label or "").lower().strip()
        if gt in ("bona_fide", "live", "real", "print", "replay", "attack", "spoof") and r.is_live_pred is not None:
            bucket = fas_by_light[r.lighting_condition or "unknown"]
            if gt in ("bona_fide", "live", "real"):
                bucket["bona_total"] += 1
                if not r.is_live_pred:
                    bucket["bona_rejected"] += 1
            else:
                bucket["attack_total"] += 1
                if r.is_live_pred:
                    bucket["attack_accepted"] += 1
                if gt == "print":
                    bucket["print_total"] += 1
                    if r.is_live_pred:
                        bucket["print_accepted"] += 1
                elif gt == "replay":
                    bucket["replay_total"] += 1
                    if r.is_live_pred:
                        bucket["replay_accepted"] += 1

    fas_summary = {}
    for light, b in fas_by_light.items():
        apcer = (b["attack_accepted"] / b["attack_total"]) if b["attack_total"] else None
        apcer_print = (b["print_accepted"] / b["print_total"]) if b["print_total"] else None
        apcer_replay = (b["replay_accepted"] / b["replay_total"]) if b["replay_total"] else None
        bpcer = (b["bona_rejected"] / b["bona_total"]) if b["bona_total"] else None
        acer = ((apcer + bpcer) / 2.0) if (apcer is not None and bpcer is not None) else None
        fas_summary[light] = {
            **b,
            "APCER": round(apcer, 4) if apcer is not None else None,
            "APCER_print": round(apcer_print, 4) if apcer_print is not None else None,
            "APCER_replay": round(apcer_replay, 4) if apcer_replay is not None else None,
            "BPCER": round(bpcer, 4) if bpcer is not None else None,
            "ACER": round(acer, 4) if acer is not None else None,
        }

    return {
        "total_logs": len(rows),
        "e1_triggers": trigger_summary,
        "e2_recognition": model_summary,
        "e3_antispoofing": fas_summary,
    }


@router.get("/conditions")
def list_experiment_conditions(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Return grouped summary of each recorded condition for post-session manual CSV export."""
    rows = db.query(ExperimentLog).order_by(ExperimentLog.id.asc()).all()
    buckets = {}

    for r in rows:
        exp = r.experiment_type or "unknown"
        grp = r.group_id or ""
        light = r.lighting_condition or ""
        if exp == "E1_trigger":
            key = (exp, grp, r.trigger_type or "", light, None, None)
        elif exp == "E2_recognition":
            key = (exp, grp, None, light, bool(r.zero_dce_enabled), None)
        elif exp == "E3_antispoof":
            key = (exp, grp, None, light, None, r.attack_type or "")
        elif exp == "lux_log":
            key = (exp, grp, None, light, None, None)
        else:
            key = (exp, grp, r.trigger_type or "", light, None, None)

        if key not in buckets:
            buckets[key] = {
                "experiment_type": exp,
                "group_id": grp or None,
                "trigger_type": key[2] or None,
                "lighting_condition": light or None,
                "zero_dce_enabled": key[4],
                "attack_type": key[5] or None,
                "count": 0,
            }
        buckets[key]["count"] += 1

    return {
        "total_logs": len(rows),
        "conditions": list(buckets.values()),
    }


@router.post("/autosave-json")
def autosave_master_json(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Automatically persist the complete master JSON backup to workspace/exports/ when a session ends."""
    rows = db.query(ExperimentLog).order_by(ExperimentLog.id.asc()).all()
    payload = {
        "saved_at": datetime.now().isoformat(),
        "total": len(rows),
        "logs": [_serialize_row(r, _ALL_FIELDS) for r in rows],
    }
    _EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    master_path = _EXPORTS_DIR / "faceattend_v2_experiments.json"
    master_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "saved": True,
        "total": len(rows),
        "filename": master_path.name,
        "path": str(master_path),
    }


@router.get("/export/e1_triggers.csv")
def export_e1_csv(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    trigger_type: Optional[str] = Query(default=None),
    lighting_condition: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    q = db.query(ExperimentLog).filter(ExperimentLog.experiment_type == "E1_trigger")
    q = _apply_export_filters(
        q,
        trial_no=trial_no,
        group_id=group_id,
        trigger_type=trigger_type,
        lighting_condition=lighting_condition,
    )
    rows = q.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename(
        "e1_triggers",
        "csv",
        trial_no=trial_no,
        group_id=group_id,
        trigger_type=trigger_type,
        lighting_condition=lighting_condition,
    )
    return _csv_response(rows, _E1_FIELDS, fname)


@router.get("/export/e2_recognition.csv")
def export_e2_csv(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    lighting_condition: Optional[str] = Query(default=None),
    zero_dce_enabled: Optional[bool] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    q = db.query(ExperimentLog).filter(ExperimentLog.experiment_type == "E2_recognition")
    q = _apply_export_filters(
        q,
        trial_no=trial_no,
        group_id=group_id,
        lighting_condition=lighting_condition,
        zero_dce_enabled=zero_dce_enabled,
    )
    rows = q.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename(
        "e2_recognition",
        "csv",
        trial_no=trial_no,
        group_id=group_id,
        lighting_condition=lighting_condition,
        zero_dce_enabled=zero_dce_enabled,
    )
    return _csv_response(rows, _E2_FIELDS, fname)


@router.get("/export/e3_antispoofing.csv")
def export_e3_csv(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    lighting_condition: Optional[str] = Query(default=None),
    attack_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    q = db.query(ExperimentLog).filter(ExperimentLog.experiment_type == "E3_antispoof")
    q = _apply_export_filters(
        q,
        trial_no=trial_no,
        group_id=group_id,
        lighting_condition=lighting_condition,
        attack_type=attack_type,
    )
    rows = q.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename(
        "e3_antispoofing",
        "csv",
        trial_no=trial_no,
        group_id=group_id,
        lighting_condition=lighting_condition,
        attack_type=attack_type,
    )
    return _csv_response(rows, _E3_FIELDS, fname)


@router.get("/export/lux_log.csv")
def export_lux_csv(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    lighting_condition: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    # Prefer dedicated lux_log entries; fall back to any row carrying lux_value if none recorded separately
    q = db.query(ExperimentLog).filter(ExperimentLog.experiment_type == "lux_log")
    if group_id:
        q = q.filter(ExperimentLog.group_id == group_id)
    if lighting_condition:
        q = q.filter(ExperimentLog.lighting_condition == lighting_condition)
    rows = q.order_by(ExperimentLog.id.asc()).all()
    if not rows:
        q2 = db.query(ExperimentLog).filter(ExperimentLog.lux_value.isnot(None))
        q2 = _apply_export_filters(q2, trial_no=trial_no, group_id=group_id, lighting_condition=lighting_condition)
        rows = q2.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename("lux_log", "csv", trial_no=trial_no, group_id=group_id, lighting_condition=lighting_condition)
    return _csv_response(rows, _LUX_FIELDS, fname)


@router.get("/export.csv")
def export_experiment_csv(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Combined CSV of experiment logs (optionally filtered by trial_no & group_id, e.g. trials1.csv)."""
    q = _apply_export_filters(db.query(ExperimentLog), trial_no, group_id)
    rows = q.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename("", "csv", trial_no, group_id)
    return _csv_response(rows, _ALL_FIELDS, fname)


@router.get("/export.json")
def export_experiment_json(
    trial_no: Optional[int] = Query(default=None),
    group_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Structured JSON export of experiment logs (Deliverable Fase 1)."""
    q = _apply_export_filters(db.query(ExperimentLog), trial_no, group_id)
    rows = q.order_by(ExperimentLog.id.asc()).all()
    fname = _build_export_filename("", "json", trial_no, group_id)
    payload = {"total": len(rows), "logs": [_serialize_row(r, _ALL_FIELDS) for r in rows]}
    try:
        _EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (_EXPORTS_DIR / fname).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@router.delete("/logs")
def clear_experiment_logs(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    count = db.query(ExperimentLog).delete()
    db.commit()
    return {"deleted": count, "message": f"{count} log eksperimen dihapus"}
