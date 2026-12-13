"""
Experiment Telemetry & Export Route — FaceAttend V2
===================================================
Supports classroom quantitative experiments (E1, E2, E3) from Proposal Kelompok 12:
  POST   /api/experiments/log        -> Log E1 trigger trials (or custom E2/E3 trial)
  GET    /api/experiments/logs       -> Query experiment logs with filters
  GET    /api/experiments/summary    -> Live summary stats (Rtime, FTR, Latency, APCER/BPCER/ACER)
  GET    /api/experiments/export.csv -> Export all experiment logs to CSV for statistical analysis
  DELETE /api/experiments/logs       -> Clear logs (admin/dosen)
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from statistics import mean, stdev
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ..auth import require_dosen
from ..database import get_db
from ..models import ExperimentLog

router = APIRouter()


@router.post("/log")
def create_experiment_log(
    data: dict,
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Record a trigger (E1) or manual evaluation trial (E2/E3)."""
    log = ExperimentLog(
        experiment_type=data.get("experiment_type") or "E1_trigger",
        session_id=data.get("session_id"),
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
    if lighting_condition:
        q = q.filter(ExperimentLog.lighting_condition == lighting_condition)
    if model_name:
        q = q.filter(ExperimentLog.model_name == model_name)
    if trigger_type:
        q = q.filter(ExperimentLog.trigger_type == trigger_type)

    rows = q.order_by(ExperimentLog.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "experiment_type": r.experiment_type,
            "session_id": r.session_id,
            "trigger_type": r.trigger_type,
            "lighting_condition": r.lighting_condition,
            "lux_value": r.lux_value,
            "model_name": r.model_name,
            "zero_dce_enabled": r.zero_dce_enabled,
            "liveness_enabled": r.liveness_enabled,
            "trigger_response_ms": r.trigger_response_ms,
            "is_false_trigger": r.is_false_trigger,
            "enhance_ms": r.enhance_ms,
            "detect_ms": r.detect_ms,
            "liveness_ms": r.liveness_ms,
            "recognition_ms": r.recognition_ms,
            "total_backend_ms": r.total_backend_ms,
            "faces_detected": r.faces_detected,
            "faces_live": r.faces_live,
            "faces_spoof": r.faces_spoof,
            "faces_recognized": r.faces_recognized,
            "liveness_score": r.liveness_score,
            "is_live_pred": r.is_live_pred,
            "recognition_score": r.recognition_score,
            "predicted_label": r.predicted_label,
            "ground_truth_label": r.ground_truth_label,
            "mean_luma": r.mean_luma,
            "sharpness_score": r.sharpness_score,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/summary")
def experiment_summary(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Aggregate live metrics for RQ1 (Trigger), RQ2/RQ3 (FR + Low-Light), RQ4 (FAS)."""
    rows = db.query(ExperimentLog).all()

    # E1: Trigger stats
    e1_by_trigger = defaultdict(list)
    for r in rows:
        if r.experiment_type == "E1_trigger" and r.trigger_type:
            e1_by_trigger[r.trigger_type].append(r)

    trigger_summary = {}
    for trig, items in e1_by_trigger.items():
        rtimes = [i.trigger_response_ms for i in items if i.trigger_response_ms is not None]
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

    # E2: Recognition & Latency by model + lighting + zero_dce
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

    # E3: Anti-Spoofing (ISO/IEC 30107-3: APCER, BPCER, ACER)
    fas_by_light = defaultdict(lambda: {"attack_total": 0, "attack_accepted": 0, "bona_total": 0, "bona_rejected": 0})
    for r in rows:
        gt = (r.ground_truth_label or "").lower().strip()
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

    fas_summary = {}
    for light, b in fas_by_light.items():
        apcer = (b["attack_accepted"] / b["attack_total"]) if b["attack_total"] else None
        bpcer = (b["bona_rejected"] / b["bona_total"]) if b["bona_total"] else None
        acer = ((apcer + bpcer) / 2.0) if (apcer is not None and bpcer is not None) else None
        fas_summary[light] = {
            **b,
            "APCER": round(apcer, 4) if apcer is not None else None,
            "BPCER": round(bpcer, 4) if bpcer is not None else None,
            "ACER": round(acer, 4) if acer is not None else None,
        }

    return {
        "total_logs": len(rows),
        "e1_triggers": trigger_summary,
        "e2_recognition": model_summary,
        "e3_antispoofing": fas_summary,
    }


@router.get("/export.csv")
def export_experiment_csv(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    """Export all experiment logs as CSV for statistical testing (paired t-test / RM-ANOVA)."""
    rows = db.query(ExperimentLog).order_by(ExperimentLog.id.asc()).all()
    buf = io.StringIO()
    fields = [
        "id",
        "created_at",
        "experiment_type",
        "session_id",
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
        "is_live_pred",
        "recognition_score",
        "predicted_label",
        "ground_truth_label",
        "mean_luma",
        "sharpness_score",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {
                f: (
                    r.created_at.isoformat()
                    if f == "created_at" and r.created_at
                    else getattr(r, f)
                )
                for f in fields
            }
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=faceattend_v2_experiments.csv"},
    )


@router.delete("/logs")
def clear_experiment_logs(
    db: Session = Depends(get_db),
    current_user=Depends(require_dosen),
):
    count = db.query(ExperimentLog).delete()
    db.commit()
    return {"deleted": count, "message": f"{count} log eksperimen dihapus"}
