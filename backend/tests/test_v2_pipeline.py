"""
FaceAttend V2 — Unit & Integration Tests
========================================
Tests for:
  - Low-Light Check + Zero-DCE++ ONNX enhancement
  - Passive MobileNetV3 Face Anti-Spoofing (anti-spoof-mn3.onnx)
  - Multi-model FR recognizers (EdgeFace-XS & GhostFaceNetV2 ONNX)
  - Multi-face group recognition & spoof rejection via /api/face/recognize
  - Experiment logging, APCER/BPCER/ACER summary & CSV export (/api/experiments/*)
  - Quantitative evaluation & 5-fold 18/6/6 subject-disjoint split (ml_model/evaluate_v2.py)
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.cv.anti_spoofing import predict_liveness
from app.cv.low_light import apply_low_light_stage
from app.cv.pipeline import SUPPORTED_MODELS, parse_student_embeddings
from app.cv.recognizers import extract_embedding_for_model
from app.models import Attendance, AttendanceSession, Enrollment, Student, User
from app.auth import hash_password


class TestV2CVModules:
    def test_zero_dce_pp_enhances_dim_frame(self):
        dark = np.full((128, 128, 3), 25, dtype=np.uint8)
        enh, info = apply_low_light_stage(dark, mode="on")
        assert info["enhanced"] is True
        assert info["mean_luma_after"] > info["mean_luma_before"]
        assert enh.shape == dark.shape

    def test_zero_dce_pp_mode_off_skips_enhancement(self):
        dark = np.full((128, 128, 3), 25, dtype=np.uint8)
        enh, info = apply_low_light_stage(dark, mode="off")
        assert info["enhanced"] is False
        assert np.array_equal(enh, dark)

    def test_mobilenetv3_anti_spoofing_runs(self):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = predict_liveness(frame, [60, 40, 180, 160], threshold=0.5)
        assert 0.0 <= res["liveness_score"] <= 1.0
        assert 0.0 <= res["spoof_score"] <= 1.0
        assert abs((res["liveness_score"] + res["spoof_score"]) - 1.0) < 0.02
        assert isinstance(res["is_live"], bool)

    def test_lightweight_onnx_recognizers_output_512d_unit_vectors(self):
        crop = np.random.randint(40, 210, (112, 112, 3), dtype=np.uint8)
        for model_name in ("edgeface_xs", "ghostfacenet_v2"):
            emb, ms = extract_embedding_for_model(crop, model_name)
            assert len(emb) == 512
            assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-3
            assert ms >= 0.0


class TestV2Endpoints:
    def test_list_cv_models_endpoint(self, client, dosen_token):
        r = client.get(
            "/api/face/models",
            headers={"Authorization": f"Bearer {dosen_token}"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["default_model"] == "auto"
        assert set(data["ensemble_models"]) == set(SUPPORTED_MODELS)
        assert data["models"]["edgeface_xs"]["available"] is True
        assert data["models"]["ghostfacenet_v2"]["available"] is True
        assert data["models"]["anti_spoof_mn3"]["available"] is True
        assert data["models"]["zero_dce_pp"]["available"] is True

    @patch("app.routes.face.process_frame_v2")
    def test_multi_face_group_recognition_and_spoof_rejection(
        self,
        mock_pipeline,
        client,
        dosen_token,
        dosen_user,
        sample_course,
        sample_schedule,
        enrolled_student,
        test_db,
        mock_face_image,
    ):
        # Add a second enrolled student for group capture (2 students + 1 spoof face)
        u2 = User(
            name="Mahasiswa Kedua",
            email="mhs2@test.com",
            password=hash_password("pass123"),
            role="mahasiswa",
        )
        test_db.add(u2)
        test_db.commit()
        test_db.refresh(u2)

        s2 = Student(
            user_id=u2.id,
            nim="2509999999",
            name="Mahasiswa Kedua",
            face_embeddings=json.dumps({"edgeface_xs": [0.1] * 512}),
        )
        enrolled_student.face_embeddings = json.dumps({"edgeface_xs": [0.2] * 512})
        test_db.add(s2)
        test_db.commit()
        test_db.refresh(s2)
        test_db.add(Enrollment(student_id=s2.id, course_id=sample_course.id))

        session = AttendanceSession(
            schedule_id=sample_schedule.id,
            opened_by_user_id=dosen_user.id,
            started_at=datetime.datetime.now(),
            status="open",
        )
        test_db.add(session)
        test_db.commit()
        test_db.refresh(session)

        mock_pipeline.return_value = {
            "model_used": "auto",
            "models_evaluated": ["buffalo_s", "edgeface_xs", "ghostfacenet_v2"],
            "faces": [
                {
                    "face_index": 0,
                    "bbox": [10, 10, 110, 110],
                    "det_score": 0.95,
                    "is_live": True,
                    "liveness_score": 0.92,
                    "spoof_score": 0.08,
                    "student_id": enrolled_student.id,
                    "score": 0.78,
                    "recognized": True,
                    "winning_model": "ensemble(3/3:edgeface_xs)",
                    "per_model": {
                        "buffalo_s": {"student_id": enrolled_student.id, "score": 0.76, "recognized": True, "latency_ms": 12.0},
                        "edgeface_xs": {"student_id": enrolled_student.id, "score": 0.80, "recognized": True, "latency_ms": 8.0},
                        "ghostfacenet_v2": {"student_id": enrolled_student.id, "score": 0.78, "recognized": True, "latency_ms": 10.0},
                    },
                    "rejected_reason": None,
                },
                {
                    "face_index": 1,
                    "bbox": [150, 10, 250, 110],
                    "det_score": 0.93,
                    "is_live": True,
                    "liveness_score": 0.88,
                    "spoof_score": 0.12,
                    "student_id": s2.id,
                    "score": 0.74,
                    "recognized": True,
                    "winning_model": "ensemble(3/3:buffalo_s)",
                    "per_model": {
                        "buffalo_s": {"student_id": s2.id, "score": 0.75, "recognized": True, "latency_ms": 11.0},
                        "edgeface_xs": {"student_id": s2.id, "score": 0.73, "recognized": True, "latency_ms": 7.5},
                        "ghostfacenet_v2": {"student_id": s2.id, "score": 0.74, "recognized": True, "latency_ms": 9.5},
                    },
                    "rejected_reason": None,
                },
                {
                    "face_index": 2,
                    "bbox": [300, 10, 400, 110],
                    "det_score": 0.91,
                    "is_live": False,
                    "liveness_score": 0.11,
                    "spoof_score": 0.89,
                    "student_id": None,
                    "score": 0.0,
                    "recognized": False,
                    "winning_model": None,
                    "per_model": {},
                    "rejected_reason": "spoof_detected",
                },
            ],
            "summary": {
                "faces_detected": 3,
                "faces_live": 2,
                "faces_spoof": 1,
                "faces_recognized": 2,
                "candidates_available": 2,
            },
            "low_light": {
                "mode": "auto",
                "mean_luma_before": 40.0,
                "mean_luma_after": 120.0,
                "is_dim": True,
                "enhanced": True,
                "enhance_ms": 18.5,
            },
            "telemetry": {
                "sharpness_score": 210.0,
                "mean_luma": 40.0,
                "enhance_ms": 18.5,
                "detect_ms": 25.0,
                "liveness_ms": 30.0,
                "recognition_ms": 58.0,
                "per_model_ms": {"buffalo_s": 23.0, "edgeface_xs": 15.5, "ghostfacenet_v2": 19.5},
                "total_backend_ms": 131.5,
            },
        }

        res = client.post(
            "/api/face/recognize",
            json={
                "image": mock_face_image,
                "session_id": session.id,
                "model_name": "auto",
                "liveness_enabled": True,
                "low_light_mode": "auto",
                "trigger_type": "high_five",
                "log_experiment": True,
                "experiment_type": "E2_recognition",
            },
            headers={"Authorization": f"Bearer {dosen_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["recognized"] is True
        assert body["spoof_detected"] is True
        assert len(body["recorded"]) == 2
        assert body["model_used"] == "auto"
        assert test_db.query(Attendance).filter(Attendance.session_id == session.id).count() == 2
        from app.models import ExperimentLog
        # Auto mode logs 1 paired row per evaluated model (3 models)
        assert test_db.query(ExperimentLog).count() == 3

    def test_experiments_logging_summary_and_csv_export(self, client, dosen_token):
        headers = {"Authorization": f"Bearer {dosen_token}"}
        trials = [
            {"experiment_type": "E1_trigger", "group_id": "G01", "participant_id": "G01_ALL", "trial_no": 1, "trigger_type": "high_five", "trigger_response_ms": 180.0, "is_false_trigger": False, "lighting_condition": "normal", "lux_value": 240.0},
            {"experiment_type": "E1_trigger", "group_id": "G01", "participant_id": "G01_ALL", "trial_no": 2, "trigger_type": "smile", "is_non_trigger": True, "trigger_response_ms": 320.0, "is_false_trigger": True, "lighting_condition": "normal", "lux_value": 240.0},
            {"experiment_type": "E2_recognition", "group_id": "G01", "participant_id": "P01", "trial_no": 1, "model_name": "edgeface_xs", "total_backend_ms": 85.0, "recognition_ms": 20.0, "lighting_condition": "dim", "lux_value": 32.0},
            {"experiment_type": "E3_antispoof", "group_id": "G01", "participant_id": "P01", "trial_no": 1, "lighting_condition": "dim", "lux_value": 32.0, "attack_type": "print", "ground_truth_label": "print", "is_live_pred": False, "liveness_score": 0.12, "mn3_score": 0.12, "minifas_score": 0.15},
            {"experiment_type": "E3_antispoof", "group_id": "G01", "participant_id": "P01", "trial_no": 2, "lighting_condition": "dim", "lux_value": 32.0, "attack_type": "replay", "ground_truth_label": "replay", "is_live_pred": False, "liveness_score": 0.35},
            {"experiment_type": "E3_antispoof", "group_id": "G01", "participant_id": "P01", "trial_no": 3, "lighting_condition": "dim", "lux_value": 32.0, "attack_type": "bona_fide", "ground_truth_label": "bona_fide", "is_live_pred": True, "liveness_score": 0.91},
        ]
        for t in trials:
            r = client.post("/api/experiments/log", json=t, headers=headers)
            assert r.status_code == 200

        summary = client.get("/api/experiments/summary", headers=headers)
        assert summary.status_code == 200
        s = summary.json()
        assert s["total_logs"] == 6
        assert s["e1_triggers"]["high_five"]["false_trigger_rate"] == 0.0
        assert s["e1_triggers"]["smile"]["false_trigger_rate"] == 1.0
        assert s["e3_antispoofing"]["dim"]["ACER"] == 0.0
        assert s["e3_antispoofing"]["dim"]["APCER_print"] == 0.0
        assert s["e3_antispoofing"]["dim"]["APCER_replay"] == 0.0

        # Verify all separate Workplan CSV/JSON export endpoints
        for ep, expected_col in [
            ("/api/experiments/export/e1_triggers.csv", "is_non_trigger"),
            ("/api/experiments/export/e2_recognition.csv", "model_name"),
            ("/api/experiments/export/e3_antispoofing.csv", "attack_type"),
            ("/api/experiments/export/lux_log.csv", "lux_value"),
            ("/api/experiments/export.csv", "experiment_type"),
        ]:
            res = client.get(ep, headers=headers)
            assert res.status_code == 200
            assert expected_col in res.text

        jres = client.get("/api/experiments/export.json", headers=headers)
        assert jres.status_code == 200
        assert jres.json()["total"] == 6


class TestStatisticalEvaluationSuite:
    def test_subject_disjoint_5fold_split_18_6_6(self):
        ml_dir = Path(__file__).resolve().parents[2] / "ml_model"
        if str(ml_dir) not in sys.path:
            sys.path.insert(0, str(ml_dir))
        from evaluate_v2 import (
            calibrate_threshold_acer,
            compare_three_related,
            compare_two_related,
            make_subject_disjoint_folds,
        )

        participants = [f"P{i:02d}" for i in range(1, 31)]
        folds = make_subject_disjoint_folds(participants, n_folds=5, seed=42)
        assert len(folds) == 5
        for f in folds:
            assert len(f["train"]) == 18
            assert len(f["calibration"]) == 6
            assert len(f["test"]) == 6
            assert set(f["train"]).isdisjoint(f["calibration"])
            assert set(f["train"]).isdisjoint(f["test"])
            assert set(f["calibration"]).isdisjoint(f["test"])

        # Calibration & ACER
        thr, metrics = calibrate_threshold_acer(
            live_scores=[0.95, 0.90, 0.85, 0.15, 0.10, 0.05],
            is_bona_fide=[True, True, True, False, False, False],
        )
        assert metrics["ACER"] == 0.0
        assert 0.15 <= thr <= 0.85

        # Statistical tests
        t_res = compare_two_related([100, 105, 98, 110, 102], [60, 62, 58, 65, 61])
        assert t_res["significant_0_05"] is True
        a_res = compare_three_related(
            {
                "high_five": [150, 160, 155, 148, 152],
                "thumbs_up": [240, 250, 235, 245, 238],
                "smile": [350, 360, 345, 370, 355],
            }
        )
        assert a_res["significant_0_05"] is True
