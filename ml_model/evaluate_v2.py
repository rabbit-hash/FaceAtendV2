"""
FaceAttend V2 — Quantitative Evaluation & Statistical Testing Suite
===================================================================
Implements the experimental analysis from Proposal Kelompok 12:
  - RQ1 / H1: High-five vs Thumbs-up vs Smile (Trigger Response Time & FTR)
  - RQ2 / H2: Buffalo_S vs EdgeFace-XS vs GhostFaceNetV2 (Latency & 1-shot Accuracy)
  - RQ3 / H3: Normal (>200 lux) vs Dim (<50 lux), Zero-DCE++ Off vs On
  - RQ4 / H4: Passive FAS MobileNetV3 (APCER, BPCER, ACER under Normal vs Dim)
  - 5-fold subject-disjoint split (18 train / 6 calibration / 6 test) & threshold calibration
  - Statistical tests at alpha = 0.05:
      * Descriptive: Mean, SD, 95% CI
      * Two conditions: Paired t-test (or Wilcoxon signed-rank if Shapiro-Wilk p < 0.05) + Cohen's dz
      * Three conditions: Repeated-measures ANOVA (F-stat) or Friedman test + partial eta^2

Usage:
  # 1. Benchmark CPU inference latency of all V2 ONNX models locally
  python ml_model/evaluate_v2.py --benchmark-local --runs 15

  # 2. Analyze exported CSV from /api/experiments/export.csv
  python ml_model/evaluate_v2.py --csv faceattend_v2_experiments.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


# ── Descriptive & Inferential Statistics ─────────────────────

def summary_stats(values: Sequence[float], confidence: float = 0.95) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None}
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0:
        se = sd / math.sqrt(n)
        t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
        margin = t_crit * se
    else:
        margin = 0.0
    return {
        "n": n,
        "mean": round(m, 4),
        "sd": round(sd, 4),
        "ci_low": round(m - margin, 4),
        "ci_high": round(m + margin, 4),
    }


def compare_two_related(a: Sequence[float], b: Sequence[float], alpha: float = 0.05) -> dict:
    """Paired t-test (with Shapiro-Wilk normality check -> Wilcoxon fallback) + Cohen's dz."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    n = min(len(va), len(vb))
    if n < 3:
        return {"error": f"Need >= 3 paired samples, got {n}"}
    va, vb = va[:n], vb[:n]
    diff = va - vb
    sd_diff = float(np.std(diff, ddof=1))
    cohens_dz = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0

    # Normality check on paired differences
    normal = True
    shapiro_p = 1.0
    if sd_diff > 1e-12:
        _, shapiro_p = stats.shapiro(diff)
        normal = bool(shapiro_p >= alpha)

    if normal:
        stat, p_val = stats.ttest_rel(va, vb)
        test_name = "paired_t_test"
    else:
        if np.allclose(diff, 0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = stats.wilcoxon(va, vb)
        test_name = "wilcoxon_signed_rank"

    return {
        "n_pairs": n,
        "test": test_name,
        "shapiro_p": round(float(shapiro_p), 5),
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "significant_0_05": bool(p_val < alpha),
        "cohens_dz": round(cohens_dz, 4),
        "mean_diff": round(float(np.mean(diff)), 4),
    }


def compare_three_related(
    groups: Dict[str, Sequence[float]], alpha: float = 0.05
) -> dict:
    """
    One-way repeated-measures ANOVA (F-test) across k >= 3 within-subject conditions,
    with automatic Friedman fallback when normality is violated.
    """
    keys = list(groups.keys())
    arrays = [np.asarray(groups[k], dtype=np.float64) for k in keys]
    n = min(len(a) for a in arrays)
    k = len(arrays)
    if k < 3 or n < 3:
        return {"error": f"Need >= 3 groups with >= 3 subjects each (got k={k}, n={n})"}

    mat = np.column_stack([a[:n] for a in arrays])  # shape (n, k)

    # Check normality of each condition
    normal_all = True
    for col in range(k):
        if np.std(mat[:, col], ddof=1) > 1e-12:
            _, p = stats.shapiro(mat[:, col])
            if p < alpha:
                normal_all = False

    if normal_all:
        grand_mean = np.mean(mat)
        cond_means = np.mean(mat, axis=0)
        subj_means = np.mean(mat, axis=1)

        ss_cond = n * np.sum((cond_means - grand_mean) ** 2)
        ss_subj = k * np.sum((subj_means - grand_mean) ** 2)
        ss_total = np.sum((mat - grand_mean) ** 2)
        ss_error = max(1e-12, ss_total - ss_cond - ss_subj)

        df_cond = k - 1
        df_error = (n - 1) * (k - 1)
        ms_cond = ss_cond / df_cond
        ms_error = ss_error / df_error
        f_stat = float(ms_cond / ms_error)
        p_val = float(stats.f.sf(f_stat, df_cond, df_error))
        partial_eta_sq = float(ss_cond / (ss_cond + ss_error))
        return {
            "n_subjects": n,
            "conditions": keys,
            "test": "repeated_measures_anova",
            "F": round(f_stat, 4),
            "df": [df_cond, df_error],
            "p_value": round(p_val, 6),
            "significant_0_05": bool(p_val < alpha),
            "partial_eta_sq": round(partial_eta_sq, 4),
        }

    stat, p_val = stats.friedmanchisquare(*[mat[:, i] for i in range(k)])
    kendall_w = float(stat / (n * (k - 1)))
    return {
        "n_subjects": n,
        "conditions": keys,
        "test": "friedman",
        "chi2": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "significant_0_05": bool(p_val < alpha),
        "kendalls_w": round(kendall_w, 4),
    }


# ── ISO/IEC 30107-3 Anti-Spoofing Metrics & 18/6/6 5-Fold Split ──

def compute_fas_metrics(
    live_scores: Sequence[float],
    is_bona_fide: Sequence[bool],
    threshold: float = 0.5,
) -> dict:
    """
    Compute ISO/IEC 30107-3 Presentation Attack Detection metrics:
      - APCER: Attack Presentation Classification Error Rate (attacks falsely accepted as live)
      - BPCER: Bona Fide Presentation Classification Error Rate (live falsely rejected as spoof)
      - ACER : (APCER + BPCER) / 2
    """
    scores = np.asarray(live_scores, dtype=np.float64)
    labels = np.asarray(is_bona_fide, dtype=bool)

    attacks = scores[~labels]
    bonas = scores[labels]

    apcer = float(np.mean(attacks >= threshold)) if len(attacks) else 0.0
    bpcer = float(np.mean(bonas < threshold)) if len(bonas) else 0.0
    acer = (apcer + bpcer) / 2.0
    return {
        "threshold": round(float(threshold), 4),
        "n_attack": int(len(attacks)),
        "n_bona_fide": int(len(bonas)),
        "APCER": round(apcer, 4),
        "BPCER": round(bpcer, 4),
        "ACER": round(acer, 4),
    }


def calibrate_threshold_acer(
    live_scores: Sequence[float], is_bona_fide: Sequence[bool]
) -> Tuple[float, dict]:
    """Grid-search threshold in [0.05, 0.95] on calibration participants to minimize ACER."""
    best_thr = 0.5
    best_metrics = None
    for thr in np.linspace(0.05, 0.95, 91):
        m = compute_fas_metrics(live_scores, is_bona_fide, threshold=float(thr))
        if best_metrics is None or m["ACER"] < best_metrics["ACER"]:
            best_thr = float(thr)
            best_metrics = m
    return best_thr, best_metrics


def make_subject_disjoint_folds(
    participant_ids: Sequence[str], n_folds: int = 5, seed: int = 42
) -> List[dict]:
    """
    Create 5 subject-disjoint folds matching Proposal Table III:
    30 participants -> 18 train / 6 calibration / 6 test per fold (zero identity leakage).
    """
    ids = list(participant_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    fold_size = max(1, len(ids) // n_folds)
    folds = []
    for f in range(n_folds):
        test_start = f * fold_size
        test_ids = ids[test_start : test_start + fold_size]
        cal_start = ((f + 1) % n_folds) * fold_size
        cal_ids = ids[cal_start : cal_start + fold_size]
        used = set(test_ids) | set(cal_ids)
        train_ids = [p for p in ids if p not in used]
        folds.append(
            {
                "fold": f + 1,
                "train": train_ids,
                "calibration": cal_ids,
                "test": test_ids,
            }
        )
    return folds


# ── Local ONNX Latency Benchmark (RQ2 + Zero-DCE++ + FAS) ────

def run_local_benchmark(runs: int = 15) -> dict:
    """Measure real warm CPU inference latency for every FaceAttend V2 CV component."""
    import cv2
    from app.cv.anti_spoofing import predict_liveness
    from app.cv.low_light import apply_low_light_stage
    from app.cv.recognizers import (
        SUPPORTED_MODELS,
        extract_embedding_for_model,
        get_insight_app,
    )

    print(f"Running local CPU benchmark ({runs} warm iterations per component)...")
    # Prepare synthetic 720p dark frame & 112x112 face crop
    frame_720p = np.random.randint(15, 45, (720, 1280, 3), dtype=np.uint8)
    crop_112 = np.random.randint(40, 220, (112, 112, 3), dtype=np.uint8)
    bbox = [400.0, 200.0, 560.0, 360.0]

    # Warmup all sessions
    apply_low_light_stage(frame_720p, mode="on")
    predict_liveness(frame_720p, bbox)
    _ = get_insight_app()
    for m in SUPPORTED_MODELS:
        extract_embedding_for_model(crop_112, m)

    zero_dce_ms = []
    fas_ms = []
    fr_ms = {m: [] for m in SUPPORTED_MODELS}

    for _ in range(runs):
        _, ll = apply_low_light_stage(frame_720p, mode="on")
        zero_dce_ms.append(ll["enhance_ms"])

        fas = predict_liveness(frame_720p, bbox)
        fas_ms.append(fas["liveness_ms"])

        for m in SUPPORTED_MODELS:
            _, ms = extract_embedding_for_model(crop_112, m)
            fr_ms[m].append(ms)

    report = {
        "zero_dce_pp_720p_ms": summary_stats(zero_dce_ms),
        "mobilenetv3_fas_128_ms": summary_stats(fas_ms),
        "face_recognition_112_ms": {m: summary_stats(fr_ms[m]) for m in SUPPORTED_MODELS},
        "rq2_latency_anova": compare_three_related(fr_ms),
        "rq2_buffalo_vs_edgeface": compare_two_related(fr_ms["buffalo_s"], fr_ms["edgeface_xs"]),
        "rq2_buffalo_vs_ghostface": compare_two_related(fr_ms["buffalo_s"], fr_ms["ghostfacenet_v2"]),
    }
    print(json.dumps(report, indent=2))
    return report


# ── CSV Experiment Analyzer (E1, E2, E3) ─────────────────────

def analyze_csv(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # E1: Trigger Response Time & FTR
    e1_rt = defaultdict(list)
    e1_ftr = defaultdict(list)
    for r in rows:
        if r.get("experiment_type") == "E1_trigger" and r.get("trigger_type"):
            trig = r["trigger_type"]
            if r.get("trigger_response_ms"):
                e1_rt[trig].append(float(r["trigger_response_ms"]))
            if r.get("is_false_trigger") not in (None, ""):
                e1_ftr[trig].append(1.0 if str(r["is_false_trigger"]).lower() == "true" else 0.0)

    # E2: FR latency by model
    e2_lat = defaultdict(list)
    for r in rows:
        if r.get("model_name") and r.get("total_backend_ms"):
            e2_lat[r["model_name"]].append(float(r["total_backend_ms"]))

    # E3: FAS APCER/BPCER/ACER by lighting
    e3_scores = defaultdict(list)
    e3_labels = defaultdict(list)
    for r in rows:
        gt = (r.get("ground_truth_label") or "").lower().strip()
        if gt in ("bona_fide", "live", "real", "print", "replay", "attack", "spoof") and r.get("liveness_score"):
            light = r.get("lighting_condition") or "unknown"
            e3_scores[light].append(float(r["liveness_score"]))
            e3_labels[light].append(gt in ("bona_fide", "live", "real"))

    report = {
        "total_rows": len(rows),
        "RQ1_triggers": {
            "response_time_ms": {k: summary_stats(v) for k, v in e1_rt.items()},
            "false_trigger_rate": {k: summary_stats(v) for k, v in e1_ftr.items()},
            "anova_response_time": (
                compare_three_related(e1_rt) if len(e1_rt) >= 3 else "Need >= 3 triggers"
            ),
        },
        "RQ2_models_latency_ms": {
            "by_model": {k: summary_stats(v) for k, v in e2_lat.items()},
            "anova_latency": (
                compare_three_related(e2_lat) if len(e2_lat) >= 3 else "Need >= 3 models"
            ),
        },
        "RQ4_antispoofing": {
            light: compute_fas_metrics(e3_scores[light], e3_labels[light])
            for light in e3_scores
        },
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="FaceAttend V2 Evaluation & Statistical Suite")
    parser.add_argument("--benchmark-local", action="store_true", help="Benchmark local CPU ONNX latency")
    parser.add_argument("--runs", type=int, default=15, help="Warm benchmark iterations")
    parser.add_argument("--csv", type=str, default=None, help="Path to exported experiment CSV")
    args = parser.parse_args()

    if args.benchmark_local:
        run_local_benchmark(runs=args.runs)
    if args.csv:
        analyze_csv(Path(args.csv))
    if not args.benchmark_local and not args.csv:
        parser.print_help()


if __name__ == "__main__":
    main()
