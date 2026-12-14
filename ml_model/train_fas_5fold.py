"""
FaceAttend V2 — 5-Fold Subject-Disjoint MobileNetV3-Small FAS Fine-Tuning Script
================================================================================
Matches Proposal Kelompok 12 (Table III & Fase 3):
  - Architecture : MobileNetV3-Small binary passive Face Anti-Spoofing classifier
  - Pre-training : ImageNet (or Replay-Attack checkpoint via --pretrained-ckpt)
  - Validation   : 5-fold subject-disjoint split (18 train / 6 calibration / 6 test)
                   to prevent identity leakage across P01..P30
  - Calibration  : Liveness threshold calibrated ONLY on the 6 calibration subjects
  - Evaluation   : Reports APCER (overall, print, replay), BPCER, and ACER on the
                   6 held-out test subjects per fold + exports best fold to ONNX

Expected dataset directory layout (from Fase 2 anonymized classroom collection):
  dataset_fas/
    P01/
      bona_fide/   (img1.jpg, ...)
      print/       (img1.jpg, ...)
      replay/      (img1.jpg, ...)
    P02/
      ...
    P30/

Requirements (install only when running Fase 3 fine-tuning):
  pip install torch torchvision scikit-learn

Usage:
  python ml_model/train_fas_5fold.py --data-dir data/dataset_fas --epochs 10 --export-onnx ml_model/weights/mobilenetv3_small_fas_v2.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models, transforms
        return torch, nn, DataLoader, Dataset, models, transforms
    except ImportError as exc:
        raise SystemExit(
            "PyTorch & torchvision are required for Fase 3 fine-tuning.\n"
            "Install with: pip install torch torchvision\n"
            f"Original error: {exc}"
        )


def make_5fold_subject_split(subjects: List[str], seed: int = 42) -> List[dict]:
    """Create 5 subject-disjoint folds (18 train / 6 calibration / 6 test for N=30)."""
    ids = sorted(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_folds = 5
    fold_sz = max(1, len(ids) // n_folds)
    folds = []
    for f in range(n_folds):
        test_ids = ids[f * fold_sz : (f + 1) * fold_sz]
        cal_start = ((f + 1) % n_folds) * fold_sz
        cal_ids = ids[cal_start : cal_start + fold_sz]
        used = set(test_ids) | set(cal_ids)
        train_ids = [s for s in ids if s not in used]
        folds.append({"fold": f + 1, "train": train_ids, "calibration": cal_ids, "test": test_ids})
    return folds


def collect_samples(data_dir: Path, subject_ids: List[str]) -> List[Tuple[Path, int, str]]:
    """
    Collect (image_path, label, attack_type) where label: 0 = bona_fide (live), 1 = spoof.
    Matches anti-spoof-mn3 class convention (index 0 = real/live, index 1 = spoof).
    """
    samples: List[Tuple[Path, int, str]] = []
    valid_ext = {".jpg", ".jpeg", ".png", ".webp"}
    for sid in subject_ids:
        sdir = data_dir / sid
        if not sdir.is_dir():
            continue
        for sub, label in (("bona_fide", 0), ("print", 1), ("replay", 1)):
            cdir = sdir / sub
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.iterdir()):
                if p.suffix.lower() in valid_ext:
                    samples.append((p, label, sub))
    return samples


def compute_iso_metrics(live_probs: np.ndarray, attack_types: List[str], threshold: float) -> dict:
    is_bona = np.array([a == "bona_fide" for a in attack_types], dtype=bool)
    is_print = np.array([a == "print" for a in attack_types], dtype=bool)
    is_replay = np.array([a == "replay" for a in attack_types], dtype=bool)
    is_attack = ~is_bona

    apcer = float(np.mean(live_probs[is_attack] >= threshold)) if np.any(is_attack) else 0.0
    apcer_print = float(np.mean(live_probs[is_print] >= threshold)) if np.any(is_print) else 0.0
    apcer_replay = float(np.mean(live_probs[is_replay] >= threshold)) if np.any(is_replay) else 0.0
    bpcer = float(np.mean(live_probs[is_bona] < threshold)) if np.any(is_bona) else 0.0
    acer = (apcer + bpcer) / 2.0
    return {
        "threshold": round(float(threshold), 4),
        "APCER": round(apcer, 4),
        "APCER_print": round(apcer_print, 4),
        "APCER_replay": round(apcer_replay, 4),
        "BPCER": round(bpcer, 4),
        "ACER": round(acer, 4),
    }


def calibrate_threshold(live_probs: np.ndarray, attack_types: List[str]) -> float:
    best_thr, best_acer = 0.5, 1.0
    for thr in np.linspace(0.05, 0.95, 91):
        m = compute_iso_metrics(live_probs, attack_types, float(thr))
        if m["ACER"] < best_acer:
            best_acer = m["ACER"]
            best_thr = float(thr)
    return best_thr


def main():
    parser = argparse.ArgumentParser(description="5-Fold MobileNetV3-Small FAS Fine-Tuning (FaceAttend V2)")
    parser.add_argument("--data-dir", type=str, required=True, help="Root folder containing P01..P30")
    parser.add_argument("--pretrained-ckpt", type=str, default=None, help="Optional Replay-Attack pretrained .pth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", type=str, default="ml_model/weights/mobilenetv3_small_fas_v2.onnx")
    parser.add_argument("--report-out", type=str, default="ml_model/results/fas_5fold_report.json")
    args = parser.parse_args()

    torch, nn, DataLoader, Dataset, models, transforms = _require_torch()
    from PIL import Image

    data_dir = Path(args.data_dir)
    subjects = [p.name for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if len(subjects) < 5:
        raise SystemExit(f"Need at least 5 subject folders in {data_dir}, found {len(subjects)}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class FASDataset(Dataset):
        def __init__(self, items, tf):
            self.items = items
            self.tf = tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            p, lbl, atk = self.items[idx]
            img = Image.open(p).convert("RGB")
            return self.tf(img), lbl, atk

    def build_model():
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 2)  # [live, spoof]
        if args.pretrained_ckpt and Path(args.pretrained_ckpt).is_file():
            sd = torch.load(args.pretrained_ckpt, map_location="cpu")
            net.load_state_dict(sd, strict=False)
        return net.to(device)

    def predict_probs(net, loader):
        net.eval()
        probs, atks = [], []
        with torch.no_grad():
            for x, _y, atk in loader:
                logits = net(x.to(device))
                p = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()  # class 0 = live
                probs.extend(p.tolist())
                atks.extend(list(atk))
        return np.asarray(probs, dtype=np.float64), atks

    folds = make_5fold_subject_split(subjects, seed=args.seed)
    fold_reports = []
    best_acer = 1.0
    best_state = None

    for fold in folds:
        tr_items = collect_samples(data_dir, fold["train"])
        cal_items = collect_samples(data_dir, fold["calibration"])
        te_items = collect_samples(data_dir, fold["test"])
        print(f"\n[Fold {fold['fold']}/5] train={len(tr_items)} cal={len(cal_items)} test={len(te_items)}")

        tr_loader = DataLoader(FASDataset(tr_items, train_tf), batch_size=args.batch_size, shuffle=True)
        cal_loader = DataLoader(FASDataset(cal_items, eval_tf), batch_size=args.batch_size, shuffle=False)
        te_loader = DataLoader(FASDataset(te_items, eval_tf), batch_size=args.batch_size, shuffle=False)

        net = build_model()
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        for _ep in range(args.epochs):
            net.train()
            for x, y, _atk in tr_loader:
                opt.zero_grad()
                loss = criterion(net(x.to(device)), y.to(device))
                loss.backward()
                opt.step()

        # Calibrate threshold strictly on the 6 calibration subjects (zero leakage)
        cal_probs, cal_atks = predict_probs(net, cal_loader)
        thr = calibrate_threshold(cal_probs, cal_atks)

        # Evaluate strictly on the 6 held-out test subjects
        te_probs, te_atks = predict_probs(net, te_loader)
        metrics = compute_iso_metrics(te_probs, te_atks, thr)
        print(f"  Fold {fold['fold']} Test Metrics: {metrics}")

        fold_reports.append({**fold, "metrics": metrics})
        if metrics["ACER"] < best_acer:
            best_acer = metrics["ACER"]
            best_state = {k: v.cpu() for k, v in net.state_dict().items()}

    summary = {
        "mean_APCER": round(float(np.mean([f["metrics"]["APCER"] for f in fold_reports])), 4),
        "mean_APCER_print": round(float(np.mean([f["metrics"]["APCER_print"] for f in fold_reports])), 4),
        "mean_APCER_replay": round(float(np.mean([f["metrics"]["APCER_replay"] for f in fold_reports])), 4),
        "mean_BPCER": round(float(np.mean([f["metrics"]["BPCER"] for f in fold_reports])), 4),
        "mean_ACER": round(float(np.mean([f["metrics"]["ACER"] for f in fold_reports])), 4),
        "folds": fold_reports,
    }
    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 5-fold report to {report_path}")

    if best_state is not None:
        export_net = build_model().cpu()
        export_net.load_state_dict(best_state)
        export_net.eval()
        out_onnx = Path(args.export_onnx)
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.randn(1, 3, 128, 128)
        torch.onnx.export(
            export_net,
            dummy,
            str(out_onnx),
            input_names=["input"],
            output_names=["logits"],
            opset_version=13,
        )
        print(f"Exported best fold MobileNetV3-Small ONNX to {out_onnx} (ACER={best_acer:.4f})")


if __name__ == "__main__":
    main()
