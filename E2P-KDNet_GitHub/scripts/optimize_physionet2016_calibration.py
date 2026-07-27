from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.train_missing_ecg_lgc2 import LGC2Dataset, binary_auc, binary_metrics, make_loader, make_model, resolve_device, save_json
from src.ecg_pcg.lgc2_pytorch import lgc2_ensemble_logits


CONFIGS = []
for aggregation in ("mean", "median", "trimmed_mean", "top20_mean", "top30_mean", "p75", "p90", "max"):
    for normalization in ("none", "val_minmax"):
        for threshold in np.arange(0.05, 0.951, 0.01):
            CONFIGS.append((aggregation, normalization, float(round(threshold, 4))))


def find_checkpoint(root: Path) -> Path:
    for name in ("best_distill.pt", "best_pcg.pt", "best_teacher.pt", "best_ecg.pt"):
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No compatible checkpoint under {root}")


def load_model(root: Path, device: torch.device) -> tuple[nn.Module, argparse.Namespace]:
    ckpt = find_checkpoint(root)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    args = argparse.Namespace(**state.get("args", {}))
    dataset = state.get("dataset", "physionet2016")
    mode = state.get("mode", "pcg")
    locations = 1 if dataset == "physionet2016" else 4
    model = make_model(mode if mode in {"teacher", "ecg"} else "pcg", args, locations).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, args


def collect_raw(model: nn.Module, dataset: LGC2Dataset, loader_args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    loader = make_loader(dataset, loader_args, False)
    grouped_scores: dict[str, list[float]] = defaultdict(list)
    grouped_labels: dict[str, int] = {}
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device).float()
            logits = lgc2_ensemble_logits(model(x))
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            labels = batch["label"].cpu().numpy()
            for group, score, label in zip(batch["group_id"], probs, labels):
                grouped_scores[str(group)].append(float(score))
                grouped_labels[str(group)] = int(label)
    groups = sorted(grouped_labels)
    return {"groups": groups, "labels": np.asarray([grouped_labels[g] for g in groups], dtype=np.int64), "scores": grouped_scores}


def aggregate(values: list[float], mode: str) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "mean":
        return float(arr.mean())
    if mode == "median":
        return float(np.median(arr))
    if mode == "trimmed_mean":
        if arr.size < 5:
            return float(arr.mean())
        lo = int(np.floor(arr.size * 0.1))
        hi = int(np.ceil(arr.size * 0.9))
        trimmed = np.sort(arr)[lo:hi]
        return float(trimmed.mean()) if trimmed.size else float(arr.mean())
    if mode == "top20_mean":
        k = max(1, int(np.ceil(arr.size * 0.2)))
        return float(np.sort(arr)[-k:].mean())
    if mode == "top30_mean":
        k = max(1, int(np.ceil(arr.size * 0.3)))
        return float(np.sort(arr)[-k:].mean())
    if mode == "p75":
        return float(np.quantile(arr, 0.75))
    if mode == "p90":
        return float(np.quantile(arr, 0.90))
    if mode == "max":
        return float(arr.max())
    raise ValueError(mode)


def scores_from_raw(raw: dict[str, Any], aggregation: str) -> tuple[np.ndarray, np.ndarray]:
    labels = raw["labels"]
    scores = np.asarray([aggregate(raw["scores"][g], aggregation) for g in raw["groups"]], dtype=np.float64)
    return labels, scores


def normalize(val_scores: np.ndarray, scores: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return scores
    if mode == "val_minmax":
        lo = float(val_scores.min())
        hi = float(val_scores.max())
        if hi - lo < 1e-8:
            return np.full_like(scores, 0.5)
        return np.clip((scores - lo) / (hi - lo), 0.0, 1.0)
    raise ValueError(mode)


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(np.int64)
    out = binary_metrics(labels, pred)
    out["auc"] = binary_auc(labels, scores)
    out["records"] = float(len(labels))
    out["threshold"] = threshold
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PhysioNet2016 record-level post-hoc calibration for trained missing-ECG models.")
    parser.add_argument("--data-root", type=Path, default=Path("processed/physionet2016_training_a_lgc2_2000hz"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model, model_args = load_model(args.checkpoint_root, device)
    loader_args = argparse.Namespace(batch_size=args.batch_size, num_workers=args.num_workers)
    val_raw = collect_raw(model, LGC2Dataset(args.data_root, "val", "record_id"), loader_args, device)
    test_raw = collect_raw(model, LGC2Dataset(args.data_root, "test", "record_id"), loader_args, device)

    rows: list[dict[str, Any]] = []
    for aggregation, normalization, threshold in CONFIGS:
        val_labels, val_scores = scores_from_raw(val_raw, aggregation)
        test_labels, test_scores = scores_from_raw(test_raw, aggregation)
        val_reference = val_scores.copy()
        val_scores = normalize(val_reference, val_scores, normalization)
        test_scores = normalize(val_reference, test_scores, normalization)
        val_metrics = metrics(val_labels, val_scores, threshold)
        test_metrics = metrics(test_labels, test_scores, threshold)
        rows.append(
            {
                "aggregation": aggregation,
                "normalization": normalization,
                "threshold": threshold,
                "val_record_uar": val_metrics["uar"],
                "val_record_sens": val_metrics["sens"],
                "val_record_spec": val_metrics["spec"],
                "val_record_auc": val_metrics["auc"],
                "test_record_uar": test_metrics["uar"],
                "test_record_sens": test_metrics["sens"],
                "test_record_spec": test_metrics["spec"],
                "test_record_auc": test_metrics["auc"],
            }
        )
    # Select the operating configuration using validation data only. Python's
    # stable sort preserves the predefined CONFIGS order for exact ties.
    rows = sorted(rows, key=lambda row: (row["val_record_uar"], row["val_record_auc"]), reverse=True)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output_dir / "summary.json", rows)
    print(
        "Best calibration: "
        f"agg={rows[0]['aggregation']} norm={rows[0]['normalization']} thr={rows[0]['threshold']} "
        f"test_uar={rows[0]['test_record_uar']:.4f} sens={rows[0]['test_record_sens']:.4f} "
        f"spec={rows[0]['test_record_spec']:.4f} auc={rows[0]['test_record_auc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
