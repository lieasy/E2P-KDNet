from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src.ecg_pcg.lgc2_pytorch import PCGOnlyLGC2NetTorch, PCGOnlyRes2NetDenseTorch, lgc2_ensemble_logits

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class HFrEFLGC2Dataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, split: str, mmap_mode: str | None = "r") -> None:
        self.root = root
        self.split = split
        self.x = np.load(root / "segments" / f"{split}_x.npy", mmap_mode=mmap_mode)
        self.labels = np.load(root / "segments" / f"{split}_labels.npy", mmap_mode=mmap_mode)
        with (root / "manifests" / f"{split}.csv").open(newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "x": np.array(self.x[index], copy=True),
            "label": int(self.labels[index]),
            "subject_id": row["subject_id"],
            "segment_id": row["segment_id"],
        }


class AugmentDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, noise_std: float, max_shift: int, scale_std: float) -> None:
        self.dataset = dataset
        self.noise_std = noise_std
        self.max_shift = max_shift
        self.scale_std = scale_std

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[index])
        x = item["x"]
        if self.max_shift > 0:
            x = np.roll(x, random.randint(-self.max_shift, self.max_shift), axis=-1).copy()
        if self.scale_std > 0:
            scale = np.random.normal(1.0, self.scale_std, size=(1, x.shape[1], 1)).astype(np.float32)
            x = x * scale
        if self.noise_std > 0:
            x = x + np.random.normal(0, self.noise_std, x.shape).astype(np.float32)
        item["x"] = x.astype(np.float32)
        return item


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        log(f"requested device={device}, but CUDA is not available; falling back to cpu")
        return torch.device("cpu")
    return torch.device(device)


def cv_splits(test_fold: int, val_strategy: str) -> tuple[list[str], str | None, str]:
    test = f"fold_{test_fold}"
    if val_strategy == "next":
        val = f"fold_{(test_fold + 1) % 5}"
        train = [f"fold_{i}" for i in range(5) if f"fold_{i}" not in {test, val}]
        return train, val, test
    train = [f"fold_{i}" for i in range(5) if f"fold_{i}" != test]
    return train, None, test


def labels_from_dataset(dataset: torch.utils.data.Dataset) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([labels_from_dataset(d) for d in dataset.datasets])
    if isinstance(dataset, AugmentDataset):
        return labels_from_dataset(dataset.dataset)
    if isinstance(dataset, HFrEFLGC2Dataset):
        return np.asarray(dataset.labels, dtype=np.int64)
    raise TypeError(type(dataset))


def make_sampler(dataset: torch.utils.data.Dataset) -> WeightedRandomSampler:
    labels = labels_from_dataset(dataset)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = 1.0 / np.maximum(counts[labels], 1.0)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)


def class_weights(labels: np.ndarray, device: torch.device, positive_weight_scale: float) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(2.0 * counts, 1.0)
    weights[1] *= positive_weight_scale
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loader(dataset: torch.utils.data.Dataset, args: argparse.Namespace, shuffle: bool, sampler: WeightedRandomSampler | None = None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_model(args: argparse.Namespace) -> nn.Module:
    if args.architecture == "res2net_dense":
        return PCGOnlyRes2NetDenseTorch(
            base_channels=args.base_channels,
            blocks=args.blocks,
            dropout=args.dropout,
            groups=args.groups,
            heads=args.heads,
            attention_tokens=args.attention_tokens,
            locations=4,
            scales=args.res2net_scales,
            max_channels=args.max_channels,
        )
    return PCGOnlyLGC2NetTorch(
        base_channels=args.base_channels,
        blocks=args.blocks,
        dropout=args.dropout,
        groups=args.groups,
        heads=args.heads,
        attention_tokens=args.attention_tokens,
        locations=4,
    )


def head_loss(outputs: list[torch.Tensor], labels: torch.Tensor, weights: torch.Tensor | None, args: argparse.Namespace) -> torch.Tensor:
    losses = []
    for logits in outputs:
        losses.append(
            F.cross_entropy(
                logits,
                labels,
                weight=weights if args.loss == "weighted_ce" else None,
                label_smoothing=args.label_smoothing,
            )
        )
    return torch.stack(losses).mean()


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    tn = float(((y_pred == 0) & (y_true == 0)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())
    sens = tp / max(tp + fn, 1.0)
    spec = tn / max(tn + fp, 1.0)
    uar = 0.5 * (sens + spec)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
    return {"acc": acc, "sens": sens, "spec": spec, "uar": uar, "macc": uar, "f1": f1}


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    wins = 0.0
    for value in pos:
        wins += float((value > neg).sum())
        wins += 0.5 * float((value == neg).sum())
    return wins / float(len(pos) * len(neg))


def collect(model: nn.Module, loader: DataLoader, device: torch.device, args: argparse.Namespace, weights: torch.Tensor | None) -> dict[str, Any]:
    model.eval()
    probs: list[np.ndarray] = []
    margins: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    subjects: list[str] = []
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device).float()
            y = batch["label"].to(device).long()
            outputs = model(x)
            logits = lgc2_ensemble_logits(outputs)
            loss = head_loss(outputs, y, weights, args)
            loss_sum += float(loss.item()) * y.shape[0]
            count += y.shape[0]
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
            margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            labels.append(y.cpu().numpy())
            subjects.extend(batch["subject_id"])
    return {
        "probs": np.concatenate(probs),
        "margins": np.concatenate(margins).astype(np.float64),
        "labels": np.concatenate(labels).astype(np.int64),
        "subjects": subjects,
        "loss": loss_sum / max(count, 1),
        "count": float(count),
    }


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def aggregate_values(values: list[float], mode: str, topk_fraction: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if mode == "mean":
        return float(arr.mean())
    if mode == "median":
        return float(np.median(arr))
    if mode == "max":
        return float(arr.max())
    if mode == "topk_mean":
        k = max(1, int(np.ceil(arr.size * topk_fraction)))
        return float(np.sort(arr)[-k:].mean())
    if mode == "trimmed_mean":
        if arr.size < 5:
            return float(arr.mean())
        lo = int(np.floor(arr.size * 0.1))
        hi = int(np.ceil(arr.size * 0.9))
        trimmed = np.sort(arr)[lo:hi]
        return float(trimmed.mean()) if trimmed.size else float(arr.mean())
    raise ValueError(mode)


def window_scores(outputs: dict[str, Any], calibration: dict[str, float] | None = None) -> np.ndarray:
    if calibration and calibration.get("type") == "platt":
        scale = float(calibration["scale"])
        bias = float(calibration["bias"])
        return sigmoid_np(scale * outputs["margins"] + bias)
    return outputs["probs"][:, 1].astype(np.float64)


def subject_arrays(
    outputs: dict[str, Any],
    args: argparse.Namespace,
    calibration: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    grouped_scores: dict[str, list[float]] = defaultdict(list)
    grouped_margins: dict[str, list[float]] = defaultdict(list)
    grouped_y: dict[str, int] = {}
    raw_scores = outputs["probs"][:, 1].astype(np.float64)
    margins = outputs["margins"].astype(np.float64)
    for score, margin, label, subject in zip(raw_scores, margins, outputs["labels"], outputs["subjects"]):
        grouped_scores[subject].append(float(score))
        grouped_margins[subject].append(float(margin))
        grouped_y[subject] = int(label)

    y_true: list[int] = []
    y_score: list[float] = []
    for subject in grouped_scores:
        y_true.append(grouped_y[subject])
        if calibration and calibration.get("type") == "platt":
            margin = aggregate_values(grouped_margins[subject], args.subject_aggregation, args.topk_fraction)
            y_score.append(float(sigmoid_np(np.asarray([float(calibration["scale"]) * margin + float(calibration["bias"])]))[0]))
        else:
            y_score.append(aggregate_values(grouped_scores[subject], args.subject_aggregation, args.topk_fraction))
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_score, dtype=np.float64)


def fit_subject_platt(outputs: dict[str, Any], args: argparse.Namespace) -> dict[str, float]:
    grouped_margins: dict[str, list[float]] = defaultdict(list)
    grouped_y: dict[str, int] = {}
    for margin, label, subject in zip(outputs["margins"], outputs["labels"], outputs["subjects"]):
        grouped_margins[subject].append(float(margin))
        grouped_y[subject] = int(label)
    x = np.asarray([aggregate_values(grouped_margins[s], args.subject_aggregation, args.topk_fraction) for s in grouped_margins], dtype=np.float32)
    y = np.asarray([grouped_y[s] for s in grouped_margins], dtype=np.float32)
    if len(np.unique(y)) < 2:
        return {"type": "none", "scale": 1.0, "bias": 0.0}

    device = torch.device("cpu")
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    log_scale = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
    bias = torch.nn.Parameter(torch.tensor(float(np.log((y.mean() + 1e-4) / (1.0 - y.mean() + 1e-4))), dtype=torch.float32, device=device))
    opt = torch.optim.Adam([log_scale, bias], lr=0.05)
    for _ in range(args.calibration_iters):
        opt.zero_grad()
        scale = torch.exp(log_scale)
        logits = scale * xt + bias
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        loss.backward()
        opt.step()
    return {"type": "platt", "scale": float(torch.exp(log_scale).item()), "bias": float(bias.item())}


def make_calibration(outputs: dict[str, Any], args: argparse.Namespace) -> dict[str, float]:
    if args.calibration == "platt_subject":
        return fit_subject_platt(outputs, args)
    return {"type": "none", "scale": 1.0, "bias": 0.0}


def metrics_from_outputs(
    outputs: dict[str, Any],
    threshold: float,
    args: argparse.Namespace,
    calibration: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    scores = window_scores(outputs, calibration)
    labels = outputs["labels"]
    window_pred = (scores >= threshold).astype(np.int64)
    window = binary_metrics(labels, window_pred)
    window["auc"] = binary_auc(labels, scores)
    window["loss"] = outputs["loss"]
    window["windows"] = outputs["count"]
    window["threshold"] = threshold

    y_true, y_score = subject_arrays(outputs, args, calibration)
    y_pred = (y_score >= threshold).astype(np.int64)
    subject = binary_metrics(y_true, y_pred)
    subject["auc"] = binary_auc(y_true, y_score)
    subject["subjects"] = float(len(y_true))
    subject["threshold"] = threshold
    subject["mean_pos_prob"] = float(np.mean(y_score)) if len(y_score) else 0.0
    return {"window": window, "subject": subject}


def candidate_thresholds(args: argparse.Namespace) -> np.ndarray:
    return np.linspace(args.threshold_min, args.threshold_max, args.threshold_steps)


def select_threshold(
    outputs: dict[str, Any],
    args: argparse.Namespace,
    calibration: dict[str, float] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    if args.threshold_mode == "fixed":
        metrics = metrics_from_outputs(outputs, args.fixed_threshold, args, calibration)
        return args.fixed_threshold, metrics
    best_threshold = args.fixed_threshold
    best_metrics = metrics_from_outputs(outputs, best_threshold, args, calibration)
    best_score = -1e9
    fallback_threshold = best_threshold
    fallback_metrics = best_metrics
    fallback_score = fallback_metrics["subject"]["uar"]
    for threshold in candidate_thresholds(args):
        metrics = metrics_from_outputs(outputs, float(threshold), args, calibration)
        subject = metrics["subject"]
        uar = subject["uar"]
        if uar > fallback_score:
            fallback_threshold = float(threshold)
            fallback_metrics = metrics
            fallback_score = uar
        if args.threshold_mode == "val_subject":
            score = uar
        elif args.threshold_mode == "val_subject_spec_floor":
            if subject["spec"] < args.min_val_spec:
                continue
            score = uar + args.spec_tiebreak * subject["spec"]
        elif args.threshold_mode == "val_subject_sens_floor":
            if subject["sens"] < args.min_val_sens:
                continue
            score = uar + args.spec_tiebreak * subject["spec"]
        elif args.threshold_mode == "val_subject_spec_penalty":
            score = uar - args.spec_penalty * max(args.min_val_spec - subject["spec"], 0.0)
        elif args.threshold_mode == "val_subject_balanced_floor":
            if subject["spec"] < args.min_val_spec or subject["sens"] < args.min_val_sens:
                continue
            score = uar - args.balance_penalty * abs(subject["sens"] - subject["spec"])
        elif args.threshold_mode == "val_subject_spec_sens_penalty":
            score = uar
            score -= args.spec_penalty * max(args.min_val_spec - subject["spec"], 0.0)
            score -= args.sens_penalty * max(args.min_val_sens - subject["sens"], 0.0)
            score -= args.balance_penalty * abs(subject["sens"] - subject["spec"])
        else:
            raise ValueError(args.threshold_mode)
        if score > best_score:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_score = score
    if best_score <= -1e8:
        return fallback_threshold, fallback_metrics
    return best_threshold, best_metrics


def checkpoint_score(metrics: dict[str, dict[str, float]], args: argparse.Namespace) -> float:
    subject = metrics["subject"]
    if args.selection_metric == "uar":
        return subject["uar"]
    if args.selection_metric == "uar_auc":
        return subject["uar"] + args.auc_tiebreak * subject.get("auc", 0.0)
    if args.selection_metric == "uar_spec":
        return subject["uar"] + args.spec_tiebreak * subject.get("spec", 0.0)
    if args.selection_metric == "uar_sens":
        return subject["uar"] + args.spec_tiebreak * subject.get("sens", 0.0)
    if args.selection_metric == "robust":
        return (
            subject["uar"]
            + args.auc_tiebreak * subject.get("auc", 0.0)
            - args.spec_penalty * max(args.min_val_spec - subject.get("spec", 0.0), 0.0)
            - args.sens_penalty * max(args.min_val_sens - subject.get("sens", 0.0), 0.0)
            - args.balance_penalty * abs(subject.get("sens", 0.0) - subject.get("spec", 0.0))
        )
    raise ValueError(args.selection_metric)


def flatten(prefix: str, nested: dict[str, dict[str, float]]) -> dict[str, float]:
    return {f"{prefix}_{level}_{key}": value for level, metrics in nested.items() for key, value in metrics.items()}


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_history(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def train_one_fold(args: argparse.Namespace, fold: int) -> Path:
    device = resolve_device(args.device)
    train_names, val_name, test_name = cv_splits(fold, args.val_strategy)
    train_base = ConcatDataset([HFrEFLGC2Dataset(args.data_root, name) for name in train_names])
    train_dataset: torch.utils.data.Dataset = AugmentDataset(train_base, args.noise_std, args.max_shift, args.scale_std) if args.augment else train_base
    val_dataset = HFrEFLGC2Dataset(args.data_root, val_name) if val_name is not None else None
    test_dataset = HFrEFLGC2Dataset(args.data_root, test_name)
    community_dataset = HFrEFLGC2Dataset(args.data_root, "community")

    sampler = make_sampler(train_base) if args.balanced_sampler else None
    train_loader = make_loader(train_dataset, args, True, sampler)
    val_loader = make_loader(val_dataset, args, False) if val_dataset is not None else None
    labels = labels_from_dataset(train_base)
    weights = class_weights(labels, device, args.positive_weight_scale) if args.loss == "weighted_ce" else None

    model = make_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=args.plateau_patience, factor=0.5, min_lr=args.min_lr)

    fold_dir = args.output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_path = fold_dir / "best_pcg_only.pt"
    history: list[dict[str, float]] = []
    best_score = -1.0
    no_improve = 0
    log(f"fold={fold} train={train_names} val={val_name} test={test_name} device={device}")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        loss_sum = 0.0
        count = 0
        iterator = tqdm(train_loader, desc=f"fold {fold} PCG {epoch}/{args.epochs}", leave=False) if tqdm is not None and args.progress else train_loader
        for batch in iterator:
            x = batch["x"].to(device).float()
            y = batch["label"].to(device).long()
            outputs = model(x)
            loss = head_loss(outputs, y, weights, args)
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            loss_sum += float(loss.item()) * y.shape[0]
            count += y.shape[0]
            if tqdm is not None and args.progress:
                iterator.set_postfix(loss=f"{loss_sum / max(count, 1):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        train_loss = loss_sum / max(count, 1)
        if val_loader is not None:
            val_outputs = collect(model, val_loader, device, args, weights)
            calibration = make_calibration(val_outputs, args)
            threshold, val_metrics = select_threshold(val_outputs, args, calibration)
            score = checkpoint_score(val_metrics, args)
        else:
            threshold = args.fixed_threshold
            calibration = {"type": "none", "scale": 1.0, "bias": 0.0}
            val_metrics = {"subject": {"uar": -train_loss, "sens": 0.0, "spec": 0.0, "threshold": threshold}, "window": {}}
            score = -train_loss
        scheduler.step(score)
        row = {"epoch": float(epoch), "train_loss": train_loss, "threshold": threshold, "lr": optimizer.param_groups[0]["lr"], "epoch_sec": time.time() - start}
        row.update(flatten("val", val_metrics))
        history.append(row)
        log(
            f"fold={fold} epoch={epoch} loss={train_loss:.4f} score={score:.4f} "
            f"val_uar={val_metrics['subject'].get('uar', 0.0):.4f} val_auc={val_metrics['subject'].get('auc', 0.0):.4f} "
            f"val_sens={val_metrics['subject'].get('sens', 0.0):.4f} val_spec={val_metrics['subject'].get('spec', 0.0):.4f} "
            f"thr={threshold:.3f} calib={calibration.get('type', 'none')}"
        )
        if score > best_score:
            best_score = score
            no_improve = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "threshold": threshold,
                    "calibration": calibration,
                    "args": serializable_args(args),
                    "fold": fold,
                    "score": score,
                },
                best_path,
            )
        else:
            no_improve += 1
            if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                break

    save_history(fold_dir / "history.csv", history)
    evaluate_fold(args, fold, best_path, test_dataset, community_dataset, weights)
    return best_path


def evaluate_fold(
    args: argparse.Namespace,
    fold: int,
    ckpt_path: Path,
    test_dataset: HFrEFLGC2Dataset,
    community_dataset: HFrEFLGC2Dataset,
    weights: torch.Tensor | None,
) -> None:
    device = resolve_device(args.device)
    model = make_model(args).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    threshold = float(state["threshold"])
    calibration = state.get("calibration", {"type": "none", "scale": 1.0, "bias": 0.0})
    test_loader = make_loader(test_dataset, args, False)
    community_loader = make_loader(community_dataset, args, False)
    results = {
        "threshold": threshold,
        "calibration": calibration,
        "test_fold": fold,
        "fold_test": metrics_from_outputs(collect(model, test_loader, device, args, weights), threshold, args, calibration),
        "community": metrics_from_outputs(collect(model, community_loader, device, args, weights), threshold, args, calibration),
    }
    save_json(ckpt_path.parent / "metrics.json", results)
    print(json.dumps(results, indent=2))


def summarize(args: argparse.Namespace) -> None:
    rows: list[dict[str, float]] = []
    for fold in args.folds:
        path = args.output_dir / f"fold_{fold}" / "metrics.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        flat = {"fold": float(fold)}
        flat.update(flatten("fold_test", obj["fold_test"]))
        flat.update(flatten("community", obj["community"]))
        rows.append(flat)
    if not rows:
        return
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "fold"}
    save_json(args.output_dir / "summary.json", {"folds": len(rows), "mean": mean})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HFrEF four-location PCG-only PyTorch LGC2-style baseline.")
    parser.add_argument("--data-root", type=Path, default=Path("processed/hfref_lgc2_2000hz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_hfref_pcg_only_pytorch"))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-strategy", choices=["next", "none"], default="next")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--loss", choices=["ce", "weighted_ce"], default="ce")
    parser.add_argument("--positive-weight-scale", type=float, default=0.75)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--noise-std", type=float, default=0.003)
    parser.add_argument("--max-shift", type=int, default=64)
    parser.add_argument("--scale-std", type=float, default=0.05)
    parser.add_argument("--architecture", choices=["simple", "res2net_dense"], default="simple")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--attention-tokens", type=int, default=160)
    parser.add_argument("--res2net-scales", type=int, default=4)
    parser.add_argument("--max-channels", type=int, default=128)
    parser.add_argument(
        "--threshold-mode",
        choices=[
            "fixed",
            "val_subject",
            "val_subject_spec_floor",
            "val_subject_spec_penalty",
            "val_subject_balanced_floor",
            "val_subject_spec_sens_penalty",
        ],
        default="val_subject_spec_floor",
    )
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--threshold-min", type=float, default=0.01)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-steps", type=int, default=95)
    parser.add_argument("--min-val-spec", type=float, default=0.80)
    parser.add_argument("--min-val-sens", type=float, default=0.65)
    parser.add_argument("--spec-tiebreak", type=float, default=0.01)
    parser.add_argument("--spec-penalty", type=float, default=0.15)
    parser.add_argument("--sens-penalty", type=float, default=0.10)
    parser.add_argument("--balance-penalty", type=float, default=0.05)
    parser.add_argument("--selection-metric", choices=["uar", "uar_auc", "uar_spec", "robust"], default="uar")
    parser.add_argument("--auc-tiebreak", type=float, default=0.03)
    parser.add_argument("--calibration", choices=["none", "platt_subject"], default="none")
    parser.add_argument("--calibration-iters", type=int, default=50)
    parser.add_argument("--subject-aggregation", choices=["mean", "median", "max", "topk_mean", "trimmed_mean"], default="mean")
    parser.add_argument("--topk-fraction", type=float, default=0.35)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--plateau-patience", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=22)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        train_one_fold(args, int(fold))
    summarize(args)


if __name__ == "__main__":
    main()
