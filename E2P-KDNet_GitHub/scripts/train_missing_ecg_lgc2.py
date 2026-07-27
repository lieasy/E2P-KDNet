from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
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

from src.ecg_pcg.lgc2_pytorch import ECGOnlyLGC2NetTorch, LGC2NetTorch, PCGOnlyLGC2NetTorch, PCGOnlyRes2NetDenseTorch, lgc2_ensemble_logits

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


EXPERIMENT_DIR = {
    "teacher": "teacher_ecg_pcg",
    "ecg": "ecg_baseline",
    "pcg": "pcg_baseline",
    "distill": "pcg_student_distill",
}


class LGC2Dataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, split: str, group_key: str, mmap_mode: str | None = "r") -> None:
        self.root = root
        self.split = split
        self.group_key = group_key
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
            "group_id": row[self.group_key],
            "record_id": row.get("record_id", row[self.group_key]),
            "segment_id": row["segment_id"],
        }


class AugmentDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        noise_std: float,
        max_shift: int,
        scale_std: float = 0.0,
        time_mask_ratio: float = 0.0,
        time_mask_count: int = 0,
    ) -> None:
        self.dataset = dataset
        self.noise_std = noise_std
        self.max_shift = max_shift
        self.scale_std = scale_std
        self.time_mask_ratio = time_mask_ratio
        self.time_mask_count = time_mask_count

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[index])
        x = item["x"]
        if self.max_shift > 0:
            x = np.roll(x, random.randint(-self.max_shift, self.max_shift), axis=-1).copy()
        if self.scale_std > 0:
            scale = np.random.normal(1.0, self.scale_std, size=x.shape[:-1] + (1,)).astype(np.float32)
            x = (x * scale).astype(np.float32)
        if self.time_mask_ratio > 0 and self.time_mask_count > 0:
            width = max(1, int(x.shape[-1] * self.time_mask_ratio))
            for _ in range(self.time_mask_count):
                start = random.randint(0, max(x.shape[-1] - width, 0))
                x[..., start : start + width] = 0.0
        if self.noise_std > 0:
            x = (x + np.random.normal(0, self.noise_std, x.shape)).astype(np.float32)
        item["x"] = x.astype(np.float32)
        return item


class RecordBagDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, max_windows: int, seed: int = 2026) -> None:
        self.dataset = dataset
        self.max_windows = max(1, max_windows)
        self.seed = seed
        self.records = self._collect_records(dataset)

    def _collect_records(self, dataset: torch.utils.data.Dataset) -> list[dict[str, Any]]:
        if isinstance(dataset, ConcatDataset):
            records: list[dict[str, Any]] = []
            for sub in dataset.datasets:
                records.extend(self._collect_records(sub))
            return records
        if isinstance(dataset, AugmentDataset):
            return self._collect_records(dataset.dataset)
        if isinstance(dataset, LGC2Dataset):
            grouped: dict[str, list[int]] = defaultdict(list)
            grouped_label: dict[str, int] = {}
            for idx, row in enumerate(dataset.rows):
                group = row[dataset.group_key]
                grouped[group].append(idx)
                grouped_label[group] = int(dataset.labels[idx])
            return [
                {"dataset": dataset, "indices": indices, "label": grouped_label[group], "group_id": group}
                for group, indices in sorted(grouped.items())
            ]
        raise TypeError(type(dataset))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        indices = record["indices"]
        rng = np.random.default_rng(self.seed + index + random.randint(0, 1_000_000))
        if len(indices) >= self.max_windows:
            chosen = rng.choice(indices, size=self.max_windows, replace=False)
        else:
            chosen = rng.choice(indices, size=self.max_windows, replace=True)
        xs = [record["dataset"][int(idx)]["x"] for idx in chosen]
        return {
            "x": np.stack(xs).astype(np.float32),
            "label": int(record["label"]),
            "group_id": record["group_id"],
        }


def record_bag_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "x": torch.as_tensor(np.stack([item["x"] for item in batch]), dtype=torch.float32),
        "label": torch.as_tensor([item["label"] for item in batch], dtype=torch.long),
        "group_id": [item["group_id"] for item in batch],
    }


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


def selected_datasets(dataset: str) -> list[str]:
    return ["physionet2016", "hfref"] if dataset == "both" else [dataset]


def selected_modes(mode: str) -> list[str]:
    return ["teacher", "ecg", "pcg", "distill"] if mode == "all" else [mode]


def dataset_config(args: argparse.Namespace, dataset: str) -> dict[str, Any]:
    if dataset == "physionet2016":
        return {
            "root": args.physionet_root,
            "locations": 1,
            "group_key": "record_id",
            "train_splits": ["train"],
            "val_split": "val",
            "test_split": "test",
            "folds": [None],
        }
    return {
        "root": args.hfref_root,
        "locations": 4,
        "group_key": "subject_id",
        "folds": args.hfref_folds,
    }


def hfref_splits(test_fold: int) -> tuple[list[str], str, str]:
    test = f"fold_{test_fold}"
    val = f"fold_{(test_fold + 1) % 5}"
    train = [f"fold_{i}" for i in range(5) if f"fold_{i}" not in {test, val}]
    return train, val, test


def labels_from_dataset(dataset: torch.utils.data.Dataset) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([labels_from_dataset(d) for d in dataset.datasets])
    if isinstance(dataset, AugmentDataset):
        return labels_from_dataset(dataset.dataset)
    if isinstance(dataset, LGC2Dataset):
        return np.asarray(dataset.labels, dtype=np.int64)
    raise TypeError(type(dataset))


def sample_metadata(dataset: torch.utils.data.Dataset) -> list[tuple[int, str]]:
    if isinstance(dataset, ConcatDataset):
        meta: list[tuple[int, str]] = []
        for sub in dataset.datasets:
            meta.extend(sample_metadata(sub))
        return meta
    if isinstance(dataset, AugmentDataset):
        return sample_metadata(dataset.dataset)
    if isinstance(dataset, LGC2Dataset):
        return [(int(label), row[dataset.group_key]) for label, row in zip(dataset.labels, dataset.rows)]
    raise TypeError(type(dataset))


def make_sampler(dataset: torch.utils.data.Dataset, sampler_mode: str = "class") -> WeightedRandomSampler | None:
    if sampler_mode == "none":
        return None
    if sampler_mode == "class":
        labels = labels_from_dataset(dataset)
        counts = np.bincount(labels, minlength=2).astype(np.float64)
        weights = 1.0 / np.maximum(counts[labels], 1.0)
        return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)
    if sampler_mode == "record_class":
        meta = sample_metadata(dataset)
        class_counts = Counter(label for label, _group in meta)
        group_counts = Counter(group for _label, group in meta)
        weights = [
            1.0 / max(float(class_counts[label]), 1.0) / max(float(group_counts[group]), 1.0)
            for label, group in meta
        ]
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / max(weights.mean(), 1e-12)
        return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)
    raise ValueError(f"Unknown sampler mode: {sampler_mode}")


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {name: param.detach().clone() for name, param in model.state_dict().items() if torch.is_floating_point(param)}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for name, shadow_value in self.shadow.items():
            shadow_value.mul_(self.decay).add_(state[name].detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        state = model.state_dict()
        backup = {name: state[name].detach().clone() for name in self.shadow}
        state.update(self.shadow)
        model.load_state_dict(state)
        return backup

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        state = model.state_dict()
        state.update(backup)
        model.load_state_dict(state)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().clone() for name, value in self.shadow.items()}


def make_sampler_legacy(dataset: torch.utils.data.Dataset) -> WeightedRandomSampler:
    labels = labels_from_dataset(dataset)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = 1.0 / np.maximum(counts[labels], 1.0)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)


def class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(2.0 * counts, 1.0)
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


def make_record_loader(dataset: torch.utils.data.Dataset, args: argparse.Namespace) -> DataLoader:
    record_dataset = RecordBagDataset(dataset, args.record_max_windows, args.seed)
    return DataLoader(
        record_dataset,
        batch_size=args.record_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=record_bag_collate,
    )


def make_model(mode: str, args: argparse.Namespace, locations: int) -> nn.Module:
    if mode == "teacher":
        return LGC2NetTorch(
            args.base_channels,
            args.blocks,
            args.dropout,
            args.groups,
            args.heads,
            args.attention_tokens,
            locations=locations,
        )
    if mode == "ecg":
        return ECGOnlyLGC2NetTorch(
            base_channels=args.base_channels,
            blocks=args.blocks,
            dropout=args.dropout,
            groups=args.groups,
            heads=args.heads,
            attention_tokens=args.attention_tokens,
            locations=locations,
        )
    if args.pcg_architecture == "res2net_dense":
        return PCGOnlyRes2NetDenseTorch(
            base_channels=args.base_channels,
            blocks=args.blocks,
            dropout=args.dropout,
            groups=args.groups,
            heads=args.heads,
            attention_tokens=args.attention_tokens,
            locations=locations,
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
        locations=locations,
    )


def head_loss(outputs: list[torch.Tensor], labels: torch.Tensor, weights: torch.Tensor | None, args: argparse.Namespace) -> torch.Tensor:
    losses = []
    for logits in outputs:
        losses.append(F.cross_entropy(logits, labels, weight=weights if args.loss == "weighted_ce" else None, label_smoothing=args.label_smoothing))
    return torch.stack(losses).mean()


def distill_alpha(epoch: int, args: argparse.Namespace) -> float:
    if args.kd_alpha_schedule == "constant":
        return args.kd_alpha
    if args.kd_alpha_schedule == "warmup":
        warmup = max(args.kd_warmup_epochs, 1)
        return args.kd_alpha * min(epoch / warmup, 1.0)
    if args.kd_alpha_schedule == "decay":
        total = max(args.epochs - 1, 1)
        progress = min(max((epoch - 1) / total, 0.0), 1.0)
        return args.kd_alpha_final + (args.kd_alpha - args.kd_alpha_final) * (1.0 - progress)
    raise ValueError(args.kd_alpha_schedule)


def distill_loss(
    student_outputs: list[torch.Tensor],
    teacher_outputs: list[torch.Tensor],
    labels: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    student_logits = lgc2_ensemble_logits(student_outputs)
    teacher_logits = lgc2_ensemble_logits(teacher_outputs)
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits, dim=1)
        teacher_conf, teacher_pred = teacher_probs.max(dim=1)
        mask = torch.ones_like(labels, dtype=torch.bool)
        if args.distill_filter in {"confidence", "correct_confident"}:
            mask &= teacher_conf >= args.teacher_min_confidence
        if args.distill_filter in {"correct", "correct_confident"}:
            mask &= teacher_pred == labels
        keep = int(mask.sum().item())
        stats = {
            "kd_keep_rate": float(mask.float().mean().item()),
            "teacher_conf": float(teacher_conf.mean().item()),
            "teacher_batch_acc": float((teacher_pred == labels).float().mean().item()),
        }
    if keep == 0:
        return student_logits.sum() * 0.0, stats
    student_logits = student_logits[mask]
    teacher_logits = teacher_logits[mask]
    labels = labels[mask]
    with torch.no_grad():
        teacher_target = F.softmax(teacher_logits / args.temperature, dim=1)
        if args.teacher_label_blend > 0:
            hard_target = F.one_hot(labels, num_classes=teacher_target.shape[1]).float()
            teacher_target = (1.0 - args.teacher_label_blend) * teacher_target + args.teacher_label_blend * hard_target
            teacher_target = teacher_target / teacher_target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    if args.distill_loss == "jsd":
        eps = 1e-8
        p = F.softmax(student_logits / args.temperature, dim=1)
        q = teacher_target
        m = 0.5 * (p + q)
        loss = 0.5 * (F.kl_div(torch.log(p + eps), m, reduction="batchmean") + F.kl_div(torch.log(q + eps), m, reduction="batchmean")) * (args.temperature**2)
        return loss, stats
    loss = F.kl_div(
        F.log_softmax(student_logits / args.temperature, dim=1),
        teacher_target,
        reduction="batchmean",
    ) * (args.temperature**2)
    return loss, stats


def forward_outputs_features(model: nn.Module, x: torch.Tensor, need_features: bool) -> tuple[list[torch.Tensor], dict[str, torch.Tensor] | None]:
    if need_features and hasattr(model, "forward_with_features"):
        outputs, features = model.forward_with_features(x)
        return outputs, features
    return model(x), None


def feature_vector(features: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    value = features[key]
    if key == "locations":
        value = value.flatten(1, 2)
    pooled = torch.cat([value.mean(dim=-1), value.amax(dim=-1)], dim=1)
    return F.normalize(pooled, dim=1)


def relational_feature_loss(
    student_features: dict[str, torch.Tensor] | None,
    teacher_features: dict[str, torch.Tensor] | None,
    args: argparse.Namespace,
) -> torch.Tensor:
    if student_features is None or teacher_features is None or args.feature_distill_alpha <= 0:
        if student_features:
            return next(iter(student_features.values())).new_tensor(0.0)
        return torch.tensor(0.0)
    losses: list[torch.Tensor] = []
    for key in ("global", "shared", "locations"):
        if key not in student_features or key not in teacher_features:
            continue
        student_vec = feature_vector(student_features, key)
        teacher_vec = feature_vector(teacher_features, key)
        losses.append(F.mse_loss(student_vec @ student_vec.t(), teacher_vec @ teacher_vec.t()))
    if not losses:
        return next(iter(student_features.values())).new_tensor(0.0)
    return torch.stack(losses).mean()


def head_distill_loss(student_outputs: list[torch.Tensor], teacher_outputs: list[torch.Tensor], args: argparse.Namespace) -> torch.Tensor:
    if args.head_distill_alpha <= 0:
        return student_outputs[0].new_tensor(0.0)
    head_count = min(len(student_outputs), len(teacher_outputs))
    losses = []
    for idx in range(head_count):
        target = F.softmax(teacher_outputs[idx] / args.temperature, dim=1)
        losses.append(
            F.kl_div(
                F.log_softmax(student_outputs[idx] / args.temperature, dim=1),
                target,
                reduction="batchmean",
            )
            * (args.temperature**2)
        )
    return torch.stack(losses).mean() if losses else student_outputs[0].new_tensor(0.0)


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
    labels: list[np.ndarray] = []
    groups: list[str] = []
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
            labels.append(y.cpu().numpy())
            groups.extend(batch["group_id"])
    return {"probs": np.concatenate(probs), "labels": np.concatenate(labels).astype(np.int64), "groups": groups, "loss": loss_sum / max(count, 1), "count": float(count)}


def metrics_from_outputs(outputs: dict[str, Any], threshold: float, group_name: str) -> dict[str, dict[str, float]]:
    probs = outputs["probs"]
    labels = outputs["labels"]
    window_pred = (probs[:, 1] >= threshold).astype(np.int64)
    window = binary_metrics(labels, window_pred)
    window["auc"] = binary_auc(labels, probs[:, 1])
    window["loss"] = outputs["loss"]
    window["windows"] = outputs["count"]
    window["threshold"] = threshold

    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    grouped_y: dict[str, int] = {}
    for prob, label, group in zip(probs, labels, outputs["groups"]):
        grouped[group].append(prob)
        grouped_y[group] = int(label)
    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    for group, values in grouped.items():
        mean_prob = np.stack(values).mean(axis=0)
        y_true.append(grouped_y[group])
        y_score.append(float(mean_prob[1]))
        y_pred.append(int(mean_prob[1] >= threshold))
    group_metrics = binary_metrics(np.asarray(y_true), np.asarray(y_pred))
    group_metrics["auc"] = binary_auc(np.asarray(y_true), np.asarray(y_score))
    group_metrics[f"{group_name}s"] = float(len(y_true))
    group_metrics["threshold"] = threshold
    return {"window": window, group_name: group_metrics}


def calibrate(model: nn.Module, loader: DataLoader, device: torch.device, args: argparse.Namespace, weights: torch.Tensor | None, group_name: str) -> tuple[float, dict[str, dict[str, float]]]:
    outputs = collect(model, loader, device, args, weights)
    if args.threshold_mode == "fixed":
        return args.fixed_threshold, metrics_from_outputs(outputs, args.fixed_threshold, group_name)
    best_threshold = args.fixed_threshold
    best_metrics = metrics_from_outputs(outputs, best_threshold, group_name)
    best_score = best_metrics[group_name]["uar"]
    for threshold in np.linspace(args.threshold_min, args.threshold_max, args.threshold_steps):
        metrics = metrics_from_outputs(outputs, float(threshold), group_name)
        score = metrics[group_name]["uar"]
        if score > best_score:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_score = score
    return best_threshold, best_metrics


def selection_score(metrics: dict[str, dict[str, float]], group_name: str, args: argparse.Namespace) -> float:
    group = metrics[group_name]
    window = metrics["window"]
    if args.selection_metric == "group_uar":
        return float(group["uar"])
    if args.selection_metric == "window_uar":
        return float(window["uar"])
    if args.selection_metric == "group_auc":
        return float(group["auc"])
    if args.selection_metric == "group_uar_auc":
        return 0.65 * float(group["uar"]) + 0.35 * float(group["auc"])
    if args.selection_metric == "balanced_gap_penalty":
        gap = abs(float(group["sens"]) - float(group["spec"]))
        return float(group["uar"]) - args.selection_gap_penalty * gap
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


def output_dir(args: argparse.Namespace, dataset: str, mode: str, fold: int | None) -> Path:
    base = args.output_root / dataset / EXPERIMENT_DIR[mode]
    return base / f"fold_{fold}" if fold is not None else base


def teacher_ckpt_path(args: argparse.Namespace, dataset: str, fold: int | None) -> Path:
    if getattr(args, "teacher_root", None):
        return Path(args.teacher_root) / "best_teacher.pt"
    return output_dir(args, dataset, "teacher", fold) / "best_teacher.pt"


def pcg_ckpt_path(args: argparse.Namespace, dataset: str, fold: int | None) -> Path:
    if getattr(args, "pcg_teacher_root", None):
        return Path(args.pcg_teacher_root) / "best_pcg.pt"
    return output_dir(args, dataset, "pcg", fold) / "best_pcg.pt"


def ecg_ckpt_path(args: argparse.Namespace, dataset: str, fold: int | None) -> Path:
    if getattr(args, "ecg_teacher_root", None):
        return Path(args.ecg_teacher_root) / "best_ecg.pt"
    return output_dir(args, dataset, "ecg", fold) / "best_ecg.pt"


def student_init_pcg_ckpt_path(args: argparse.Namespace, dataset: str, fold: int | None) -> Path:
    if getattr(args, "student_init_root", None):
        root = Path(args.student_init_root)
        for name in ("best_distill.pt", "best_pcg.pt"):
            path = root / name
            if path.exists():
                return path
        raise SystemExit(f"No best_distill.pt or best_pcg.pt under --student-init-root: {root}")
    if getattr(args, "student_init_pcg_root", None):
        return Path(args.student_init_pcg_root) / "best_pcg.pt"
    return pcg_ckpt_path(args, dataset, fold)


def load_frozen_checkpoint_model(path: Path, mode: str, locations: int, device: torch.device) -> nn.Module:
    if not path.exists():
        raise SystemExit(f"Checkpoint is required but missing: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    ckpt_args = argparse.Namespace(**state.get("args", {}))
    model = make_model(mode, ckpt_args, locations).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def blend_logits(outputs_a: list[torch.Tensor], outputs_b: list[torch.Tensor], weight_a: float) -> list[torch.Tensor]:
    logits_a = lgc2_ensemble_logits(outputs_a)
    logits_b = lgc2_ensemble_logits(outputs_b)
    logits = weight_a * logits_a + (1.0 - weight_a) * logits_b
    return [logits]


def train_run(args: argparse.Namespace, dataset: str, mode: str, fold: int | None) -> Path:
    cfg = dataset_config(args, dataset)
    root = Path(cfg["root"])
    locations = int(cfg["locations"])
    group_name = "record" if dataset == "physionet2016" else "subject"
    group_key = str(cfg["group_key"])
    if dataset == "hfref":
        train_splits, val_split, test_split = hfref_splits(int(fold))
    else:
        train_splits, val_split, test_split = cfg["train_splits"], cfg["val_split"], cfg["test_split"]

    device = resolve_device(args.device)
    train_base = ConcatDataset([LGC2Dataset(root, split, group_key) for split in train_splits])
    train_dataset: torch.utils.data.Dataset = (
        AugmentDataset(train_base, args.noise_std, args.max_shift, args.scale_std, args.time_mask_ratio, args.time_mask_count)
        if args.augment
        else train_base
    )
    val_dataset = LGC2Dataset(root, val_split, group_key)
    test_dataset = LGC2Dataset(root, test_split, group_key)
    community_dataset = LGC2Dataset(root, "community", group_key) if dataset == "hfref" else None

    sampler_mode = args.sampler
    if args.balanced_sampler and sampler_mode == "none":
        sampler_mode = "class"
    sampler = make_sampler(train_base, sampler_mode)
    train_loader = make_loader(train_dataset, args, True, sampler)
    record_loader = make_record_loader(train_base, args) if args.record_loss_weight > 0 else None
    val_loader = make_loader(val_dataset, args, False)
    labels = labels_from_dataset(train_base)
    weights = class_weights(labels, device) if args.loss == "weighted_ce" else None

    model = make_model(mode if mode in {"teacher", "ecg"} else "pcg", args, locations).to(device)
    teacher: nn.Module | None = None
    teacher_ecg: nn.Module | None = None
    teacher_pcg: nn.Module | None = None
    if mode == "distill":
        if args.init_from_pcg or getattr(args, "student_init_root", None):
            pcg_ckpt = student_init_pcg_ckpt_path(args, dataset, fold)
            if not pcg_ckpt.exists():
                raise SystemExit(f"Student init checkpoint is required: {pcg_ckpt}")
            pcg_state = torch.load(pcg_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(pcg_state["model"])
            log(f"initialized distill student from checkpoint: {pcg_ckpt}")
        if args.distill_teacher_source == "teacher":
            teacher = load_frozen_checkpoint_model(teacher_ckpt_path(args, dataset, fold), "teacher", locations, device)
        elif args.distill_teacher_source == "ecg":
            teacher_ecg = load_frozen_checkpoint_model(ecg_ckpt_path(args, dataset, fold), "ecg", locations, device)
        elif args.distill_teacher_source == "late_fusion":
            teacher_ecg = load_frozen_checkpoint_model(ecg_ckpt_path(args, dataset, fold), "ecg", locations, device)
            teacher_pcg = load_frozen_checkpoint_model(pcg_ckpt_path(args, dataset, fold), "pcg", locations, device)
        else:
            raise ValueError(args.distill_teacher_source)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=args.plateau_patience, factor=0.5, min_lr=args.min_lr)
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    run_dir = output_dir(args, dataset, mode, fold)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / f"best_{mode}.pt"
    history: list[dict[str, float]] = []
    best_score = -1.0
    no_improve = 0
    log(f"dataset={dataset} mode={mode} fold={fold} train={train_splits} val={val_split} test={test_split} device={device}")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        loss_sum = 0.0
        hard_loss_sum = 0.0
        kd_loss_sum = 0.0
        kd_keep_sum = 0.0
        teacher_acc_sum = 0.0
        teacher_conf_sum = 0.0
        record_loss_sum = 0.0
        head_kd_loss_sum = 0.0
        feature_kd_loss_sum = 0.0
        record_count = 0
        count = 0
        kd_weight = distill_alpha(epoch, args) if mode == "distill" else 0.0
        iterator = tqdm(train_loader, desc=f"{dataset} {mode} {fold} {epoch}/{args.epochs}", leave=False) if tqdm is not None and args.progress else train_loader
        for batch in iterator:
            x = batch["x"].to(device).float()
            y = batch["label"].to(device).long()
            need_features = mode == "distill" and args.feature_distill_alpha > 0
            outputs, student_features = forward_outputs_features(model, x, need_features)
            loss = head_loss(outputs, y, weights, args)
            hard_loss = loss
            kd_loss_value = torch.zeros((), device=device)
            head_kd_loss_value = torch.zeros((), device=device)
            feature_kd_loss_value = torch.zeros((), device=device)
            kd_stats = {"kd_keep_rate": 0.0, "teacher_batch_acc": 0.0, "teacher_conf": 0.0}
            if mode == "distill":
                with torch.no_grad():
                    if args.distill_teacher_source == "teacher":
                        teacher_outputs, teacher_features = forward_outputs_features(teacher, x, need_features)
                    elif args.distill_teacher_source == "ecg":
                        teacher_outputs, teacher_features = forward_outputs_features(teacher_ecg, x, need_features)
                    else:
                        teacher_outputs = blend_logits(teacher_ecg(x), teacher_pcg(x), args.late_fusion_ecg_weight)
                        teacher_features = None
                kd_loss_value, kd_stats = distill_loss(outputs, teacher_outputs, y, args)
                head_kd_loss_value = head_distill_loss(outputs, teacher_outputs, args)
                feature_kd_loss_value = relational_feature_loss(student_features, teacher_features, args)
                if args.distill_combine == "additive":
                    loss = hard_loss + kd_weight * kd_loss_value
                else:
                    loss = (1.0 - kd_weight) * hard_loss + kd_weight * kd_loss_value
                loss = loss + args.head_distill_alpha * head_kd_loss_value + args.feature_distill_alpha * feature_kd_loss_value
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            loss_sum += float(loss.item()) * y.shape[0]
            hard_loss_sum += float(hard_loss.item()) * y.shape[0]
            kd_loss_sum += float(kd_loss_value.item()) * y.shape[0]
            head_kd_loss_sum += float(head_kd_loss_value.item()) * y.shape[0]
            feature_kd_loss_sum += float(feature_kd_loss_value.item()) * y.shape[0]
            kd_keep_sum += float(kd_stats["kd_keep_rate"]) * y.shape[0]
            teacher_acc_sum += float(kd_stats["teacher_batch_acc"]) * y.shape[0]
            teacher_conf_sum += float(kd_stats["teacher_conf"]) * y.shape[0]
            count += y.shape[0]
            if tqdm is not None and args.progress:
                postfix = {"loss": f"{loss_sum / max(count, 1):.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.1e}"}
                if mode == "distill":
                    postfix["kd"] = f"{kd_loss_sum / max(count, 1):.4f}"
                    postfix["keep"] = f"{kd_keep_sum / max(count, 1):.2f}"
                iterator.set_postfix(**postfix)

        if record_loader is not None:
            model.train()
            record_iterator = (
                tqdm(record_loader, desc=f"{dataset} {mode} record {fold} {epoch}/{args.epochs}", leave=False)
                if tqdm is not None and args.progress
                else record_loader
            )
            for record_batch in record_iterator:
                x_record = record_batch["x"].to(device).float()
                y_record = record_batch["label"].to(device).long()
                batch_size, windows = x_record.shape[:2]
                flat_x = x_record.reshape(batch_size * windows, *x_record.shape[2:])
                outputs = model(flat_x)
                logits = lgc2_ensemble_logits(outputs).reshape(batch_size, windows, -1).mean(dim=1)
                record_loss = F.cross_entropy(
                    logits,
                    y_record,
                    weight=weights if args.loss == "weighted_ce" else None,
                    label_smoothing=args.label_smoothing,
                )
                optimizer.zero_grad()
                (args.record_loss_weight * record_loss).backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if ema is not None:
                    ema.update(model)
                record_loss_sum += float(record_loss.item()) * y_record.shape[0]
                record_count += y_record.shape[0]
                if tqdm is not None and args.progress:
                    record_iterator.set_postfix(record_loss=f"{record_loss_sum / max(record_count, 1):.4f}")

        if ema is not None and epoch >= args.ema_start_epoch:
            backup = ema.copy_to(model)
            threshold, val_metrics = calibrate(model, val_loader, device, args, weights, group_name)
            ema.restore(model, backup)
            using_ema = True
        else:
            threshold, val_metrics = calibrate(model, val_loader, device, args, weights, group_name)
            using_ema = False
        score = selection_score(val_metrics, group_name, args)
        scheduler.step(score)
        row = {
            "epoch": float(epoch),
            "train_loss": loss_sum / max(count, 1),
            "hard_loss": hard_loss_sum / max(count, 1),
            "kd_loss": kd_loss_sum / max(count, 1),
            "head_kd_loss": head_kd_loss_sum / max(count, 1),
            "feature_kd_loss": feature_kd_loss_sum / max(count, 1),
            "kd_alpha": kd_weight,
            "kd_keep_rate": kd_keep_sum / max(count, 1),
            "teacher_batch_acc": teacher_acc_sum / max(count, 1),
            "teacher_conf": teacher_conf_sum / max(count, 1),
            "record_loss": record_loss_sum / max(record_count, 1),
            "record_batches": float(record_count),
            "threshold": threshold,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_sec": time.time() - start,
            "selection_score": score,
            "using_ema": float(using_ema),
        }
        row.update(flatten("val", val_metrics))
        history.append(row)
        extra = f" kd={row['kd_loss']:.4f} keep={row['kd_keep_rate']:.2f} alpha={row['kd_alpha']:.3f}" if mode == "distill" else ""
        log(
            f"dataset={dataset} mode={mode} fold={fold} epoch={epoch} loss={row['train_loss']:.4f}{extra} "
            f"val_{group_name}_uar={val_metrics[group_name]['uar']:.4f} score={score:.4f} thr={threshold:.3f} ema={int(using_ema)}"
        )
        if score > best_score:
            best_score = score
            no_improve = 0
            if ema is not None and using_ema:
                backup = ema.copy_to(model)
                state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                ema.restore(model, backup)
            else:
                state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(
                {
                    "model": state_dict,
                    "threshold": threshold,
                    "args": serializable_args(args),
                    "dataset": dataset,
                    "mode": mode,
                    "fold": fold,
                    "selection_score": score,
                    "selection_metric": args.selection_metric,
                    "used_ema": bool(using_ema),
                },
                best_path,
            )
        else:
            no_improve += 1
            if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                break

    save_history(run_dir / "history.csv", history)
    evaluate_run(args, dataset, mode, fold, best_path, test_dataset, community_dataset, weights, group_name, locations)
    return best_path


def evaluate_run(
    args: argparse.Namespace,
    dataset: str,
    mode: str,
    fold: int | None,
    ckpt_path: Path,
    test_dataset: LGC2Dataset,
    community_dataset: LGC2Dataset | None,
    weights: torch.Tensor | None,
    group_name: str,
    locations: int,
) -> None:
    device = resolve_device(args.device)
    model = make_model(mode if mode in {"teacher", "ecg"} else "pcg", args, locations).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    threshold = float(state["threshold"])
    test_loader = make_loader(test_dataset, args, False)
    test_key = "training_a_test" if dataset == "physionet2016" else "fold_test"
    results: dict[str, Any] = {
        "threshold": threshold,
        "dataset": dataset,
        "mode": mode,
        "fold": fold,
        test_key: metrics_from_outputs(collect(model, test_loader, device, args, weights), threshold, group_name),
    }
    if community_dataset is not None:
        community_loader = make_loader(community_dataset, args, False)
        results["community"] = metrics_from_outputs(collect(model, community_loader, device, args, weights), threshold, group_name)
    save_json(ckpt_path.parent / "metrics.json", results)
    print(json.dumps(results, indent=2))


def summarize_dataset(args: argparse.Namespace, dataset: str, mode: str) -> None:
    if dataset == "physionet2016":
        path = output_dir(args, dataset, mode, None) / "metrics.json"
        if not path.exists():
            return
        obj = json.loads(path.read_text(encoding="utf-8"))
        flat: dict[str, float] = {}
        flat.update(flatten("training_a_test", obj["training_a_test"]))
        summary_dir = args.output_root / dataset / EXPERIMENT_DIR[mode]
        with (summary_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
            writer.writeheader()
            writer.writerow(flat)
        save_json(summary_dir / "summary.json", {"folds": 1, "mean": flat})
        return
    rows: list[dict[str, float]] = []
    for fold in args.hfref_folds:
        path = output_dir(args, dataset, mode, fold) / "metrics.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        flat = {"fold": float(fold)}
        flat.update(flatten("fold_test", obj["fold_test"]))
        flat.update(flatten("community", obj["community"]))
        rows.append(flat)
    if not rows:
        return
    summary_dir = args.output_root / dataset / EXPERIMENT_DIR[mode]
    with (summary_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "fold"}
    save_json(summary_dir / "summary.json", {"folds": len(rows), "mean": mean})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Missing-ECG PCG diagnosis with LGC2-style teacher/student distillation.")
    parser.add_argument("--dataset", choices=["physionet2016", "hfref", "both"], default="both")
    parser.add_argument("--mode", choices=["teacher", "ecg", "pcg", "distill", "all"], default="all")
    parser.add_argument("--physionet-root", type=Path, default=Path("processed/physionet2016_training_a_lgc2_2000hz"))
    parser.add_argument("--hfref-root", type=Path, default=Path("processed/hfref_lgc2_2000hz"))
    parser.add_argument("--output-root", type=Path, default=Path("results_missing_ecg_lgc2"))
    parser.add_argument("--hfref-folds", nargs="+", type=int, choices=range(5), default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["ce", "weighted_ce"], default="weighted_ce")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--sampler", choices=["none", "class", "record_class"], default="none")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--max-shift", type=int, default=64)
    parser.add_argument("--scale-std", type=float, default=0.0)
    parser.add_argument("--time-mask-ratio", type=float, default=0.0)
    parser.add_argument("--time-mask-count", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--attention-tokens", type=int, default=160)
    parser.add_argument("--pcg-architecture", choices=["res2net_dense", "lgc2"], default="res2net_dense")
    parser.add_argument("--res2net-scales", type=int, default=4)
    parser.add_argument("--max-channels", type=int, default=128)
    parser.add_argument("--threshold-mode", choices=["fixed", "val_group"], default="val_group")
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--threshold-min", type=float, default=0.01)
    parser.add_argument("--threshold-max", type=float, default=0.9)
    parser.add_argument("--threshold-steps", type=int, default=90)
    parser.add_argument(
        "--selection-metric",
        choices=["group_uar", "window_uar", "group_auc", "group_uar_auc", "balanced_gap_penalty"],
        default="group_uar",
    )
    parser.add_argument("--selection-gap-penalty", type=float, default=0.10)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--ema-start-epoch", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--kd-alpha", type=float, default=0.2)
    parser.add_argument("--kd-alpha-final", type=float, default=0.05)
    parser.add_argument("--kd-alpha-schedule", choices=["constant", "warmup", "decay"], default="constant")
    parser.add_argument("--kd-warmup-epochs", type=int, default=10)
    parser.add_argument("--distill-loss", choices=["kl", "jsd"], default="kl")
    parser.add_argument("--distill-combine", choices=["convex", "additive"], default="convex")
    parser.add_argument("--distill-filter", choices=["none", "confidence", "correct", "correct_confident"], default="none")
    parser.add_argument("--distill-teacher-source", choices=["teacher", "ecg", "late_fusion"], default="teacher")
    parser.add_argument("--late-fusion-ecg-weight", type=float, default=0.90)
    parser.add_argument("--teacher-root", type=Path, default=None)
    parser.add_argument("--ecg-teacher-root", type=Path, default=None)
    parser.add_argument("--pcg-teacher-root", type=Path, default=None)
    parser.add_argument("--student-init-root", type=Path, default=None)
    parser.add_argument("--student-init-pcg-root", type=Path, default=None)
    parser.add_argument("--teacher-min-confidence", type=float, default=0.65)
    parser.add_argument("--teacher-label-blend", type=float, default=0.0)
    parser.add_argument("--head-distill-alpha", type=float, default=0.0)
    parser.add_argument("--feature-distill-alpha", type=float, default=0.0)
    parser.add_argument("--init-from-pcg", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--record-loss-weight", type=float, default=0.0)
    parser.add_argument("--record-batch-size", type=int, default=8)
    parser.add_argument("--record-max-windows", type=int, default=12)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--plateau-patience", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    for dataset in selected_datasets(args.dataset):
        for mode in selected_modes(args.mode):
            cfg = dataset_config(args, dataset)
            for fold in cfg["folds"]:
                train_run(args, dataset, mode, fold)
            summarize_dataset(args, dataset, mode)


if __name__ == "__main__":
    main()
