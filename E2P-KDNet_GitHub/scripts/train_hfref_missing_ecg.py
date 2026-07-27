from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import sys
import time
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
from torch.utils.data import ConcatDataset

if sys.platform != "win32":
    # Some reference checkpoints were produced on Windows and contain pickled
    # pathlib.WindowsPath objects in their saved args.  Linux cannot unpickle
    # WindowsPath by default, so map it to PosixPath before torch.load.
    pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[attr-defined, assignment]

from scripts.train_hfref_pcg_only import (
    AugmentDataset,
    HFrEFLGC2Dataset,
    checkpoint_score,
    class_weights,
    collect,
    cv_splits,
    flatten,
    labels_from_dataset,
    make_calibration,
    make_loader,
    make_model as make_pcg_model,
    make_sampler,
    metrics_from_outputs,
    save_history,
    save_json,
    select_threshold,
)
from src.ecg_pcg.lgc2_pytorch import ECGOnlyLGC2NetTorch, LGC2NetTorch, PCGOnlyLGC2NetTorch, PCGOnlyRes2NetDenseTorch, lgc2_ensemble_logits

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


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


def make_hfref_model(args: argparse.Namespace) -> nn.Module:
    common = dict(
        base_channels=args.base_channels,
        blocks=args.blocks,
        dropout=args.dropout,
        groups=args.groups,
        heads=args.heads,
        attention_tokens=args.attention_tokens,
        locations=4,
    )
    if args.task == "ecg_only":
        return ECGOnlyLGC2NetTorch(**common)
    if args.task == "teacher":
        return LGC2NetTorch(**common)
    if args.task == "student_distill":
        if getattr(args, "student_architecture", "res2net_dense") == "lgc2":
            return PCGOnlyLGC2NetTorch(
                base_channels=args.student_base_channels,
                blocks=args.student_blocks,
                dropout=args.student_dropout,
                groups=args.groups,
                heads=args.heads,
                attention_tokens=args.attention_tokens,
                locations=4,
            )
        return PCGOnlyRes2NetDenseTorch(
            base_channels=args.student_base_channels,
            blocks=args.student_blocks,
            dropout=args.student_dropout,
            groups=args.groups,
            heads=args.heads,
            attention_tokens=args.attention_tokens,
            locations=4,
            scales=args.res2net_scales,
            max_channels=args.max_channels,
        )
    raise ValueError(args.task)


def supervised_head_loss(outputs: list[torch.Tensor], labels: torch.Tensor, weights: torch.Tensor | None, args: argparse.Namespace) -> torch.Tensor:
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


def masked_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    per_sample = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        teacher_probs,
        reduction="none",
    ).sum(dim=1) * (temperature**2)
    return per_sample[mask].mean() if mask.any() else per_sample.new_tensor(0.0)


def distillation_loss(
    student_outputs: list[torch.Tensor],
    teacher_outputs: list[torch.Tensor],
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    args: argparse.Namespace,
    anchor_outputs: list[torch.Tensor] | None = None,
    student_features: dict[str, torch.Tensor] | None = None,
    teacher_feature_items: list[tuple[dict[str, torch.Tensor], torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    ce = supervised_head_loss(student_outputs, labels, weights, args)
    student_logits = lgc2_ensemble_logits(student_outputs)
    with torch.no_grad():
        teacher_logits = lgc2_ensemble_logits(teacher_outputs)
        teacher_pred = teacher_logits.argmax(dim=1)
        teacher_conf = F.softmax(teacher_logits, dim=1).amax(dim=1)
        mask = torch.ones_like(labels, dtype=torch.bool)
        if args.teacher_correct_only:
            mask &= teacher_pred.eq(labels)
        if args.teacher_confidence_min > 0:
            mask &= teacher_conf.ge(args.teacher_confidence_min)
    kl = masked_kl(student_logits, teacher_logits, mask, args.temperature)
    head_kl = torch.stack(
        [masked_kl(student_head, teacher_head, mask, args.temperature) for student_head, teacher_head in zip(student_outputs, teacher_outputs)]
    ).mean()
    anchor_kl = kl.new_tensor(0.0)
    if anchor_outputs is not None:
        anchor_logits = lgc2_ensemble_logits(anchor_outputs)
        anchor_mask = torch.ones_like(labels, dtype=torch.bool)
        anchor_kl = masked_kl(student_logits, anchor_logits, anchor_mask, args.anchor_temperature)
    if args.distill_loss_mode == "convex":
        loss = (1.0 - args.distill_alpha) * ce + args.distill_alpha * kl
    else:
        loss = ce + args.distill_alpha * kl
    feature_kl = relational_feature_loss(student_features, teacher_feature_items or [], args)
    loss = loss + args.head_distill_alpha * head_kl + args.anchor_alpha * anchor_kl + args.feature_distill_alpha * feature_kl
    return loss, {
        "ce": float(ce.item()),
        "kl": float(kl.item()),
        "head_kl": float(head_kl.item()),
        "anchor_kl": float(anchor_kl.item()),
        "feature_kl": float(feature_kl.item()),
        "kd_keep": float(mask.float().mean().item()),
    }


def checkpoint_name(args: argparse.Namespace) -> str:
    if args.task == "ecg_only":
        return "best_ecg_only.pt"
    if args.task == "teacher":
        return "best_teacher.pt"
    return "best_student_distill.pt"


def find_model_checkpoint(root: Path, fold: int) -> Path:
    fold_dir = root / f"fold_{fold}"
    for name in ("best_teacher.pt", "best_ecg_only.pt", "best_pcg_only.pt", "best_student_distill.pt"):
        candidate = fold_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing compatible checkpoint under {fold_dir}")


def load_external_model(root: Path, args: argparse.Namespace, fold: int, device: torch.device) -> nn.Module:
    ckpt_path = find_model_checkpoint(root, fold)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_args = argparse.Namespace(**state.get("args", {}))
    for key, value in vars(args).items():
        if not hasattr(model_args, key):
            setattr(model_args, key, value)
    task = getattr(model_args, "task", None)
    if task in {"ecg_only", "teacher", "student_distill"}:
        model = make_hfref_model(model_args).to(device)
    else:
        model = make_pcg_model(model_args).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def resolve_teacher_roots(args: argparse.Namespace) -> list[Path]:
    roots = list(args.teacher_roots or [])
    if args.teacher_root is not None and args.teacher_root not in roots:
        roots.insert(0, args.teacher_root)
    if not roots:
        raise ValueError("--teacher-root or --teacher-roots is required for student_distill")
    return roots


def load_teachers(args: argparse.Namespace, fold: int, device: torch.device) -> tuple[list[nn.Module], torch.Tensor]:
    roots = resolve_teacher_roots(args)
    models = [load_external_model(root, args, fold, device) for root in roots]
    if args.teacher_weights:
        if len(args.teacher_weights) != len(models):
            raise ValueError("--teacher-weights length must match the number of teacher roots")
        weights = torch.tensor(args.teacher_weights, dtype=torch.float32, device=device)
    else:
        weights = torch.ones(len(models), dtype=torch.float32, device=device)
    if float(weights.sum().item()) <= 0:
        raise ValueError("Teacher weights must sum to a positive value")
    return models, weights / weights.sum()


def ensemble_teacher_outputs(models: list[nn.Module], weights: torch.Tensor, x: torch.Tensor) -> list[torch.Tensor]:
    all_outputs = [model(x) for model in models]
    head_count = len(all_outputs[0])
    if any(len(outputs) != head_count for outputs in all_outputs):
        raise ValueError("All teachers must return the same number of heads")
    return [
        torch.stack([outputs[head_idx] for outputs in all_outputs], dim=0).mul(weights.view(-1, 1, 1)).sum(dim=0)
        for head_idx in range(head_count)
    ]


def forward_outputs_features(model: nn.Module, x: torch.Tensor, need_features: bool) -> tuple[list[torch.Tensor], dict[str, torch.Tensor] | None]:
    if need_features and hasattr(model, "forward_with_features"):
        outputs, features = model.forward_with_features(x)
        return outputs, features
    return model(x), None


def ensemble_teacher_outputs_features(
    models: list[nn.Module],
    weights: torch.Tensor,
    x: torch.Tensor,
    need_features: bool,
) -> tuple[list[torch.Tensor], list[tuple[dict[str, torch.Tensor], torch.Tensor]]]:
    all_outputs: list[list[torch.Tensor]] = []
    feature_items: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    for model, weight in zip(models, weights):
        outputs, features = forward_outputs_features(model, x, need_features)
        all_outputs.append(outputs)
        if features is not None:
            feature_items.append((features, weight))
    head_count = len(all_outputs[0])
    if any(len(outputs) != head_count for outputs in all_outputs):
        raise ValueError("All teachers must return the same number of heads")
    ensemble_outputs = [
        torch.stack([outputs[head_idx] for outputs in all_outputs], dim=0).mul(weights.view(-1, 1, 1)).sum(dim=0)
        for head_idx in range(head_count)
    ]
    return ensemble_outputs, feature_items


def feature_vector(features: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    value = features[key]
    if key == "locations":
        value = value.flatten(1, 2)
    pooled = torch.cat([value.mean(dim=-1), value.amax(dim=-1)], dim=1)
    return F.normalize(pooled, dim=1)


def relational_feature_loss(
    student_features: dict[str, torch.Tensor] | None,
    teacher_feature_items: list[tuple[dict[str, torch.Tensor], torch.Tensor]],
    args: argparse.Namespace,
) -> torch.Tensor:
    if student_features is None or not teacher_feature_items or args.feature_distill_alpha <= 0:
        if student_features:
            return next(iter(student_features.values())).new_tensor(0.0)
        return torch.tensor(0.0)
    losses: list[torch.Tensor] = []
    for key in ("global", "shared", "locations"):
        student_vec = feature_vector(student_features, key)
        student_sim = student_vec @ student_vec.t()
        for teacher_features, weight in teacher_feature_items:
            teacher_vec = feature_vector(teacher_features, key)
            teacher_sim = teacher_vec @ teacher_vec.t()
            losses.append(weight * F.mse_loss(student_sim, teacher_sim))
    return torch.stack(losses).sum() / 3.0


def find_student_init_checkpoint(root: Path, fold: int) -> Path:
    fold_dir = root / f"fold_{fold}"
    for name in ("best_pcg_only.pt", "best_student_distill.pt"):
        path = fold_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing student init checkpoint under {fold_dir}")


def maybe_load_student_init(model: nn.Module, args: argparse.Namespace, fold: int, device: torch.device) -> None:
    if args.task != "student_distill" or args.student_init_root is None:
        return
    ckpt_path = find_student_init_checkpoint(args.student_init_root, fold)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    log(f"loaded student init from {ckpt_path} missing={len(missing)} unexpected={len(unexpected)}")


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def set_student_trainable(model: nn.Module, heads_only: bool) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = (not heads_only) or ("head" in name)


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

    model = make_hfref_model(args).to(device)
    maybe_load_student_init(model, args, fold, device)
    teachers: list[nn.Module] = []
    teacher_weights = torch.empty(0, device=device)
    anchor_model: nn.Module | None = None
    if args.task == "student_distill":
        teachers, teacher_weights = load_teachers(args, fold, device)
        if args.anchor_root is not None:
            anchor_model = load_external_model(args.anchor_root, args, fold, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=args.plateau_patience, factor=0.5, min_lr=args.min_lr)

    fold_dir = args.output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_path = fold_dir / checkpoint_name(args)
    history: list[dict[str, float]] = []
    best_score = -1e9
    no_improve = 0
    log(f"task={args.task} fold={fold} train={train_names} val={val_name} test={test_name} device={device}")

    if args.task == "student_distill" and args.student_init_root is not None and val_loader is not None:
        init_outputs = collect(model, val_loader, device, args, weights)
        init_calibration = make_calibration(init_outputs, args)
        init_threshold, init_metrics = select_threshold(init_outputs, args, init_calibration)
        init_score = checkpoint_score(init_metrics, args)
        best_score = init_score
        torch.save(
            {
                "model": model.state_dict(),
                "threshold": init_threshold,
                "calibration": init_calibration,
                "args": serializable_args(args),
                "fold": fold,
                "score": init_score,
                "epoch": 0,
            },
            best_path,
        )
        init_row = {
            "epoch": 0.0,
            "train_loss": 0.0,
            "train_ce": 0.0,
            "train_kl": 0.0,
            "train_head_kl": 0.0,
            "train_anchor_kl": 0.0,
            "train_feature_kl": 0.0,
            "train_kd_keep": 0.0,
            "threshold": init_threshold,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_sec": 0.0,
        }
        init_row.update(flatten("val", init_metrics))
        history.append(init_row)
        log(
            f"task={args.task} fold={fold} epoch=0 init_score={init_score:.4f} "
            f"val_uar={init_metrics['subject'].get('uar', 0.0):.4f} "
            f"val_auc={init_metrics['subject'].get('auc', 0.0):.4f}"
        )

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        heads_only = args.task == "student_distill" and epoch <= args.freeze_backbone_epochs
        set_student_trainable(model, heads_only)
        if heads_only:
            model.eval()
            for name, module in model.named_modules():
                if "head" in name:
                    module.train()
        else:
            model.train()
        loss_sum = 0.0
        ce_sum = 0.0
        kl_sum = 0.0
        head_kl_sum = 0.0
        anchor_kl_sum = 0.0
        feature_kl_sum = 0.0
        kd_keep_sum = 0.0
        count = 0
        iterator = tqdm(train_loader, desc=f"{args.task} fold {fold} {epoch}/{args.epochs}", leave=False) if tqdm is not None and args.progress else train_loader
        for batch in iterator:
            x = batch["x"].to(device).float()
            y = batch["label"].to(device).long()
            need_features = args.task == "student_distill" and args.feature_distill_alpha > 0
            outputs, student_features = forward_outputs_features(model, x, need_features)
            if args.task == "student_distill":
                with torch.no_grad():
                    if need_features:
                        teacher_outputs, teacher_feature_items = ensemble_teacher_outputs_features(teachers, teacher_weights, x, True)
                    else:
                        teacher_outputs = ensemble_teacher_outputs(teachers, teacher_weights, x)
                        teacher_feature_items = []
                    anchor_outputs = anchor_model(x) if anchor_model is not None else None
                loss, parts = distillation_loss(outputs, teacher_outputs, y, weights, args, anchor_outputs, student_features, teacher_feature_items)
                ce_sum += parts["ce"] * y.shape[0]
                kl_sum += parts["kl"] * y.shape[0]
                head_kl_sum += parts["head_kl"] * y.shape[0]
                anchor_kl_sum += parts["anchor_kl"] * y.shape[0]
                feature_kl_sum += parts["feature_kl"] * y.shape[0]
                kd_keep_sum += parts["kd_keep"] * y.shape[0]
            else:
                loss = supervised_head_loss(outputs, y, weights, args)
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
            val_metrics = {"subject": {"uar": -train_loss, "sens": 0.0, "spec": 0.0, "auc": 0.0, "threshold": threshold}, "window": {}}
            score = -train_loss
        scheduler.step(score)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_ce": ce_sum / max(count, 1),
            "train_kl": kl_sum / max(count, 1),
            "train_head_kl": head_kl_sum / max(count, 1),
            "train_anchor_kl": anchor_kl_sum / max(count, 1),
            "train_feature_kl": feature_kl_sum / max(count, 1),
            "train_kd_keep": kd_keep_sum / max(count, 1),
            "threshold": threshold,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_sec": time.time() - start,
        }
        row.update(flatten("val", val_metrics))
        history.append(row)
        log(
            f"task={args.task} fold={fold} epoch={epoch} loss={train_loss:.4f} score={score:.4f} "
            f"val_uar={val_metrics['subject'].get('uar', 0.0):.4f} val_auc={val_metrics['subject'].get('auc', 0.0):.4f} "
            f"val_sens={val_metrics['subject'].get('sens', 0.0):.4f} val_spec={val_metrics['subject'].get('spec', 0.0):.4f} "
            f"thr={threshold:.3f} heads_only={heads_only}"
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
    model = make_hfref_model(args).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    threshold = float(state["threshold"])
    calibration = state.get("calibration", {"type": "none", "scale": 1.0, "bias": 0.0})
    test_loader = make_loader(test_dataset, args, False)
    community_loader = make_loader(community_dataset, args, False)
    results = {
        "threshold": threshold,
        "calibration": calibration,
        "task": args.task,
        "test_fold": fold,
        "fold_test": metrics_from_outputs(collect(model, test_loader, device, args, weights), threshold, args, calibration),
        "community": metrics_from_outputs(collect(model, community_loader, device, args, weights), threshold, args, calibration),
    }
    save_json(ckpt_path.parent / "metrics.json", results)
    print(json.dumps(results, indent=2), flush=True)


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
    save_json(args.output_dir / "summary.json", {"task": args.task, "folds": len(rows), "mean": mean})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HFrEF ECG-only, ECG+PCG teacher, or distilled PCG student.")
    parser.add_argument("--task", choices=["ecg_only", "teacher", "student_distill"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("processed/hfref_lgc2_2000hz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-root", type=Path)
    parser.add_argument("--teacher-roots", nargs="+", type=Path, help="One or more teacher checkpoint roots.")
    parser.add_argument("--teacher-weights", nargs="+", type=float, help="Optional weights for --teacher-roots/--teacher-root.")
    parser.add_argument("--student-init-root", type=Path, help="Initialize distilled PCG student from an existing PCG-only/student checkpoint root.")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-strategy", choices=["next", "none"], default="next")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--loss", choices=["ce", "weighted_ce"], default="ce")
    parser.add_argument("--positive-weight-scale", type=float, default=0.75)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--noise-std", type=float, default=0.003)
    parser.add_argument("--max-shift", type=int, default=64)
    parser.add_argument("--scale-std", type=float, default=0.05)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--attention-tokens", type=int, default=160)
    parser.add_argument("--student-base-channels", type=int, default=32)
    parser.add_argument("--student-blocks", type=int, default=8)
    parser.add_argument("--student-dropout", type=float, default=0.25)
    parser.add_argument("--student-architecture", choices=["res2net_dense", "lgc2"], default="res2net_dense")
    parser.add_argument("--res2net-scales", type=int, default=4)
    parser.add_argument("--max-channels", type=int, default=128)
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--distill-loss-mode", choices=["convex", "additive"], default="convex")
    parser.add_argument("--head-distill-alpha", type=float, default=0.0)
    parser.add_argument("--feature-distill-alpha", type=float, default=0.0, help="Relational feature distillation weight for student_distill.")
    parser.add_argument("--anchor-root", type=Path, help="Frozen PCG checkpoint root used to prevent catastrophic forgetting.")
    parser.add_argument("--anchor-alpha", type=float, default=0.0)
    parser.add_argument("--anchor-temperature", type=float, default=2.0)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--teacher-correct-only", action="store_true", help="Apply KL only where teacher prediction matches the ground-truth label.")
    parser.add_argument("--teacher-confidence-min", type=float, default=0.0, help="Apply KL only where teacher max probability is above this value.")
    parser.add_argument(
        "--threshold-mode",
        choices=[
            "fixed",
            "val_subject",
            "val_subject_spec_floor",
            "val_subject_sens_floor",
            "val_subject_spec_penalty",
            "val_subject_balanced_floor",
            "val_subject_spec_sens_penalty",
        ],
        default="val_subject_spec_penalty",
    )
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-steps", type=int, default=181)
    parser.add_argument("--min-val-spec", type=float, default=0.78)
    parser.add_argument("--min-val-sens", type=float, default=0.60)
    parser.add_argument("--spec-tiebreak", type=float, default=0.01)
    parser.add_argument("--spec-penalty", type=float, default=0.12)
    parser.add_argument("--sens-penalty", type=float, default=0.08)
    parser.add_argument("--balance-penalty", type=float, default=0.03)
    parser.add_argument("--selection-metric", choices=["uar", "uar_auc", "uar_spec", "uar_sens", "robust"], default="uar_auc")
    parser.add_argument("--auc-tiebreak", type=float, default=0.03)
    parser.add_argument("--calibration", choices=["none", "platt_subject"], default="none")
    parser.add_argument("--calibration-iters", type=int, default=50)
    parser.add_argument("--subject-aggregation", choices=["mean", "median", "max", "topk_mean", "trimmed_mean"], default="mean")
    parser.add_argument("--topk-fraction", type=float, default=0.35)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--plateau-patience", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=18)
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
