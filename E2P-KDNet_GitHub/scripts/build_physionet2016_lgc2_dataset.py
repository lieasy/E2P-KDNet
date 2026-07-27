from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ecg_pcg.physionet2016 import _read_header


def as_float_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    return x.astype(np.float32)


def resample_to(x: np.ndarray, source_fs: int, target_fs: int) -> np.ndarray:
    if int(source_fs) == int(target_fs):
        return x.astype(np.float32, copy=False)
    gcd = math.gcd(int(source_fs), int(target_fs))
    return signal.resample_poly(x, target_fs // gcd, source_fs // gcd).astype(np.float32)


def normalize_zscore(x: np.ndarray) -> np.ndarray:
    mean = float(np.mean(x))
    std = float(np.std(x))
    return ((x - mean) / std).astype(np.float32) if std >= 1e-8 else (x - mean).astype(np.float32)


def bandpass_filter(x: np.ndarray, fs: int, low: float, high: float, order: int, zero_phase: bool) -> np.ndarray:
    high = min(high, fs / 2 * 0.999)
    low = max(low, 0.001)
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    if zero_phase and len(x) > max(64, order * 12):
        return signal.sosfiltfilt(sos, x).astype(np.float32)
    return signal.sosfilt(sos, x).astype(np.float32)


def read_reference(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open(newline="") as f:
        for record_id, label, *_ in csv.reader(f):
            labels[record_id] = 1 if int(label) > 0 else 0
    return labels


def read_sqi(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    sqi: dict[str, int] = {}
    with path.open(newline="") as f:
        for record_id, _label, quality, *_ in csv.reader(f):
            sqi[record_id] = int(quality)
    return sqi


def read_records(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def stratified_split(records: list[str], labels: dict[str, int], train_ratio: float, val_ratio: float, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    by_label: dict[int, list[str]] = {}
    for record_id in records:
        by_label.setdefault(labels[record_id], []).append(record_id)
    split_by_record: dict[str, str] = {}
    for group in by_label.values():
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        for record_id in group[:n_train]:
            split_by_record[record_id] = "train"
        for record_id in group[n_train : n_train + n_val]:
            split_by_record[record_id] = "val"
        for record_id in group[n_train + n_val :]:
            split_by_record[record_id] = "test"
    return split_by_record


def load_record(record_id: str, raw_dir: Path, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    header = _read_header(raw_dir / f"{record_id}.hea")
    pcg_fs, pcg = wavfile.read(raw_dir / f"{record_id}.wav")
    pcg = as_float_mono(pcg)
    pcg = resample_to(pcg, int(pcg_fs), args.target_fs)
    if args.align_drop > 0:
        pcg = pcg[args.align_drop :]
    pcg = normalize_zscore(pcg)
    pcg = bandpass_filter(pcg, args.target_fs, args.pcg_low_hz, args.pcg_high_hz, args.filter_order, args.zero_phase)
    pcg = normalize_zscore(pcg)

    ecg = np.fromfile(raw_dir / f"{record_id}.dat", dtype="<i2").astype(np.float32)
    ecg = ecg / float(header.ecg_gain)
    ecg = resample_to(ecg, header.ecg_fs, args.target_fs)
    if args.align_drop > 0:
        ecg = ecg[args.align_drop :]
    ecg = normalize_zscore(ecg)
    ecg = bandpass_filter(ecg, args.target_fs, args.ecg_low_hz, args.ecg_high_hz, args.filter_order, args.zero_phase)
    ecg = normalize_zscore(ecg)
    n = min(len(ecg), len(pcg))
    return ecg[:n], pcg[:n]


def append_segments(
    split_segments: dict[str, list[np.ndarray]],
    split_rows: dict[str, list[dict[str, Any]]],
    record_id: str,
    split: str,
    label: int,
    sqi: int,
    ecg: np.ndarray,
    pcg: np.ndarray,
    args: argparse.Namespace,
) -> None:
    if len(ecg) < args.window_samples:
        return
    for start in range(0, len(ecg) - args.window_samples + 1, args.step_samples):
        end = start + args.window_samples
        x = np.zeros((2, 1, args.window_samples), dtype=np.float32)
        x[0, 0] = ecg[start:end]
        x[1, 0] = pcg[start:end]
        idx = len(split_segments[split])
        split_segments[split].append(x)
        split_rows[split].append(
            {
                "segment_id": f"{record_id}_{start:08d}_{end:08d}",
                "split": split,
                "subject_id": record_id,
                "record_id": record_id,
                "label": label,
                "sqi": sqi,
                "start_sample": start,
                "end_sample": end,
                "segment_index": idx,
                "fs": args.target_fs,
            }
        )


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["segment_id", "split", "subject_id", "record_id", "label", "sqi", "start_sample", "end_sample", "segment_index", "fs"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_split(output_dir: Path, split: str, segments: list[np.ndarray], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if segments:
        x = np.stack(segments).astype(np.float32)
        labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    else:
        x = np.empty((0, 2, 1, 0), dtype=np.float32)
        labels = np.empty((0,), dtype=np.int64)
    np.save(output_dir / "segments" / f"{split}_x.npy", x)
    np.save(output_dir / "segments" / f"{split}_labels.npy", labels)
    write_manifest(output_dir / "manifests" / f"{split}.csv", rows)
    return {
        "records": len({row["record_id"] for row in rows}),
        "segments": len(rows),
        "positive_segments": int((labels == 1).sum()),
        "negative_segments": int((labels == 0).sum()),
        "shape": list(x.shape),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PhysioNet2016 training-a data in LGC2-style format.")
    parser.add_argument("--raw-dir", type=Path, default=Path("physionet2016/training-a"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed/physionet2016_training_a_lgc2_2000hz"))
    parser.add_argument("--target-fs", type=int, default=2000)
    parser.add_argument("--window-samples", type=int, default=2560)
    parser.add_argument("--step-samples", type=int, default=1280)
    parser.add_argument("--align-drop", type=int, default=100)
    parser.add_argument("--filter-order", type=int, default=5)
    parser.add_argument("--pcg-low-hz", type=float, default=20.0)
    parser.add_argument("--pcg-high-hz", type=float, default=450.0)
    parser.add_argument("--ecg-low-hz", type=float, default=0.5)
    parser.add_argument("--ecg-high-hz", type=float, default=100.0)
    parser.add_argument("--zero-phase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    if (output_dir / "segments").exists():
        shutil.rmtree(output_dir / "segments")
    if (output_dir / "manifests").exists():
        shutil.rmtree(output_dir / "manifests")
    (output_dir / "segments").mkdir(parents=True, exist_ok=True)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)

    labels = read_reference(args.raw_dir / "REFERENCE.csv")
    sqi = read_sqi(args.raw_dir / "REFERENCE-SQI.csv")
    records = [r for r in read_records(args.raw_dir / "RECORDS") if (args.raw_dir / f"{r}.dat").exists() and r in labels]
    split_by_record = stratified_split(records, labels, args.train_ratio, args.val_ratio, args.seed)
    split_segments: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for record_id in records:
        ecg, pcg = load_record(record_id, args.raw_dir, args)
        split = split_by_record[record_id]
        append_segments(split_segments, split_rows, record_id, split, labels[record_id], sqi.get(record_id, -1), ecg, pcg, args)

    summary = {
        "target_fs": args.target_fs,
        "window_samples": args.window_samples,
        "step_samples": args.step_samples,
        "align_drop": args.align_drop,
        "pcg_bandpass_hz": [args.pcg_low_hz, args.pcg_high_hz],
        "ecg_bandpass_hz": [args.ecg_low_hz, args.ecg_high_hz],
        "zero_phase": args.zero_phase,
        "locations": 1,
        "splits": {},
    }
    for split in ["train", "val", "test"]:
        summary["splits"][split] = save_split(output_dir, split, split_segments[split], split_rows[split])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
