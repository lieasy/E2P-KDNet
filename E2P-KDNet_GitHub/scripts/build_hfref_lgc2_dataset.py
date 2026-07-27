from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile


LOCATIONS = ["APEX", "LLSB", "LUSB", "RUSB"]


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
    std = float(np.std(x))
    mean = float(np.mean(x))
    if std < 1e-8:
        return (x - mean).astype(np.float32)
    return ((x - mean) / std).astype(np.float32)


def bandpass_lfilter(x: np.ndarray, fs: int, low: float, high: float, order: int) -> np.ndarray:
    b, a = signal.butter(order, [2 * low / fs, 2 * high / fs], btype="bandpass")
    return signal.lfilter(b, a, x).astype(np.float32)


def read_labels(path: Path, by_subject: bool) -> dict[str, float]:
    labels: dict[str, float] = {}
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            key = row[0].split("_")[0] if by_subject else row[0]
            labels[key] = float(row[1])
    return labels


def load_signal(path: Path, target_fs: int, align_drop: int, normalize: bool, pcg_filter: bool, filter_order: int) -> np.ndarray:
    fs, data = wavfile.read(path)
    data = as_float_mono(data)
    data = resample_to(data, int(fs), target_fs)
    if align_drop > 0:
        data = data[align_drop:]
    data = normalize_zscore(data) if normalize else data.astype(np.float32)
    if pcg_filter:
        data = bandpass_lfilter(data, target_fs, 25.0, 400.0, filter_order)
    return data.astype(np.float32)


def enframe_four_locations(
    subject_id: str,
    data_dir: Path,
    lvef: float,
    args: argparse.Namespace,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    ecg_by_loc: list[np.ndarray] = []
    pcg_by_loc: list[np.ndarray] = []
    for location in LOCATIONS:
        ecg_path = data_dir / f"{subject_id}_{location}_ECG.wav"
        pcg_path = data_dir / f"{subject_id}_{location}_PCG.wav"
        if not ecg_path.exists() or not pcg_path.exists():
            return [], []
        ecg_by_loc.append(load_signal(ecg_path, args.target_fs, args.align_drop, True, False, args.filter_order))
        pcg_by_loc.append(load_signal(pcg_path, args.target_fs, args.align_drop, True, True, args.filter_order))

    min_len = min(*(len(x) for x in ecg_by_loc), *(len(x) for x in pcg_by_loc))
    if min_len < args.window_samples:
        return [], []
    label = 1 if lvef <= args.ef_threshold else 0
    segments: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for start in range(0, min_len - args.window_samples + 1, args.step_samples):
        end = start + args.window_samples
        x = np.zeros((2, 4, args.window_samples), dtype=np.float32)
        for loc_idx in range(4):
            x[0, loc_idx] = ecg_by_loc[loc_idx][start:end]
            x[1, loc_idx] = pcg_by_loc[loc_idx][start:end]
        segment_index = len(segments)
        segments.append(x)
        rows.append(
            {
                "segment_id": f"{subject_id}_{start:08d}_{end:08d}",
                "subject_id": subject_id,
                "record_id": subject_id,
                "label": label,
                "lvef": lvef,
                "start_sample": start,
                "end_sample": end,
                "segment_index": segment_index,
                "fs": args.target_fs,
            }
        )
    return segments, rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["segment_id", "split", "subject_id", "record_id", "label", "lvef", "start_sample", "end_sample", "segment_index", "fs"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_split(output_dir: Path, split: str, segments: list[np.ndarray], rows: list[dict[str, Any]]) -> dict[str, Any]:
    segment_dir = output_dir / "segments"
    manifest_dir = output_dir / "manifests"
    if segments:
        x = np.stack(segments).astype(np.float32)
        labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    else:
        x = np.empty((0, 2, 4, 0), dtype=np.float32)
        labels = np.empty((0,), dtype=np.int64)
    np.save(segment_dir / f"{split}_x.npy", x)
    np.save(segment_dir / f"{split}_labels.npy", labels)
    rows_with_split = []
    for idx, row in enumerate(rows):
        item = dict(row)
        item["split"] = split
        item["segment_index"] = idx
        rows_with_split.append(item)
    write_manifest(manifest_dir / f"{split}.csv", rows_with_split)
    subjects = sorted({row["subject_id"] for row in rows})
    return {
        "subjects": len(subjects),
        "segments": len(rows),
        "positive_segments": int((labels == 1).sum()),
        "negative_segments": int((labels == 0).sum()),
        "shape": list(x.shape),
    }


def build_fold(args: argparse.Namespace, fold: int, output_dir: Path) -> dict[str, Any]:
    split = f"fold_{fold}"
    labels = read_labels(args.folds_root / f"{split}_label.csv", by_subject=True)
    segments: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for subject_id, lvef in sorted(labels.items()):
        subject_segments, subject_rows = enframe_four_locations(subject_id, args.folds_root / split, lvef, args)
        offset = len(segments)
        for row in subject_rows:
            row["segment_index"] = offset + int(row["segment_index"])
        segments.extend(subject_segments)
        rows.extend(subject_rows)
    return save_split(output_dir, split, segments, rows)


def build_community(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    labels = read_labels(args.community_root / "test_set_label.csv", by_subject=True)
    segments: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for subject_id, lvef in sorted(labels.items()):
        subject_segments, subject_rows = enframe_four_locations(subject_id, args.community_root / "test_set", lvef, args)
        offset = len(segments)
        for row in subject_rows:
            row["segment_index"] = offset + int(row["segment_index"])
        segments.extend(subject_segments)
        rows.extend(subject_rows)
    return save_split(output_dir, "community", segments, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build HFrEF data in LGC2-Net style for PyTorch.")
    parser.add_argument("--folds-root", type=Path, default=Path("HFrEF_5_folds"))
    parser.add_argument("--community-root", type=Path, default=Path("HFrEF_community_scenario_test_set"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed/hfref_lgc2_2000hz"))
    parser.add_argument("--target-fs", type=int, default=2000)
    parser.add_argument("--window-samples", type=int, default=2560)
    parser.add_argument("--step-samples", type=int, default=1280)
    parser.add_argument("--align-drop", type=int, default=100)
    parser.add_argument("--filter-order", type=int, default=5)
    parser.add_argument("--ef-threshold", type=float, default=0.4)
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

    summary: dict[str, Any] = {
        "target_fs": args.target_fs,
        "window_samples": args.window_samples,
        "step_samples": args.step_samples,
        "align_drop": args.align_drop,
        "pcg_bandpass_hz": [25, 400],
        "folds": {},
    }
    for fold in range(5):
        summary["folds"][f"fold_{fold}"] = build_fold(args, fold, output_dir)
    summary["community"] = build_community(args, output_dir)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
