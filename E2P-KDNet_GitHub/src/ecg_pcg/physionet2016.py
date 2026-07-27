from __future__ import annotations

import csv
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import signal
from scipy.io import wavfile


@dataclass(frozen=True)
class PhysioNet2016Config:
    raw_dir: Path = Path("physionet2016/training-a")
    output_dir: Path = Path("processed/physionet2016_training_a_1000hz")
    target_fs: int = 1000
    window_sec: float = 5.0
    step_sec: float = 1.0
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_seed: int = 2026
    ecg_band_hz: tuple[float, float] = (0.5, 100.0)
    pcg_band_hz: tuple[float, float] = (20.0, 500.0)
    filter_order: int = 4
    normalize: str = "zscore"
    include_sqi: bool = True


@dataclass(frozen=True)
class PhysioNet2016PCGOnlyConfig:
    raw_root: Path = Path("physionet2016")
    subsets: tuple[str, ...] = ("training-b", "training-c", "training-d", "training-e", "training-f")
    output_dir: Path = Path("processed/physionet2016_external_pcg_1000hz")
    target_fs: int = 1000
    window_sec: float = 5.0
    step_sec: float = 1.0
    split_name: str = "external"
    pcg_band_hz: tuple[float, float] = (20.0, 500.0)
    filter_order: int = 4
    normalize: str = "zscore"
    include_sqi: bool = True


@dataclass(frozen=True)
class RecordHeader:
    record_id: str
    base_fs: int
    base_samples: int
    pcg_fs: int
    ecg_fs: int
    ecg_gain: float
    comment_label: str | None


def _read_header(header_path: Path) -> RecordHeader:
    lines = [line.strip() for line in header_path.read_text().splitlines() if line.strip()]
    first = lines[0].split()
    record_id = first[0]
    base_fs = int(float(first[2]))
    base_samples = int(first[3])
    pcg_fs = base_fs
    ecg_fs = base_fs
    ecg_gain = 1.0
    comment_label = None

    for line in lines[1:]:
        if line.startswith("#"):
            comment_label = line.lstrip("#").strip()
            continue
        parts = line.split()
        channel = parts[-1].upper()
        if channel == "PCG":
            pcg_fs = base_fs
        elif channel == "ECG":
            ecg_fs = base_fs
            ecg_gain = float(parts[2]) if len(parts) > 2 else 1.0

    return RecordHeader(record_id, base_fs, base_samples, pcg_fs, ecg_fs, ecg_gain, comment_label)


def _read_reference(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open(newline="") as f:
        for record_id, label, *_ in csv.reader(f):
            labels[record_id] = int(label)
    return labels


def _read_sqi(path: Path) -> dict[str, int]:
    sqi: dict[str, int] = {}
    if not path.exists():
        return sqi
    with path.open(newline="") as f:
        for record_id, _label, quality, *_ in csv.reader(f):
            sqi[record_id] = int(quality)
    return sqi


def _read_records(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _as_float_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    if max_abs > 1.0:
        x = x / max_abs
    return x


def _resample_to(x: np.ndarray, source_fs: int, target_fs: int) -> np.ndarray:
    if source_fs == target_fs:
        return x.astype(np.float32, copy=False)
    gcd = math.gcd(source_fs, target_fs)
    return signal.resample_poly(x, target_fs // gcd, source_fs // gcd).astype(np.float32)


def _bandpass(x: np.ndarray, fs: int, band_hz: tuple[float, float], order: int) -> np.ndarray:
    low, high = band_hz
    nyquist = fs / 2.0
    high = min(high, nyquist * 0.999)
    if not 0 < low < high < nyquist:
        raise ValueError(f"Invalid bandpass {band_hz} for fs={fs}; effective high={high}.")
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def _normalize(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return x.astype(np.float32, copy=False)
    if mode == "zscore":
        std = float(np.std(x))
        if std < 1e-8:
            return (x - float(np.mean(x))).astype(np.float32)
        return ((x - float(np.mean(x))) / std).astype(np.float32)
    if mode == "peak":
        peak = float(np.max(np.abs(x)))
        return (x / peak).astype(np.float32) if peak >= 1e-8 else x.astype(np.float32)
    raise ValueError(f"Unknown normalize mode: {mode}")


def load_record_pair(record_id: str, raw_dir: Path, config: PhysioNet2016Config) -> tuple[np.ndarray, np.ndarray, RecordHeader]:
    header = _read_header(raw_dir / f"{record_id}.hea")

    pcg_fs, pcg = wavfile.read(raw_dir / f"{record_id}.wav")
    pcg = _as_float_mono(pcg)
    pcg = _resample_to(pcg, int(pcg_fs), config.target_fs)
    pcg = _bandpass(pcg, config.target_fs, config.pcg_band_hz, config.filter_order)
    pcg = _normalize(pcg, config.normalize)

    ecg = np.fromfile(raw_dir / f"{record_id}.dat", dtype="<i2").astype(np.float32)
    ecg = ecg / float(header.ecg_gain)
    ecg = _resample_to(ecg, header.ecg_fs, config.target_fs)
    ecg = _bandpass(ecg, config.target_fs, config.ecg_band_hz, config.filter_order)
    ecg = _normalize(ecg, config.normalize)

    n = min(len(ecg), len(pcg))
    return ecg[:n], pcg[:n], header


def _stratified_file_split(
    records: Iterable[str],
    labels: dict[str, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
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


def _write_manifest(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = [
            "segment_id",
            "source",
            "record_id",
            "split",
            "label",
            "sqi",
            "start_sample",
            "end_sample",
            "fs",
            "duration_sec",
            "segment_index",
        ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_physionet2016_training_a(config: PhysioNet2016Config) -> Path:
    raw_dir = Path(config.raw_dir)
    output_dir = Path(config.output_dir)
    segment_dir = output_dir / "segments"
    manifest_dir = output_dir / "manifests"
    if segment_dir.exists():
        shutil.rmtree(segment_dir)
    if manifest_dir.exists():
        shutil.rmtree(manifest_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    labels = _read_reference(raw_dir / "REFERENCE.csv")
    sqi = _read_sqi(raw_dir / "REFERENCE-SQI.csv") if config.include_sqi else {}
    records = [r for r in _read_records(raw_dir / "RECORDS") if (raw_dir / f"{r}.dat").exists()]
    split_by_record = _stratified_file_split(
        records,
        labels,
        config.train_ratio,
        config.val_ratio,
        config.split_seed,
    )

    window_samples = int(round(config.window_sec * config.target_fs))
    step_samples = int(round(config.step_sec * config.target_fs))
    all_rows: list[dict[str, object]] = []
    split_rows: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
    split_ecg: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_pcg: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_labels: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_sqi: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    for record_id in records:
        ecg, pcg, _header = load_record_pair(record_id, raw_dir, config)
        if len(ecg) < window_samples:
            continue

        split = split_by_record[record_id]
        label = labels[record_id]
        record_sqi = sqi.get(record_id, -1)

        for start in range(0, len(ecg) - window_samples + 1, step_samples):
            end = start + window_samples
            segment_id = f"{record_id}_{start:08d}_{end:08d}"
            segment_index = len(split_rows[split])
            split_ecg[split].append(ecg[start:end][None, :].astype(np.float32))
            split_pcg[split].append(pcg[start:end][None, :].astype(np.float32))
            split_labels[split].append(label)
            split_sqi[split].append(record_sqi)

            row = {
                "segment_id": segment_id,
                "source": raw_dir.name,
                "record_id": record_id,
                "split": split,
                "label": label,
                "sqi": record_sqi,
                "start_sample": start,
                "end_sample": end,
                "fs": config.target_fs,
                "duration_sec": config.window_sec,
                "segment_index": segment_index,
            }
            all_rows.append(row)
            split_rows[split].append(row)

    _write_manifest(manifest_dir / "all.csv", all_rows)
    for split, rows in split_rows.items():
        if rows:
            np.save(segment_dir / f"{split}_ecg.npy", np.stack(split_ecg[split]).astype(np.float32))
            np.save(segment_dir / f"{split}_pcg.npy", np.stack(split_pcg[split]).astype(np.float32))
            np.save(segment_dir / f"{split}_labels.npy", np.asarray(split_labels[split], dtype=np.int64))
            np.save(segment_dir / f"{split}_sqi.npy", np.asarray(split_sqi[split], dtype=np.int64))
        else:
            empty_signal = np.empty((0, 1, window_samples), dtype=np.float32)
            np.save(segment_dir / f"{split}_ecg.npy", empty_signal)
            np.save(segment_dir / f"{split}_pcg.npy", empty_signal)
            np.save(segment_dir / f"{split}_labels.npy", np.empty((0,), dtype=np.int64))
            np.save(segment_dir / f"{split}_sqi.npy", np.empty((0,), dtype=np.int64))
        _write_manifest(manifest_dir / f"{split}.csv", rows)

    with (output_dir / "config.json").open("w") as f:
        serializable = asdict(config)
        serializable["raw_dir"] = str(config.raw_dir)
        serializable["output_dir"] = str(config.output_dir)
        json.dump(serializable, f, indent=2)

    summary = {
        "records": len(records),
        "segments": len(all_rows),
        "splits": {split: len(rows) for split, rows in split_rows.items()},
        "target_fs": config.target_fs,
        "window_samples": window_samples,
        "step_samples": step_samples,
    }
    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return output_dir


def load_pcg_record(
    record_id: str,
    raw_dir: Path,
    config: PhysioNet2016Config | PhysioNet2016PCGOnlyConfig,
) -> tuple[np.ndarray, RecordHeader]:
    header = _read_header(raw_dir / f"{record_id}.hea")
    pcg_fs, pcg = wavfile.read(raw_dir / f"{record_id}.wav")
    pcg = _as_float_mono(pcg)
    pcg = _resample_to(pcg, int(pcg_fs), config.target_fs)
    pcg = _bandpass(pcg, config.target_fs, config.pcg_band_hz, config.filter_order)
    pcg = _normalize(pcg, config.normalize)
    return pcg, header


def build_physionet2016_pcg_only(config: PhysioNet2016PCGOnlyConfig) -> Path:
    raw_root = Path(config.raw_root)
    output_dir = Path(config.output_dir)
    segment_dir = output_dir / "segments"
    manifest_dir = output_dir / "manifests"
    if segment_dir.exists():
        shutil.rmtree(segment_dir)
    if manifest_dir.exists():
        shutil.rmtree(manifest_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    labels: dict[tuple[str, str], int] = {}
    sqi: dict[tuple[str, str], int] = {}
    records: list[tuple[str, str]] = []
    source_record_counts: dict[str, int] = {}

    for source in config.subsets:
        raw_dir = raw_root / source
        source_labels = _read_reference(raw_dir / "REFERENCE.csv")
        source_sqi = _read_sqi(raw_dir / "REFERENCE-SQI.csv") if config.include_sqi else {}
        source_records = [
            record_id
            for record_id in _read_records(raw_dir / "RECORDS")
            if (raw_dir / f"{record_id}.wav").exists()
        ]
        source_record_counts[source] = len(source_records)
        for record_id in source_records:
            key = (source, record_id)
            labels[key] = source_labels[record_id]
            sqi[key] = source_sqi.get(record_id, -1)
            records.append(key)

    window_samples = int(round(config.window_sec * config.target_fs))
    step_samples = int(round(config.step_sec * config.target_fs))
    all_rows: list[dict[str, object]] = []
    source_rows: dict[str, list[dict[str, object]]] = {source: [] for source in config.subsets}
    external_pcg: list[np.ndarray] = []
    external_labels: list[int] = []
    external_sqi: list[int] = []
    split = config.split_name

    for source, record_id in records:
        raw_dir = raw_root / source
        pcg, _header = load_pcg_record(record_id, raw_dir, config)
        if len(pcg) < window_samples:
            continue

        label = labels[(source, record_id)]
        record_sqi = sqi.get((source, record_id), -1)

        for start in range(0, len(pcg) - window_samples + 1, step_samples):
            end = start + window_samples
            segment_id = f"{source}_{record_id}_{start:08d}_{end:08d}"
            segment_index = len(all_rows)
            external_pcg.append(pcg[start:end][None, :].astype(np.float32))
            external_labels.append(label)
            external_sqi.append(record_sqi)

            row = {
                "segment_id": segment_id,
                "source": source,
                "record_id": record_id,
                "split": split,
                "label": label,
                "sqi": record_sqi,
                "start_sample": start,
                "end_sample": end,
                "fs": config.target_fs,
                "duration_sec": config.window_sec,
                "segment_index": segment_index,
            }
            all_rows.append(row)
            source_rows[source].append(row)

    _write_manifest(manifest_dir / "all.csv", all_rows)
    _write_manifest(manifest_dir / f"{split}.csv", all_rows)
    for source, rows in source_rows.items():
        _write_manifest(manifest_dir / f"{source}.csv", rows)

    if all_rows:
        np.save(segment_dir / f"{split}_pcg.npy", np.stack(external_pcg).astype(np.float32))
        np.save(segment_dir / f"{split}_labels.npy", np.asarray(external_labels, dtype=np.int64))
        np.save(segment_dir / f"{split}_sqi.npy", np.asarray(external_sqi, dtype=np.int64))
    else:
        np.save(segment_dir / f"{split}_pcg.npy", np.empty((0, 1, window_samples), dtype=np.float32))
        np.save(segment_dir / f"{split}_labels.npy", np.empty((0,), dtype=np.int64))
        np.save(segment_dir / f"{split}_sqi.npy", np.empty((0,), dtype=np.int64))

    with (output_dir / "config.json").open("w") as f:
        serializable = asdict(config)
        serializable["raw_root"] = str(config.raw_root)
        serializable["output_dir"] = str(config.output_dir)
        json.dump(serializable, f, indent=2)

    summary = {
        "records": len(records),
        "records_by_source": source_record_counts,
        "segments": len(all_rows),
        "split": split,
        "segments_by_source": {source: len(rows) for source, rows in source_rows.items()},
        "target_fs": config.target_fs,
        "window_samples": window_samples,
        "step_samples": step_samples,
    }
    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return output_dir


class ECGPCGWindowDataset:
    """Torch-compatible dataset backed by generated segment manifests."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path | None = None,
        return_ecg: bool = True,
        return_pcg: bool = True,
        mmap_mode: str | None = "r",
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.manifest_path.parents[1]
        self.return_ecg = return_ecg
        self.return_pcg = return_pcg
        self.mmap_mode = mmap_mode
        with self.manifest_path.open(newline="") as f:
            self.rows = list(csv.DictReader(f))
        self._arrays: dict[tuple[str, str], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        split = row["split"]
        segment_index = int(row["segment_index"])
        item: dict[str, object] = {
            "segment_id": row["segment_id"],
            "source": row.get("source", ""),
            "record_id": row["record_id"],
            "split": split,
            "segment_index": segment_index,
            "label": int(row["label"]),
            "sqi": int(row["sqi"]),
            "fs": int(row["fs"]),
            "start_sample": int(row["start_sample"]),
            "end_sample": int(row["end_sample"]),
        }
        if self.return_ecg:
            item["ecg"] = np.array(self._load_array(split, "ecg")[segment_index], copy=True)
        if self.return_pcg:
            item["pcg"] = np.array(self._load_array(split, "pcg")[segment_index], copy=True)
        return item

    def _load_array(self, split: str, modality: str) -> np.ndarray:
        key = (split, modality)
        if key not in self._arrays:
            path = self.root_dir / "segments" / f"{split}_{modality}.npy"
            self._arrays[key] = np.load(path, mmap_mode=self.mmap_mode)
        return self._arrays[key]


class PCGWindowDataset(ECGPCGWindowDataset):
    """Dataset for PCG-only PhysioNet 2016 windows."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path | None = None,
        mmap_mode: str | None = "r",
    ) -> None:
        super().__init__(
            manifest_path=manifest_path,
            root_dir=root_dir,
            return_ecg=False,
            return_pcg=True,
            mmap_mode=mmap_mode,
        )
