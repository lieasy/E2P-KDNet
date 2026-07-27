from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_DEFAULTS = list(range(2026, 2036))
EXPERIMENT_DIRS = {
    "teacher": "teacher_ecg_pcg",
    "ecg": "ecg_baseline",
    "pcg": "pcg_baseline",
    "student": "pcg_student_distill",
}


def run_step(name: str, command: list[str]) -> None:
    print(f"\n===== {name} =====", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def train_command(args: argparse.Namespace, seed_root: Path, seed: int, stage: str) -> list[str]:
    mode = "distill" if stage == "student" else stage
    command = [
        sys.executable,
        "scripts/train_missing_ecg_lgc2.py",
        "--dataset",
        "physionet2016",
        "--mode",
        mode,
        "--physionet-root",
        str(args.data_root),
        "--output-root",
        str(seed_root),
        "--epochs",
        str(35 if stage == "student" else 70),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(2e-4 if stage == "student" else 7e-4),
        "--min-lr",
        "1e-6",
        "--weight-decay",
        "5e-4",
        "--loss",
        "weighted_ce",
        "--sampler",
        "record_class",
        "--balanced-sampler",
        "--augment",
        "--noise-std",
        "0.003",
        "--max-shift",
        "128",
        "--scale-std",
        "0.08",
        "--time-mask-ratio",
        "0.04",
        "--time-mask-count",
        "1",
        "--base-channels",
        "32",
        "--blocks",
        "8",
        "--dropout",
        "0.28",
        "--pcg-architecture",
        "res2net_dense",
        "--res2net-scales",
        "4",
        "--max-channels",
        "128",
        "--threshold-mode",
        "val_group",
        "--threshold-min",
        "0.01",
        "--threshold-max",
        "0.90",
        "--threshold-steps",
        "90",
        "--selection-metric",
        "balanced_gap_penalty",
        "--selection-gap-penalty",
        "0.12",
        "--ema-decay",
        "0.995",
        "--ema-start-epoch",
        "5",
        "--early-stop-patience",
        "18",
        "--plateau-patience",
        "6",
        "--device",
        args.device,
        "--seed",
        str(seed),
    ]
    if not args.progress:
        command.append("--no-progress")
    if stage == "student":
        command.extend(
            [
                "--teacher-root",
                str(seed_root / "physionet2016" / EXPERIMENT_DIRS["teacher"]),
                "--student-init-root",
                str(seed_root / "physionet2016" / EXPERIMENT_DIRS["pcg"]),
                "--temperature",
                "2.0",
                "--kd-alpha",
                "0.015",
                "--kd-alpha-final",
                "0.0",
                "--kd-alpha-schedule",
                "decay",
                "--distill-loss",
                "kl",
                "--distill-combine",
                "additive",
                "--distill-filter",
                "none",
                "--teacher-label-blend",
                "0.70",
                "--head-distill-alpha",
                "0.0",
                "--feature-distill-alpha",
                "0.08",
                "--init-from-pcg",
            ]
        )
    return command


def build_data(args: argparse.Namespace) -> None:
    if args.data_root.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing processed data: {args.data_root}", flush=True)
        return
    run_step(
        "build PhysioNet2016 training-a",
        [
            sys.executable,
            "scripts/build_physionet2016_lgc2_dataset.py",
            "--raw-dir",
            str(args.raw_dir),
            "--output-dir",
            str(args.data_root),
            "--target-fs",
            "1000",
            "--window-samples",
            "5000",
            "--step-samples",
            "1000",
            "--align-drop",
            "50",
            "--filter-order",
            "5",
            "--pcg-low-hz",
            "20",
            "--pcg-high-hz",
            "450",
            "--ecg-low-hz",
            "0.5",
            "--ecg-high-hz",
            "100",
        ],
    )


def read_mean(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("mean", {})


def read_best_calibration(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return next(csv.DictReader(handle), {})


def calibrate(args: argparse.Namespace, seed_root: Path, stage: str) -> None:
    checkpoint_root = seed_root / "physionet2016" / EXPERIMENT_DIRS[stage]
    output_dir = seed_root / "physionet2016_calibration" / stage
    if output_dir.joinpath("summary.csv").exists() and args.skip_existing:
        return
    run_step(
        f"calibrate {seed_root.name} {stage}",
        [
            sys.executable,
            "scripts/optimize_physionet2016_calibration.py",
            "--data-root",
            str(args.data_root),
            "--checkpoint-root",
            str(checkpoint_root),
            "--output-dir",
            str(output_dir),
            "--batch-size",
            str(args.posthoc_batch_size),
            "--device",
            args.device,
        ],
    )


def collect_seed_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        seed_root = args.output_root / f"seed_{seed}"
        for stage, dirname in EXPERIMENT_DIRS.items():
            mean = read_mean(seed_root / "physionet2016" / dirname / "summary.json")
            row: dict[str, Any] = {
                "seed": seed,
                "experiment": stage,
                "record_uar": mean.get("training_a_test_record_uar", ""),
                "record_sens": mean.get("training_a_test_record_sens", ""),
                "record_spec": mean.get("training_a_test_record_spec", ""),
                "record_auc": mean.get("training_a_test_record_auc", ""),
            }
            if stage in {"pcg", "student"}:
                cal = read_best_calibration(seed_root / "physionet2016_calibration" / stage / "summary.csv")
                row.update(
                    {
                        "aggregation": cal.get("aggregation", ""),
                        "normalization": cal.get("normalization", ""),
                        "threshold": cal.get("threshold", ""),
                        "selected_record_uar": cal.get("test_record_uar", ""),
                        "selected_record_sens": cal.get("test_record_sens", ""),
                        "selected_record_spec": cal.get("test_record_spec", ""),
                        "selected_record_auc": cal.get("test_record_auc", ""),
                    }
                )
            rows.append(row)
    return rows


def write_summary(args: argparse.Namespace) -> None:
    rows = collect_seed_rows(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with args.output_root.joinpath("main_results_by_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary: list[dict[str, Any]] = []
    for experiment in EXPERIMENT_DIRS:
        group = [row for row in rows if row["experiment"] == experiment]
        item: dict[str, Any] = {"experiment": experiment, "n": len(group)}
        for metric in ("record_uar", "record_sens", "record_spec", "record_auc"):
            values = [float(row[metric]) for row in group if row.get(metric) not in {"", None}]
            if values:
                mean = sum(values) / len(values)
                std = (sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)) ** 0.5
                item[f"{metric}_mean"] = mean
                item[f"{metric}_std"] = std
        summary.append(item)
    fields = list(dict.fromkeys(key for row in summary for key in row))
    with args.output_root.joinpath("main_results_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    args.output_root.joinpath("main_results_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed PhysioNet2016 E2P-KDNet main experiment.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/physionet2016/training-a"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/processed/physionet2016_training_a_5s_1000hz"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/physionet_main"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEED_DEFAULTS)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["build", "teacher", "ecg", "pcg", "student", "calibrate", "summary"],
        default=["build", "teacher", "ecg", "pcg", "student", "calibrate", "summary"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--posthoc-batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "build" in args.stages:
        build_data(args)
    for seed in args.seeds:
        seed_root = args.output_root / f"seed_{seed}"
        for stage in ("teacher", "ecg", "pcg", "student"):
            if stage not in args.stages:
                continue
            expected = seed_root / "physionet2016" / EXPERIMENT_DIRS[stage] / "summary.json"
            if expected.exists() and args.skip_existing:
                print(f"Skip existing {seed=} {stage=}: {expected.parent}", flush=True)
                continue
            run_step(f"PhysioNet2016 {seed=} {stage=}", train_command(args, seed_root, seed, stage))
        if "calibrate" in args.stages:
            for stage in ("pcg", "student"):
                calibrate(args, seed_root, stage)
    if "summary" in args.stages:
        write_summary(args)
        print(f"Summary: {args.output_root / 'main_results_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
