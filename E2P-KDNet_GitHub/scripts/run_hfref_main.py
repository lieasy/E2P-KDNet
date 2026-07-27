from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str]) -> None:
    print(f"\n===== {name} =====", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def progress_flag(args: argparse.Namespace) -> list[str]:
    return [] if args.progress else ["--no-progress"]


def build_data(args: argparse.Namespace) -> None:
    if args.data_root.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing processed data: {args.data_root}", flush=True)
        return
    run_step(
        "build HFrEF data",
        [
            sys.executable,
            "scripts/build_hfref_lgc2_dataset.py",
            "--folds-root",
            str(args.folds_root),
            "--community-root",
            str(args.community_root),
            "--output-dir",
            str(args.data_root),
            "--target-fs",
            "2000",
            "--window-samples",
            "2560",
            "--step-samples",
            "1280",
            "--align-drop",
            "100",
            "--filter-order",
            "5",
        ],
    )


def train_baseline(args: argparse.Namespace) -> None:
    if args.baseline_root.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing baseline: {args.baseline_root}", flush=True)
        return
    run_step(
        "train HFrEF PCG baseline",
        [
            sys.executable,
            "scripts/train_hfref_pcg_only.py",
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(args.baseline_root),
            "--epochs",
            "120",
            "--batch-size",
            "24",
            "--lr",
            "8e-4",
            "--min-lr",
            "1e-6",
            "--weight-decay",
            "2e-4",
            "--loss",
            "weighted_ce",
            "--positive-weight-scale",
            "0.65",
            "--architecture",
            "res2net_dense",
            "--base-channels",
            "32",
            "--blocks",
            "8",
            "--dropout",
            "0.25",
            "--res2net-scales",
            "4",
            "--max-channels",
            "128",
            "--threshold-mode",
            "val_subject_spec_penalty",
            "--min-val-spec",
            "0.78",
            "--min-val-sens",
            "0.65",
            "--spec-penalty",
            "0.10",
            "--selection-metric",
            "uar",
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            *progress_flag(args),
        ],
    )


def train_teacher(args: argparse.Namespace, task: str, output_dir: Path) -> None:
    if output_dir.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing {task}: {output_dir}", flush=True)
        return
    run_step(
        f"train HFrEF {task}",
        [
            sys.executable,
            "scripts/train_hfref_missing_ecg.py",
            "--task",
            task,
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(output_dir),
            "--epochs",
            "45",
            "--batch-size",
            "32",
            "--lr",
            "5e-4",
            "--min-lr",
            "1e-6",
            "--weight-decay",
            "3e-4",
            "--loss",
            "weighted_ce",
            "--positive-weight-scale",
            "0.75",
            "--threshold-mode",
            "val_subject_spec_penalty",
            "--min-val-spec",
            "0.76",
            "--min-val-sens",
            "0.60",
            "--selection-metric",
            "uar_auc",
            "--auc-tiebreak",
            "0.03",
            "--early-stop-patience",
            "12",
            "--augment",
            "--noise-std",
            "0.003",
            "--max-shift",
            "64",
            "--scale-std",
            "0.05",
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            *progress_flag(args),
        ],
    )


def train_warmup_student(args: argparse.Namespace) -> None:
    if args.warmup_root.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing warm-up student: {args.warmup_root}", flush=True)
        return
    run_step(
        "train HFrEF warm-up student",
        [
            sys.executable,
            "scripts/train_hfref_missing_ecg.py",
            "--task",
            "student_distill",
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(args.warmup_root),
            "--teacher-roots",
            str(args.ecg_teacher_root),
            str(args.multimodal_teacher_root),
            "--teacher-weights",
            "0.8",
            "0.2",
            "--student-init-root",
            str(args.baseline_root),
            "--anchor-root",
            str(args.baseline_root),
            "--epochs",
            "15",
            "--batch-size",
            "32",
            "--lr",
            "3e-5",
            "--min-lr",
            "1e-6",
            "--weight-decay",
            "5e-5",
            "--loss",
            "weighted_ce",
            "--positive-weight-scale",
            "0.65",
            "--distill-loss-mode",
            "additive",
            "--distill-alpha",
            "0.03",
            "--head-distill-alpha",
            "0.03",
            "--feature-distill-alpha",
            "0.0",
            "--anchor-alpha",
            "0.35",
            "--temperature",
            "2.0",
            "--anchor-temperature",
            "2.0",
            "--teacher-correct-only",
            "--teacher-confidence-min",
            "0.70",
            "--freeze-backbone-epochs",
            "3",
            "--threshold-mode",
            "val_subject_spec_penalty",
            "--min-val-spec",
            "0.78",
            "--min-val-sens",
            "0.60",
            "--selection-metric",
            "uar_auc",
            "--early-stop-patience",
            "7",
            "--plateau-patience",
            "3",
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            *progress_flag(args),
        ],
    )


def train_final_student(args: argparse.Namespace) -> None:
    if args.student_root.joinpath("summary.json").exists() and args.skip_existing:
        print(f"Skip existing final student: {args.student_root}", flush=True)
        return
    run_step(
        "train HFrEF E2P-KDNet student",
        [
            sys.executable,
            "scripts/train_hfref_missing_ecg.py",
            "--task",
            "student_distill",
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(args.student_root),
            "--teacher-roots",
            str(args.ecg_teacher_root),
            str(args.multimodal_teacher_root),
            "--teacher-weights",
            "0.85",
            "0.15",
            "--student-init-root",
            str(args.warmup_root),
            "--anchor-root",
            str(args.warmup_root),
            "--epochs",
            "10",
            "--batch-size",
            "32",
            "--lr",
            "8e-6",
            "--min-lr",
            "5e-7",
            "--weight-decay",
            "2e-5",
            "--loss",
            "weighted_ce",
            "--positive-weight-scale",
            "0.70",
            "--distill-loss-mode",
            "additive",
            "--distill-alpha",
            "0.008",
            "--head-distill-alpha",
            "0.008",
            "--feature-distill-alpha",
            "0.30",
            "--anchor-alpha",
            "0.70",
            "--temperature",
            "2.0",
            "--anchor-temperature",
            "2.0",
            "--teacher-correct-only",
            "--teacher-confidence-min",
            "0.78",
            "--freeze-backbone-epochs",
            "2",
            "--threshold-mode",
            "val_subject_spec_penalty",
            "--min-val-spec",
            "0.76",
            "--min-val-sens",
            "0.60",
            "--selection-metric",
            "uar_auc",
            "--auc-tiebreak",
            "0.03",
            "--early-stop-patience",
            "6",
            "--plateau-patience",
            "3",
            "--noise-std",
            "0.002",
            "--max-shift",
            "48",
            "--scale-std",
            "0.03",
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            *progress_flag(args),
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed HFrEF E2P-KDNet main experiment.")
    parser.add_argument("--folds-root", type=Path, default=Path("data/raw/HFrEF_5_folds"))
    parser.add_argument(
        "--community-root",
        type=Path,
        default=Path("data/raw/HFrEF_community_scenario_test_set"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/hfref_lgc2_2000hz"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/hfref_main"))
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["build", "baseline", "teachers", "warmup", "student"],
        default=["build", "baseline", "teachers", "warmup", "student"],
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.baseline_root = args.output_root / "pcg_baseline"
    args.ecg_teacher_root = args.output_root / "teachers" / "ecg_only"
    args.multimodal_teacher_root = args.output_root / "teachers" / "ecg_pcg"
    args.warmup_root = args.output_root / "student_warmup"
    args.student_root = args.output_root / "student"
    return args


def main() -> None:
    args = parse_args()
    if "build" in args.stages:
        build_data(args)
    if "baseline" in args.stages:
        train_baseline(args)
    if "teachers" in args.stages:
        train_teacher(args, "ecg_only", args.ecg_teacher_root)
        train_teacher(args, "teacher", args.multimodal_teacher_root)
    if "warmup" in args.stages:
        train_warmup_student(args)
    if "student" in args.stages:
        train_final_student(args)
    print(f"\nFinal student summary: {args.student_root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
