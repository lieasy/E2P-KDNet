## Repository layout

```text
.
├── data/                  # local data only; ignored by Git
├── scripts/
│   ├── run_physionet_main.py
│   ├── run_hfref_main.py
│   ├── build_*_dataset.py
│   └── train_*.py
├── src/ecg_pcg/
│   ├── lgc2_pytorch.py
│   └── physionet2016.py
└── requirements.txt
```

## Environment

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build from the official PyTorch instructions
when GPU training is required.

## Data preparation

See [data/README.md](data/README.md). Raw data and cohort-specific files are not
included.

Build only the PhysioNet data:

```bash
python scripts/run_physionet_main.py --stages build
```

Build only the HFrEF data:

```bash
python scripts/run_hfref_main.py --stages build
```

Custom source paths can be passed with `--raw-dir`, `--folds-root`, and
`--community-root`.

## Run the main experiments

PhysioNet ten-seed main experiment:

```bash
python scripts/run_physionet_main.py --device cuda
```

For a smoke test with one seed:

```bash
python scripts/run_physionet_main.py --seeds 2026 --device cuda
```

HFrEF five-fold main experiment:

```bash
python scripts/run_hfref_main.py --device cuda
```

Every stage is resumable by default. Use `--no-skip-existing` to rerun existing
outputs, or select stages explicitly:

```bash
python scripts/run_physionet_main.py \
  --stages teacher ecg pcg student calibrate summary \
  --device cuda

python scripts/run_hfref_main.py \
  --stages baseline teachers warmup student \
  --device cuda
```

## Outputs

The default output roots are:

```text
outputs/physionet_main/
outputs/hfref_main/
```

PhysioNet writes per-seed results plus `main_results_summary.csv`. HFrEF writes
fold-level metrics and a summary under `outputs/hfref_main/student/`.

All operating configurations are selected from validation data. Test labels are
not used to break ties during PhysioNet aggregation/threshold selection.

## Scope and reproducibility

The release contains the main training path only. It does not contain the
ablation, adapted-baseline, statistical-analysis, or figure-generation
programs. Exact numerical reproduction also requires the same cohort version,
record/subject splits, software environment, and random seeds.

Before making the repository public, add the license selected by the authors
and the final paper citation.
