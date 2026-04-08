# ANFIS Optimized for CICIoMT2024

This repository contains a standalone ANFIS implementation for spoofing detection using the CICIoMT2024 dataset.

## Project structure

- `src/anfis_optimized.py` - main ANFIS pipeline
- `scripts/test_anfis.py` - quick validation script
- `requirements.txt` - Python dependencies

## Dataset

The dataset is included in the repository under `data/`.

The code also accepts the CSV in one of these locations:

- `data/dataset_corrigido_20260225_004659.csv`
- `datasets/dataset_corrigido_20260225_004659.csv`
- repository root as `dataset_corrigido_20260225_004659.csv`

The script expects a numeric `label` column with values `0` and `1`.

## Setup

```bash
pip install -r requirements.txt
```

## Run the main pipeline

```bash
python src/anfis_optimized.py
```

Optional dataset path:

```bash
python src/anfis_optimized.py --dataset data/dataset_corrigido_20260225_004659.csv
```

## Run the quick test

```bash
python scripts/test_anfis.py
```

## Run the automated tests

```bash
python -m unittest discover -s tests
```

## Notes

- The code uses an optimized ANFIS with K-means initialization, adaptive learning rate, momentum, and ensemble voting.
- Output reports are ignored by default in `.gitignore`.
