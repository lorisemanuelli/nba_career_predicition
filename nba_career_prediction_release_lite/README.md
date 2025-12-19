# NBA Career Prediction (Lite, GitHub-friendly)

Authors: Loris Emanuelli, Mateo Milenkoski

This folder keeps the app, models, processed parquet, figures, and report while omitting the large raw CSVs so it stays under GitHub limits. To retrain, download the raw Kaggle dataset and place CSVs into `data/raw/`.

## Contents
- `data/processed/modeling_table.parquet`
- `models/` joblib pipelines
- `scripts/` build + train scripts (paths expect `data/raw/`)
- `app/interactive_app.py` + `app/assets/mvp_projection.mp4`
- `figures/` placeholder/example PNGs
- `reports/ieor242a_nba_career_prediction.{tex,pdf}`
- `requirements.txt`, `Makefile`, `run_app.sh`, `LICENSE`

## Restore raw data
1) Create `data/raw/`
2) Download the Kaggle NBA dataset (same CSV names as in the full release) and drop all CSVs there.
3) Run `python scripts/build_processed_full.py` to regenerate the parquet.
4) Run `python scripts/train_from_processed.py` to retrain models.

## Quickstart (app only)
```bash
pip install -r requirements.txt
./run_app.sh
```
The app will load the shipped parquet and models; raw CSVs are only needed for retraining.
