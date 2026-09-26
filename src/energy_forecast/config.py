"""Centralized configuration, paths, splits, and feature definitions."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
DATASET_PATH = PROCESSED_DIR / "dataset_ml.parquet"

MODELS_DIR = ROOT / "models"
CHAMPION_MODEL_PATH = MODELS_DIR / "modelo_campeon_hito3.joblib"

REPORTS_DIR = ROOT / "reports"
MODEL_OUTPUTS_DIR = REPORTS_DIR / "model_outputs"
EDA_OUTPUTS_DIR = REPORTS_DIR / "eda_outputs"
CUBE_PATH = EDA_OUTPUTS_DIR / "resumen_distribuidora_ubigeo_tarifa_periodo.parquet"

GEO_DIR = ROOT / "metadata" / "geo"
WEB_DIR = ROOT / "docs"
WEB_DATA_DIR = WEB_DIR / "data"

RANDOM_STATE = 42

SERIES_KEY = ["DISTRIBUIDORA", "UBIGEO", "TARIFA"]
CATEGORICAL_FEATURES = ["DISTRIBUIDORA", "UBIGEO", "TARIFA"]
NUMERIC_FEATURES = [
    "MES",
    "MES_SIN",
    "MES_COS",
    "n_registros",
    "consumo_mediano",
    "consumo_total_mwh",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "RATIO_LAG1",
    "RATIO_LAG2",
    "RATIO_LAG3",
    "ROLLING_MEAN_3",
    "HAS_LAG1",
    "HAS_LAG2",
    "HAS_LAG3",
    "HAS_LAG12",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COL = "TARGET_CONSUMO_MWH"
RESIDUAL_TARGET_COL = "LOG_DELTA"

SPLIT_BOUNDARIES = {
    "TRAIN_MAX": 202412,
    "VAL_MIN": 202501,
    "VAL_MAX": 202503,
    "TEST_MIN": 202504,
    "TEST_MAX": 202507,
}

