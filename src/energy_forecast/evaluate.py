"""Evaluation helpers and static web bundle exporter for GitHub Pages."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import (
    CHAMPION_MODEL_PATH,
    DATASET_PATH,
    GEO_DIR,
    MODEL_OUTPUTS_DIR,
    TARGET_COL,
    WEB_DATA_DIR,
)
from .features import add_model_features
from .train import restore_level


def _sanitize_json(obj):
    """Recursively replace NaN/Inf floats with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 4)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(_sanitize_json(payload), allow_nan=False), encoding="utf-8")


def grouped_error(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute MAE, RMSE, R2, WAPE, and mean residual per segment."""
    rows = []
    for keys, sub in frame.groupby(group_cols, dropna=False, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        abs_sum = float(sub["TARGET_REAL"].abs().sum())
        row.update({
            "OBSERVACIONES": int(len(sub)),
            "MAE_MWh": float(mean_absolute_error(sub["TARGET_REAL"], sub["PRED_CAMPEON"])),
            "RMSE_MWh": float(np.sqrt(mean_squared_error(sub["TARGET_REAL"], sub["PRED_CAMPEON"]))),
            "R2": float(r2_score(sub["TARGET_REAL"], sub["PRED_CAMPEON"])) if len(sub) > 1 else None,
            "WAPE_pct": float(sub["ERROR_ABSOLUTO"].sum() / abs_sum * 100) if abs_sum else None,
            "RESIDUO_MEDIO": float(sub["RESIDUO"].mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def export_web_bundle(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = CHAMPION_MODEL_PATH,
    manifest_path: Path = MODEL_OUTPUTS_DIR / "hito3_run_manifest.json",
    web_data_dir: Path = WEB_DATA_DIR,
) -> Path:
    """Export strict JSON artifacts and GeoJSON for the static web dashboard."""
    web_data_dir.mkdir(parents=True, exist_ok=True)
    raw = add_model_features(pl.read_parquet(dataset_path).to_pandas())

    bundle = joblib.load(model_path)
    model = list(bundle["models"].values())[0] if isinstance(bundle["models"], dict) else bundle["models"]
    features = bundle["features"]

    def score_split(split_name: str) -> pd.DataFrame:
        sub = raw.loc[raw["SPLIT"] == split_name].copy()
        pred_delta = model.predict(sub[features])
        pred_mwh = restore_level(sub, pred_delta)
        out = sub[["DISTRIBUIDORA", "UBIGEO", "TARIFA", "PERIODO", "TARGET_PERIODO"]].copy()
        for col in ("DISTRIBUIDORA", "UBIGEO", "TARIFA"):
            out[col] = out[col].astype(str)
        out["TARGET_REAL"] = sub[TARGET_COL].to_numpy()
        out["PRED_CAMPEON"] = pred_mwh
        out["PRED_REFERENCIA"] = sub["consumo_total_mwh"].to_numpy()
        out["RESIDUO"] = out["TARGET_REAL"] - out["PRED_CAMPEON"]
        out["ERROR_ABSOLUTO"] = out["RESIDUO"].abs()
        return out

    test_eval = score_split("TEST")
    fh_eval = score_split("FUTURE_HOLDOUT")

    geo_src = GEO_DIR / "distritos_concesion_lite.geojson"
    ubigeo_names: dict[str, dict[str, str]] = {}
    if geo_src.is_file():
        shutil.copy2(geo_src, web_data_dir / "distritos.geojson")
        geo = json.loads(geo_src.read_text(encoding="utf-8"))
        for feat in geo.get("features", []):
            p = feat.get("properties", {})
            u = str(p.get("ubigeo", "")).strip().zfill(6)
            ubigeo_names[u] = {
                "distrito": str(p.get("nombre") or p.get("nombdist") or u).title(),
                "provincia": str(p.get("nombre_provincia") or "").title(),
                "departamento": str(p.get("nombre_departamento") or "").title(),
            }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    hist_df = raw.loc[raw["SPLIT"].isin(["TRAIN", "VALIDATION"])].copy()
    hist_monthly = (
        hist_df.groupby(["DISTRIBUIDORA", "PERIODO"], as_index=False, observed=True)["consumo_total_mwh"]
        .sum()
        .sort_values(["DISTRIBUIDORA", "PERIODO"])
    )

    imp_path = MODEL_OUTPUTS_DIR / "hito3_importancia_variables.csv"
    feat_imp = pd.read_csv(imp_path).head(12).to_dict(orient="records") if imp_path.is_file() else []

    by_ubigeo = grouped_error(test_eval, ["DISTRIBUIDORA", "UBIGEO"])
    by_ubigeo["DISTRITO"] = by_ubigeo["UBIGEO"].map(lambda u: ubigeo_names.get(u, {}).get("distrito", u))
    by_ubigeo["DEPARTAMENTO"] = by_ubigeo["UBIGEO"].map(lambda u: ubigeo_names.get(u, {}).get("departamento", ""))

    # Compact row-level records for interactive client-side filtering:
    # [DISTRIBUIDORA, UBIGEO, TARIFA, TARGET_PERIODO, TARGET_REAL, PRED_CAMPEON, PRED_REFERENCIA]
    def compact_rows(df: pd.DataFrame) -> list[list]:
        return [
            [r.DISTRIBUIDORA, r.UBIGEO, r.TARIFA, int(r.TARGET_PERIODO), round(float(r.TARGET_REAL), 3), round(float(r.PRED_CAMPEON), 3), round(float(r.PRED_REFERENCIA), 3)]
            for r in df.itertuples(index=False)
        ]

    summary_payload = {
        "champion": manifest.get("champion", {}),
        "validation_metrics": manifest.get("validation_metrics", []),
        "test_metrics": manifest.get("test_metrics", []),
        "feature_importance": feat_imp,
        "ubigeo_names": ubigeo_names,
        "hist_monthly": hist_monthly.assign(DISTRIBUIDORA=hist_monthly["DISTRIBUIDORA"].astype(str)).to_dict(orient="records"),
    }
    _write_json(web_data_dir / "summary.json", summary_payload)
    _write_json(web_data_dir / "ubigeo_metrics.json", by_ubigeo.to_dict(orient="records"))
    _write_json(web_data_dir / "predictions.json", {
        "test": compact_rows(test_eval),
        "future": compact_rows(fh_eval),
    })
    return web_data_dir
