"""Exporta todos los datos y predicciones oficiales de dashboard.py a JSON compactos para la web estática."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
EDA_DIR = ROOT / "reports" / "eda_outputs"
OUT_DIR = ROOT / "reports" / "model_outputs"
MODELS_DIR = ROOT / "models"
GEO_DIR = ROOT / "metadata" / "geo"
WEB_DATA_DIR = ROOT / "web" / "public" / "data"

CUBE_PATH = EDA_DIR / "resumen_distribuidora_ubigeo_tarifa_periodo.parquet"
CHAMPION_MODEL_PATH = MODELS_DIR / "modelo_campeon_hito3.joblib"


def add_months_ym(ym: int, delta: int) -> int:
    y, m = divmod(int(ym), 100)
    idx = y * 12 + (m - 1) + delta
    ny, nm = divmod(idx, 12)
    return ny * 100 + (nm + 1)


def load_geo_metadata() -> list[dict]:
    lite_path = GEO_DIR / "distritos_concesion_lite.geojson"
    full_path = GEO_DIR / "distritos_concesion.geojson"
    src = lite_path if lite_path.is_file() else full_path
    with src.open(encoding="utf-8") as f:
        geo = json.load(f)
    seen = set()
    rows = []
    for feat in geo.get("features", []):
        p = feat.get("properties", {})
        u = str(p.get("ubigeo", "")).strip().zfill(6)
        if not u or u in seen:
            continue
        seen.add(u)
        rows.append({
            "u": u,
            "d": str(p.get("nombre") or p.get("nombdist") or u).strip(),
            "p": str(p.get("nombre_provincia") or "").strip(),
            "dep": str(p.get("nombre_departamento") or "").strip(),
            "up": str(p.get("ubigeo_provincia", u[:4])).strip().zfill(4),
            "ud": str(p.get("ubigeo_departamento", u[:2])).strip().zfill(2),
        })
    return sorted(rows, key=lambda r: r["u"])


def build_product_regime(
    cube: pd.DataFrame,
    artifact: object,
    horizon_months: int,
    gwh_ratio_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(artifact, dict) and "models" in artifact:
        mode = artifact.get("mode") or artifact.get("strategy", "global")
        models_map = artifact["models"]
        feature_names = list(artifact["features"])
    else:
        mode = "global"
        models_map = {"GLOBAL": artifact}
        feature_names = list(artifact.feature_name_)

    monthly_tot = (
        cube.groupby(["DISTRIBUIDORA", "PERIODO"], as_index=False)["consumo_total_mwh"]
        .sum()
        .sort_values(["DISTRIBUIDORA", "PERIODO"])
    )
    anomalous_periods: dict[str, set[int]] = {"ENOSA": set(), "HIDRANDINA": set()}
    anomaly_summary_rows = []
    for dist in monthly_tot["DISTRIBUIDORA"].unique():
        sub = monthly_tot.loc[monthly_tot["DISTRIBUIDORA"] == dist].sort_values("PERIODO").copy()
        sub["roll_med_gwh"] = sub["consumo_total_mwh"].rolling(5, center=True, min_periods=2).median()
        sub["gwh_ratio"] = sub["consumo_total_mwh"] / sub["roll_med_gwh"]
        bad = sub.loc[sub["gwh_ratio"] < gwh_ratio_threshold]
        anomalous_periods[str(dist)] = set(bad["PERIODO"].astype(int).tolist())
        for r in bad.itertuples(index=False):
            anomaly_summary_rows.append({
                "DISTRIBUIDORA": str(r.DISTRIBUIDORA),
                "PERIODO": int(r.PERIODO),
                "Real_Original_GWh": round(float(r.consumo_total_mwh) / 1e3, 4),
                "Mediana_Movil_GWh": round(float(r.roll_med_gwh) / 1e3, 4),
                "Ratio_GWh": round(float(r.gwh_ratio), 4),
            })

    lookup: dict[tuple[tuple[str, str, str], int], tuple[float, float, float]] = {}
    series_by_dist: dict[str, set[tuple[str, str, str]]] = {"ENOSA": set(), "HIDRANDINA": set()}

    for row in cube.itertuples(index=False):
        dist = str(row.DISTRIBUIDORA)
        key = (dist, str(row.UBIGEO).strip().zfill(6), str(row.TARIFA))
        per = int(row.PERIODO)
        series_by_dist.setdefault(dist, set()).add(key)
        if per not in anomalous_periods.get(dist, set()):
            lookup[(key, per)] = (float(row.consumo_total_mwh), float(row.n_registros), float(row.consumo_mediano))

    def predict_step(keys: list[tuple[str, str, str]], base_period: int, target_period: int, tipo: str) -> list[dict]:
        rows, valid_keys, base_consumos = [], [], []
        for key in keys:
            base_val = lookup.get((key, base_period))
            if base_val is None:
                continue
            c_t, n_reg, c_med = base_val
            l1 = lookup.get((key, add_months_ym(base_period, -1)))
            l2 = lookup.get((key, add_months_ym(base_period, -2)))
            l3 = lookup.get((key, add_months_ym(base_period, -3)))
            l12 = lookup.get((key, add_months_ym(base_period, -12)))
            lag1 = l1[0] if l1 is not None else np.nan
            lag2 = l2[0] if l2 is not None else np.nan
            lag3 = l3[0] if l3 is not None else np.nan
            lag12 = l12[0] if l12 is not None else np.nan
            mes = base_period % 100
            valid_vals = [v for v in (c_t, lag1, lag2) if not np.isnan(v)]
            rows.append({
                "DISTRIBUIDORA": key[0],
                "UBIGEO": key[1],
                "TARIFA": key[2],
                "MES": mes,
                "MES_SIN": float(np.sin(2 * np.pi * mes / 12.0)),
                "MES_COS": float(np.cos(2 * np.pi * mes / 12.0)),
                "n_registros": n_reg,
                "consumo_mediano": c_med,
                "consumo_total_mwh": c_t,
                "lag_1": lag1,
                "lag_2": lag2,
                "lag_3": lag3,
                "lag_12": lag12,
                "RATIO_LAG1": (c_t + 1.0) / (lag1 + 1.0) if not np.isnan(lag1) else np.nan,
                "RATIO_LAG2": (c_t + 1.0) / (lag2 + 1.0) if not np.isnan(lag2) else np.nan,
                "RATIO_LAG3": (c_t + 1.0) / (lag3 + 1.0) if not np.isnan(lag3) else np.nan,
                "ROLLING_MEAN_3": float(np.mean(valid_vals)),
                "HAS_LAG1": int(not np.isnan(lag1)),
                "HAS_LAG2": int(not np.isnan(lag2)),
                "HAS_LAG3": int(not np.isnan(lag3)),
                "HAS_LAG12": int(not np.isnan(lag12)),
            })
            valid_keys.append((key, n_reg, c_med))
            base_consumos.append(c_t)

        if not rows:
            return []
        X_step = pd.DataFrame(rows)
        for col in ("DISTRIBUIDORA", "UBIGEO", "TARIFA"):
            X_step[col] = X_step[col].astype("category")

        if mode in {"global", "Global"}:
            pred_delta = models_map["GLOBAL"].predict(X_step[feature_names])
            pred_mwh = np.clip(np.expm1(np.log1p(np.array(base_consumos)) + pred_delta), 0, None)
        elif mode == "stacking_l1":
            deltas = np.column_stack([models_map[n].predict(X_step[feature_names]) for n in artifact["model_order"]])
            pred_delta = artifact["stacker"].predict(deltas)
            pred_mwh = np.clip(np.expm1(np.log1p(np.array(base_consumos)) + pred_delta), 0, None)
        elif mode == "blend":
            levels = np.column_stack([
                np.clip(np.expm1(np.log1p(np.array(base_consumos)) + models_map[n].predict(X_step[feature_names])), 0, None)
                for n in artifact["model_order"]
            ])
            pred_mwh = levels @ artifact["weights"]
        else:
            if mode == "Distribuidora":
                seg_col = X_step["DISTRIBUIDORA"].astype(str)
            elif mode == "TipoCliente":
                seg_col = np.where(X_step["TARIFA"].astype(str).str.startswith("MT"), "MT", "OTROS")
            else:
                seg_col = (
                    X_step["DISTRIBUIDORA"].astype(str)
                    + "_"
                    + np.where(X_step["TARIFA"].astype(str).str.startswith("MT"), "MT", "OTROS")
                )
            seg_series = pd.Series(seg_col, index=X_step.index)
            pred_delta = np.zeros(len(X_step))
            for seg_key, mod in models_map.items():
                mask = (seg_series == seg_key).to_numpy()
                if mask.any():
                    pred_delta[mask] = mod.predict(X_step.loc[mask, feature_names])
            pred_mwh = np.clip(np.expm1(np.log1p(np.array(base_consumos)) + pred_delta), 0, None)

        out = []
        for (key, n_reg, c_med), val in zip(valid_keys, pred_mwh):
            val_f = float(val)
            lookup[(key, target_period)] = (val_f, n_reg, c_med)
            out.append({
                "DISTRIBUIDORA": key[0],
                "UBIGEO": key[1],
                "TARIFA": key[2],
                "PERIODO": target_period,
                "consumo_total_mwh": val_f,
                "TIPO": tipo,
            })
        return out

    generated: list[dict] = []
    hid_keys_sorted = sorted(series_by_dist.get("HIDRANDINA", set()))
    curr = 202210
    while curr < 202608:
        nxt = add_months_ym(curr, 1)
        is_missing_hid = nxt == 202211 or nxt >= 202508
        is_anom_hid = nxt in anomalous_periods.get("HIDRANDINA", set())
        if is_missing_hid or is_anom_hid:
            tipo_lbl = "Reconstruido (Anomalía)" if is_anom_hid else "Reconstruido (Faltante)"
            generated.extend(predict_step(hid_keys_sorted, curr, nxt, tipo_lbl))
        curr = nxt

    enosa_keys_sorted = sorted(series_by_dist.get("ENOSA", set()))
    for anom_p in sorted(anomalous_periods.get("ENOSA", set())):
        prev_p = add_months_ym(anom_p, -1)
        generated.extend(predict_step(enosa_keys_sorted, prev_p, anom_p, "Reconstruido (Anomalía)"))

    all_active_keys = enosa_keys_sorted + hid_keys_sorted
    curr = 202608
    for _ in range(horizon_months):
        nxt = add_months_ym(curr, 1)
        generated.extend(predict_step(all_active_keys, curr, nxt, "Pronóstico Futuro"))
        curr = nxt

    gen_df = pd.DataFrame(generated)
    anom_df = pd.DataFrame(anomaly_summary_rows)
    return gen_df, anom_df, anomalous_periods


def main() -> None:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    geo_out = WEB_DATA_DIR / "geo"
    geo_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy GeoJSON files
    shutil.copy2(GEO_DIR / "departamentos_concesion.geojson", geo_out / "departamentos.geojson")
    shutil.copy2(GEO_DIR / "provincias_concesion.geojson", geo_out / "provincias.geojson")
    shutil.copy2(GEO_DIR / "distritos_concesion_lite.geojson", geo_out / "distritos.geojson")

    # 2. Load core datasets & build shared dictionaries
    cube = pd.read_parquet(CUBE_PATH)
    cube["PERIODO"] = cube["PERIODO"].astype(int)
    cube["UBIGEO"] = cube["UBIGEO"].astype(str).str.strip().str.zfill(6)
    cube["DISTRIBUIDORA"] = cube["DISTRIBUIDORA"].astype(str)
    cube["TARIFA"] = cube["TARIFA"].astype(str)

    h3_preds = pd.read_parquet(OUT_DIR / "predicciones_test_comparativa.parquet")
    h3_hist = pd.read_parquet(OUT_DIR / "serie_historica_real_completa.parquet")

    fh_raw = pl.read_parquet(ROOT / "data" / "processed" / "dataset_ml.parquet").filter(
        pl.col("SPLIT") == "FUTURE_HOLDOUT"
    ).to_pandas()

    geo_meta = load_geo_metadata()
    geo_ubigeo_set = {r["u"] for r in geo_meta}

    all_ubigeos = sorted(
        set(cube["UBIGEO"].unique())
        | set(h3_preds["UBIGEO"].astype(str).str.strip().str.zfill(6).unique())
        | set(h3_hist["UBIGEO"].astype(str).str.strip().str.zfill(6).unique())
        | set(fh_raw["UBIGEO"].astype(str).str.strip().str.zfill(6).unique())
        | geo_ubigeo_set
    )
    geo_by_u = {r["u"]: r for r in geo_meta}
    ubigeo_list = [
        geo_by_u.get(u, {"u": u, "d": u, "p": "", "dep": "", "up": u[:4], "ud": u[:2]})
        for u in all_ubigeos
    ]
    u_idx = {r["u"]: i for i, r in enumerate(ubigeo_list)}

    dist_list = sorted(set(cube["DISTRIBUIDORA"].unique()) | {"ENOSA", "HIDRANDINA"})
    d_idx = {d: i for i, d in enumerate(dist_list)}

    tarifa_list = sorted(
        set(cube["TARIFA"].unique())
        | set(h3_preds["TARIFA"].astype(str).unique())
        | set(h3_hist["TARIFA"].astype(str).unique())
        | set(fh_raw["TARIFA"].astype(str).unique())
    )
    t_idx = {t: i for i, t in enumerate(tarifa_list)}

    tipo_list = [
        "Real",
        "Real (Anomalía Original)",
        "Reconstruido (Anomalía)",
        "Reconstruido (Faltante)",
        "Pronóstico Futuro",
    ]
    tipo_idx = {tp: i for i, tp in enumerate(tipo_list)}

    with (WEB_DATA_DIR / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "distribuidoras": dist_list,
                "tarifas": tarifa_list,
                "tipos": tipo_list,
                "ubigeos": ubigeo_list,
            },
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # 3. Export Product Mode (base + 3 exact threshold regimes across 0.50..0.95)
    artifact = joblib.load(CHAMPION_MODEL_PATH)
    base_rows = [
        [
            d_idx[str(r.DISTRIBUIDORA)],
            u_idx[str(r.UBIGEO)],
            t_idx[str(r.TARIFA)],
            int(r.PERIODO),
            round(float(r.consumo_total_mwh), 4),
        ]
        for r in cube.itertuples(index=False)
    ]

    regimes = []
    # Exact threshold intervals derived from monthly median ratios:
    # <0.5615 -> 0 anomalies; [0.5615, 0.7679) -> 1 anomaly; >=0.7679 -> 3 anomalies
    for label, thr_val, t_min, t_max in [
        ("0.50 - 0.55", 0.50, 0.50, 0.56),
        ("0.60 - 0.75", 0.60, 0.56, 0.77),
        ("0.80 - 0.95", 0.80, 0.77, 0.96),
    ]:
        gen_df, anom_df, anom_periods = build_product_regime(cube, artifact, 6, thr_val)
        gen_rows = [
            [
                d_idx[str(r.DISTRIBUIDORA)],
                u_idx[str(r.UBIGEO)],
                t_idx[str(r.TARIFA)],
                int(r.PERIODO),
                round(float(r.consumo_total_mwh), 4),
                tipo_idx[str(r.TIPO)],
            ]
            for r in gen_df.itertuples(index=False)
        ]
        anom_keys = [
            [d_idx[dist], int(p)]
            for dist, periods in anom_periods.items()
            for p in sorted(periods)
        ]
        regimes.append({
            "label": label,
            "threshold_min": t_min,
            "threshold_max": t_max,
            "anomalous_keys": anom_keys,
            "anomalies": anom_df.to_dict(orient="records"),
            "generated": gen_rows,
        })

    with (WEB_DATA_DIR / "product.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"base": base_rows, "regimes": regimes},
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # 4. Export Hito 3 Mode
    with (OUT_DIR / "hito3_run_manifest.json").open(encoding="utf-8") as f:
        manifest = json.load(f)

    h3_pred_rows = [
        [
            d_idx[str(r.DISTRIBUIDORA)],
            u_idx[str(r.UBIGEO).strip().zfill(6)],
            t_idx[str(r.TARIFA)],
            int(r.PERIODO),
            int(r.TARGET_PERIODO),
            round(float(r.TARGET_REAL), 4),
            round(float(r.PRED_REFERENCIA), 4),
            round(float(r.PRED_CAMPEON), 4),
        ]
        for r in h3_preds.itertuples(index=False)
    ]
    h3_hist_rows = [
        [
            d_idx[str(r.DISTRIBUIDORA)],
            u_idx[str(r.UBIGEO).strip().zfill(6)],
            t_idx[str(r.TARIFA)],
            int(r.PERIODO),
            round(float(r.consumo_total_mwh), 4),
        ]
        for r in h3_hist.itertuples(index=False)
    ]

    h3_payload = {
        "manifest": {
            "run_name": manifest.get("run_name"),
            "executed_at": manifest.get("executed_at"),
            "champion": manifest.get("champion"),
            "splits": manifest.get("splits"),
            "tuning_metric": manifest.get("tuning_metric"),
            "selection_metric": manifest.get("selection_metric"),
        },
        "metrics_test": pd.read_parquet(OUT_DIR / "metricas_hito3_comparativa.parquet").to_dict(orient="records"),
        "metrics_val": pd.read_parquet(OUT_DIR / "metricas_hito3_validation.parquet").to_dict(orient="records"),
        "dist_metrics": pd.read_parquet(OUT_DIR / "metricas_hito3_por_distribuidora.parquet").to_dict(orient="records"),
        "tariff_metrics": pd.read_parquet(OUT_DIR / "metricas_hito3_por_tarifa.parquet").to_dict(orient="records"),
        "ubigeo_metrics": pd.read_parquet(OUT_DIR / "hito3_errores_por_ubigeo.parquet").to_dict(orient="records"),
        "period_metrics": pd.read_parquet(OUT_DIR / "hito3_errores_por_mes.parquet").to_dict(orient="records"),
        "range_metrics": pd.read_parquet(OUT_DIR / "hito3_errores_por_rango_consumo.parquet").to_dict(orient="records"),
        "predictions": h3_pred_rows,
        "history": h3_hist_rows,
    }
    with (WEB_DATA_DIR / "hito3.json").open("w", encoding="utf-8") as f:
        json.dump(h3_payload, f, ensure_ascii=False, separators=(",", ":"))

    # 5. Export Future Holdout Mode
    for col in ("DISTRIBUIDORA", "UBIGEO", "TARIFA"):
        fh_raw[col] = fh_raw[col].astype("category")
    fh_raw["RATIO_LAG1"] = (fh_raw["consumo_total_mwh"] + 1) / (fh_raw["lag_1"] + 1)
    fh_raw["RATIO_LAG2"] = (fh_raw["consumo_total_mwh"] + 1) / (fh_raw["lag_2"] + 1)
    fh_raw["RATIO_LAG3"] = (fh_raw["consumo_total_mwh"] + 1) / (fh_raw["lag_3"] + 1)
    fh_raw["ROLLING_MEAN_3"] = np.nanmean(
        np.vstack([fh_raw["consumo_total_mwh"], fh_raw["lag_1"], fh_raw["lag_2"]]), axis=0
    )
    model = list(artifact["models"].values())[0] if isinstance(artifact["models"], dict) else artifact["models"]
    features = artifact["features"]
    pred_delta = model.predict(fh_raw[features])
    pred_mwh = np.clip(np.expm1(np.log1p(fh_raw["consumo_total_mwh"].to_numpy()) + pred_delta), 0, None)

    fh_rows = [
        [
            d_idx[str(r.DISTRIBUIDORA)],
            u_idx[str(r.UBIGEO).strip().zfill(6)],
            t_idx[str(r.TARIFA)],
            int(r.PERIODO),
            int(r.TARGET_PERIODO),
            round(float(r.TARGET_CONSUMO_MWH), 4),
            round(float(pm), 4),
            round(float(r.consumo_total_mwh), 4),
        ]
        for r, pm in zip(fh_raw.itertuples(index=False), pred_mwh)
    ]
    with (WEB_DATA_DIR / "future_holdout.json").open("w", encoding="utf-8") as f:
        json.dump({"predictions": fh_rows}, f, ensure_ascii=False, separators=(",", ":"))

    # 6. Export Hito 2 Baseline Mode (exact metrics from notebooks/04_baseline.ipynb)
    hito2_payload = {
        "metrics": [
            {"CONJUNTO": "VALIDATION", "MODELO": "Referencia temporal", "MAE": 12.993970, "RMSE": 77.647109, "R2": 0.992020, "MEJORA_MAE_PCT": 0.000000},
            {"CONJUNTO": "VALIDATION", "MODELO": "Decision Tree", "MAE": 15.000309, "RMSE": 100.560213, "R2": 0.986615, "MEJORA_MAE_PCT": -15.440539},
            {"CONJUNTO": "TEST", "MODELO": "Referencia temporal", "MAE": 9.451325, "RMSE": 54.059452, "R2": 0.996050, "MEJORA_MAE_PCT": 0.000000},
            {"CONJUNTO": "TEST", "MODELO": "Decision Tree", "MAE": 10.991295, "RMSE": 55.773614, "R2": 0.995796, "MEJORA_MAE_PCT": -16.293691},
        ],
        "dist_metrics": [
            {"DISTRIBUIDORA": "ENOSA", "MODELO": "Referencia temporal", "MAE": 11.405249, "RMSE": 61.584756, "R2": 0.992856, "MEJORA_MAE_PCT": 0.000000},
            {"DISTRIBUIDORA": "ENOSA", "MODELO": "Decision Tree", "MAE": 12.695292, "RMSE": 67.550174, "R2": 0.991405, "MEJORA_MAE_PCT": -11.310956},
            {"DISTRIBUIDORA": "HIDRANDINA", "MODELO": "Referencia temporal", "MAE": 7.954384, "RMSE": 47.494234, "R2": 0.997493, "MEJORA_MAE_PCT": 0.000000},
            {"DISTRIBUIDORA": "HIDRANDINA", "MODELO": "Decision Tree", "MAE": 9.685828, "RMSE": 44.699404, "R2": 0.997780, "MEJORA_MAE_PCT": -21.767164},
        ],
        "tariff_metrics": [
            {"TARIFA": "BT5B", "OBSERVACIONES": 2020, "MAE_REFERENCIA": 13.005570, "MAE_DECISION_TREE": 15.261532},
            {"TARIFA": "MT3", "OBSERVACIONES": 672, "MAE_REFERENCIA": 17.449418, "MAE_DECISION_TREE": 20.625259},
            {"TARIFA": "MT4", "OBSERVACIONES": 476, "MAE_REFERENCIA": 3.568891, "MAE_DECISION_TREE": 3.734006},
            {"TARIFA": "MT2", "OBSERVACIONES": 394, "MAE_REFERENCIA": 9.366598, "MAE_DECISION_TREE": 9.922676},
            {"TARIFA": "BT6", "OBSERVACIONES": 392, "MAE_REFERENCIA": 0.289607, "MAE_DECISION_TREE": 0.914126},
            {"TARIFA": "BT3", "OBSERVACIONES": 241, "MAE_REFERENCIA": 3.885958, "MAE_DECISION_TREE": 3.908991},
            {"TARIFA": "BT4", "OBSERVACIONES": 170, "MAE_REFERENCIA": 1.628563, "MAE_DECISION_TREE": 2.328800},
            {"TARIFA": "BT5D", "OBSERVACIONES": 161, "MAE_REFERENCIA": 2.509632, "MAE_DECISION_TREE": 2.497102},
            {"TARIFA": "BT2", "OBSERVACIONES": 108, "MAE_REFERENCIA": 1.258102, "MAE_DECISION_TREE": 1.402842},
            {"TARIFA": "BT5A", "OBSERVACIONES": 70, "MAE_REFERENCIA": 4.681835, "MAE_DECISION_TREE": 4.918452},
            {"TARIFA": "BT8", "OBSERVACIONES": 64, "MAE_REFERENCIA": 0.003008, "MAE_DECISION_TREE": 0.238513},
            {"TARIFA": "BT5C", "OBSERVACIONES": 44, "MAE_REFERENCIA": 0.264902, "MAE_DECISION_TREE": 0.379729},
            {"TARIFA": "BT5E", "OBSERVACIONES": 28, "MAE_REFERENCIA": 5.233179, "MAE_DECISION_TREE": 5.000081},
            {"TARIFA": "AT2", "OBSERVACIONES": 4, "MAE_REFERENCIA": 9.273536, "MAE_DECISION_TREE": 16.830756},
            {"TARIFA": "MT2E", "OBSERVACIONES": 4, "MAE_REFERENCIA": 10.876849, "MAE_DECISION_TREE": 19.243766},
        ],
    }
    with (WEB_DATA_DIR / "hito2.json").open("w", encoding="utf-8") as f:
        json.dump(hito2_payload, f, ensure_ascii=False, separators=(",", ":"))

    print("Export complete:")
    for p in sorted(WEB_DATA_DIR.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(WEB_DATA_DIR)}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()

