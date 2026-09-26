"""Calendar-exact lag engineering, temporal splits, and anti-leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from .config import CATEGORICAL_FEATURES, RESIDUAL_TARGET_COL, SERIES_KEY, SPLIT_BOUNDARIES, TARGET_COL


def period_to_month_index(col_name: str) -> pl.Expr:
    """Convert YYYYMM integer column to monotonic month index."""
    val = pl.col(col_name).cast(pl.Int32)
    return (val // 100) * 12 + (val % 100)


def add_calendar_lags_and_target(cube_df: pl.DataFrame) -> pl.DataFrame:
    """Compute calendar-exact lags (1, 2, 3, 12) and t+1 target using MES_IDX joins."""
    df = cube_df.with_columns([
        (pl.col("PERIODO").cast(pl.Int32) // 100).alias("ANIO"),
        (pl.col("PERIODO").cast(pl.Int32) % 100).cast(pl.Int8).alias("MES"),
        period_to_month_index("PERIODO").alias("MES_IDX"),
    ])

    features = df
    for offset in (1, 2, 3, 12):
        lag_source = df.select(
            *SERIES_KEY,
            (pl.col("MES_IDX") + offset).alias("MES_IDX"),
            pl.col("consumo_total_mwh").alias(f"lag_{offset}"),
        )
        features = features.join(lag_source, on=SERIES_KEY + ["MES_IDX"], how="left")

    target_source = df.select(
        *SERIES_KEY,
        (pl.col("MES_IDX") - 1).alias("MES_IDX"),
        pl.col("PERIODO").cast(pl.Int32).alias("TARGET_PERIODO"),
        pl.col("consumo_total_mwh").alias(TARGET_COL),
    )
    features = features.join(target_source, on=SERIES_KEY + ["MES_IDX"], how="left")

    modelable = features.drop_nulls([TARGET_COL]).with_columns([
        (2 * np.pi * pl.col("MES").cast(pl.Float64) / 12.0).sin().alias("MES_SIN"),
        (2 * np.pi * pl.col("MES").cast(pl.Float64) / 12.0).cos().alias("MES_COS"),
        pl.col("lag_1").is_not_null().cast(pl.Int8).alias("HAS_LAG1"),
        pl.col("lag_2").is_not_null().cast(pl.Int8).alias("HAS_LAG2"),
        pl.col("lag_3").is_not_null().cast(pl.Int8).alias("HAS_LAG3"),
        pl.col("lag_12").is_not_null().cast(pl.Int8).alias("HAS_LAG12"),
    ])
    return modelable


def assign_temporal_splits(df: pl.DataFrame) -> pl.DataFrame:
    """Assign strictly non-overlapping temporal splits based on TARGET_PERIODO."""
    b = SPLIT_BOUNDARIES
    return df.with_columns(
        pl.when(pl.col("TARGET_PERIODO") <= b["TRAIN_MAX"])
        .then(pl.lit("TRAIN"))
        .when((pl.col("TARGET_PERIODO") >= b["VAL_MIN"]) & (pl.col("TARGET_PERIODO") <= b["VAL_MAX"]))
        .then(pl.lit("VALIDATION"))
        .when((pl.col("TARGET_PERIODO") >= b["TEST_MIN"]) & (pl.col("TARGET_PERIODO") <= b["TEST_MAX"]))
        .then(pl.lit("TEST"))
        .otherwise(pl.lit("FUTURE_HOLDOUT"))
        .alias("SPLIT")
    )


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered ratio, rolling mean, and LOG_DELTA columns for modeling."""
    out = df.copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("category")
    out[RESIDUAL_TARGET_COL] = np.log1p(out[TARGET_COL]) - np.log1p(out["consumo_total_mwh"])
    out["RATIO_LAG1"] = (out["consumo_total_mwh"] + 1) / (out["lag_1"] + 1)
    out["RATIO_LAG2"] = (out["consumo_total_mwh"] + 1) / (out["lag_2"] + 1)
    out["RATIO_LAG3"] = (out["consumo_total_mwh"] + 1) / (out["lag_3"] + 1)
    out["ROLLING_MEAN_3"] = np.nanmean(
        np.vstack([out["consumo_total_mwh"], out["lag_1"], out["lag_2"]]), axis=0
    )
    return out


def run_anti_leakage_checks(df: pl.DataFrame) -> dict[str, bool]:
    """Run core temporal integrity and anti-leakage assertions on the prepared dataset."""
    checks: dict[str, bool] = {}
    checks["periodo_strictly_before_target"] = bool((df["PERIODO"] < df["TARGET_PERIODO"]).all())

    p_idx = (df["PERIODO"].cast(pl.Int32) // 100) * 12 + (df["PERIODO"].cast(pl.Int32) % 100)
    t_idx = (df["TARGET_PERIODO"].cast(pl.Int32) // 100) * 12 + (df["TARGET_PERIODO"].cast(pl.Int32) % 100)
    checks["target_is_exact_next_month"] = bool(((t_idx - p_idx) == 1).all())

    dup_count = df.group_by(SERIES_KEY + ["PERIODO"]).len().filter(pl.col("len") > 1).height
    checks["unique_series_period_key"] = dup_count == 0

    limits = {
        row[0]: (row[1], row[2])
        for row in df.group_by("SPLIT").agg(
            pl.col("TARGET_PERIODO").min().alias("min_t"),
            pl.col("TARGET_PERIODO").max().alias("max_t"),
        ).rows()
    }
    checks["train_before_validation"] = limits["TRAIN"][1] < limits["VALIDATION"][0]
    checks["validation_before_test"] = limits["VALIDATION"][1] < limits["TEST"][0]
    if "FUTURE_HOLDOUT" in limits:
        checks["test_before_future_holdout"] = limits["TEST"][1] < limits["FUTURE_HOLDOUT"][0]
    return checks

