"""Training, expanding calendar CV, hyperparameter tuning, and champion selection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV

from .config import (
    CATEGORICAL_FEATURES,
    CHAMPION_MODEL_PATH,
    DATASET_PATH,
    FEATURES,
    MODEL_OUTPUTS_DIR,
    RANDOM_STATE,
    RESIDUAL_TARGET_COL,
    TARGET_COL,
)
from .features import add_model_features


def expanding_calendar_cv(
    frame: pd.DataFrame, n_splits: int = 3, validation_months: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build strictly chronological expanding-window CV splits over PERIODO."""
    periods = sorted(frame["PERIODO"].astype(int).unique())
    while n_splits >= 2 and len(periods) - n_splits * validation_months < 3:
        n_splits -= 1
    splits = []
    for fold in range(n_splits):
        validation_end = len(periods) - (n_splits - 1 - fold) * validation_months
        validation_start = validation_end - validation_months
        train_periods = periods[:validation_start]
        validation_periods = periods[validation_start:validation_end]
        train_idx = frame.index[frame["PERIODO"].astype(int).isin(train_periods)].to_numpy()
        validation_idx = frame.index[frame["PERIODO"].astype(int).isin(validation_periods)].to_numpy()
        if max(train_periods) >= min(validation_periods):
            raise AssertionError("Temporal leakage detected in CV split")
        splits.append((train_idx, validation_idx))
    return splits


def restore_level(frame: pd.DataFrame, predicted_delta: np.ndarray) -> np.ndarray:
    """Reconstruct MWh predictions from LOG_DELTA predictions."""
    return np.clip(np.expm1(np.log1p(frame["consumo_total_mwh"].to_numpy()) + predicted_delta), 0, None)


def compute_metrics(
    y_true: np.ndarray, prediction: np.ndarray, reference_mae: float | None = None
) -> dict[str, float | None]:
    """Compute MAE, RMSE, R2, WAPE, and MAE improvement vs. persistence."""
    mae = float(mean_absolute_error(y_true, prediction))
    wape = float(np.abs(y_true - prediction).sum() / np.abs(y_true).sum() * 100) if np.abs(y_true).sum() else 0.0
    return {
        "MAE_MWh": mae,
        "RMSE_MWh": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)),
        "WAPE_pct": wape,
        "MEJORA_MAE_pct": None if reference_mae is None else float((reference_mae - mae) / reference_mae * 100),
    }


def train_and_select(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = CHAMPION_MODEL_PATH,
    output_dir: Path = MODEL_OUTPUTS_DIR,
    n_iter: int = 12,
) -> dict:
    """Run CV tuning in TRAIN, select champion in VALIDATION, and evaluate once on blind TEST."""
    raw = add_model_features(pl.read_parquet(dataset_path).to_pandas())
    train_df = raw.loc[raw["SPLIT"] == "TRAIN"].sort_values("PERIODO").reset_index(drop=True)
    val_df = raw.loc[raw["SPLIT"] == "VALIDATION"].sort_values("PERIODO").reset_index(drop=True)
    test_df = raw.loc[raw["SPLIT"] == "TEST"].sort_values("PERIODO").reset_index(drop=True)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True).sort_values("PERIODO").reset_index(drop=True)

    cv_splits = expanding_calendar_cv(train_df)
    search_specs = {
        "LightGBM": (
            lgb.LGBMRegressor(objective="regression_l1", random_state=RANDOM_STATE, n_jobs=2, verbosity=-1),
            {
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [15, 31, 63],
                "min_child_samples": [20, 35, 50],
                "n_estimators": [120, 200, 300],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ),
        "XGBoost": (
            xgb.XGBRegressor(
                objective="reg:absoluteerror",
                random_state=RANDOM_STATE,
                n_jobs=2,
                tree_method="hist",
                enable_categorical=True,
            ),
            {
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth": [5, 6, 7],
                "min_child_weight": [1, 5],
                "n_estimators": [120, 200, 300],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ),
        "CatBoost": (
            cb.CatBoostRegressor(loss_function="MAE", random_seed=RANDOM_STATE, verbose=0, thread_count=2),
            {
                "learning_rate": [0.03, 0.05, 0.08],
                "depth": [5, 6, 7],
                "iterations": [120, 200, 300],
                "l2_leaf_reg": [3, 5],
            },
        ),
    }

    X_train = train_df[FEATURES]
    y_train_delta = train_df[RESIDUAL_TARGET_COL]
    best_estimators = {}
    selected_params = {}

    for name, (est, grid) in search_specs.items():
        fit_kw = {"cat_features": CATEGORICAL_FEATURES} if name == "CatBoost" else {}
        search = RandomizedSearchCV(
            estimator=est,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="neg_mean_absolute_error",
            cv=cv_splits,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        search.fit(X_train, y_train_delta, **fit_kw)
        best_estimators[name] = search.best_estimator_
        selected_params[name] = search.best_params_

    # Out-of-fold ensembles on TRAIN
    oof_idx_list = [va_idx for _, va_idx in cv_splits]
    oof_deltas = {n: [] for n in search_specs}
    for tr_idx, va_idx in cv_splits:
        for name in search_specs:
            fit_kw = {"cat_features": CATEGORICAL_FEATURES} if name == "CatBoost" else {}
            m = clone(best_estimators[name])
            m.fit(X_train.iloc[tr_idx], y_train_delta.iloc[tr_idx], **fit_kw)
            oof_deltas[name].append(m.predict(X_train.iloc[va_idx]))

    oof_idx_all = np.concatenate(oof_idx_list)
    D_oof = np.column_stack([np.concatenate(oof_deltas[n]) for n in search_specs])
    stacker = QuantileRegressor(quantile=0.5, alpha=1e-4).fit(D_oof, y_train_delta.iloc[oof_idx_all].to_numpy())

    base_c_oof = train_df.iloc[oof_idx_all]["consumo_total_mwh"].to_numpy()
    M_oof = np.column_stack([
        np.clip(np.expm1(np.log1p(base_c_oof) + np.concatenate(oof_deltas[n])), 0, None)
        for n in search_specs
    ])
    y_oof_mwh = train_df.iloc[oof_idx_all][TARGET_COL].to_numpy()
    blend_weights = minimize(
        lambda w: mean_absolute_error(y_oof_mwh, M_oof @ w),
        x0=np.array([1 / 3, 1 / 3, 1 / 3]),
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ).x

    # Evaluate candidates on VALIDATION
    X_val = val_df[FEATURES]
    y_val = val_df[TARGET_COL].to_numpy()
    p_val_ref = val_df["consumo_total_mwh"].to_numpy()
    ref_val_mae = float(mean_absolute_error(y_val, p_val_ref))

    val_preds = {"Referencia Temporal (Persistencia)": p_val_ref}
    val_deltas = {}
    for name in search_specs:
        val_deltas[name] = best_estimators[name].predict(X_val)
        val_preds[f"{name} Avanzado"] = restore_level(val_df, val_deltas[name])

    D_val = np.column_stack([val_deltas[n] for n in search_specs])
    M_val = np.column_stack([val_preds[f"{n} Avanzado"] for n in search_specs])
    val_preds["Stacking L1"] = restore_level(val_df, stacker.predict(D_val))
    val_preds["Blend Convexo"] = M_val @ blend_weights

    val_metrics = sorted(
        [{"MODELO": k, **compute_metrics(y_val, v, ref_val_mae)} for k, v in val_preds.items()],
        key=lambda r: r["MAE_MWh"],
    )
    champion_name = next(r["MODELO"] for r in val_metrics if r["MODELO"] != "Referencia Temporal (Persistencia)")
    champion_family = champion_name.replace(" Avanzado", "")

    # Retrain champion on TRAIN + VALIDATION and evaluate once on TEST
    X_tv = train_val_df[FEATURES]
    y_tv_delta = train_val_df[RESIDUAL_TARGET_COL]
    fit_kw = {"cat_features": CATEGORICAL_FEATURES} if champion_family == "CatBoost" else {}
    champion_est = clone(best_estimators[champion_family])
    champion_est.fit(X_tv, y_tv_delta, **fit_kw)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"mode": "global", "models": {"GLOBAL": champion_est}, "features": FEATURES}, model_path)

    y_test = test_df[TARGET_COL].to_numpy()
    p_test_ref = test_df["consumo_total_mwh"].to_numpy()
    p_test_champ = restore_level(test_df, champion_est.predict(test_df[FEATURES]))
    ref_test_mae = float(mean_absolute_error(y_test, p_test_ref))

    test_metrics = [
        {"MODELO": champion_name, **compute_metrics(y_test, p_test_champ, ref_test_mae), "SELECCIONADO_EN_VALIDATION": True},
        {"MODELO": "Referencia Temporal (Persistencia)", **compute_metrics(y_test, p_test_ref, ref_test_mae), "SELECCIONADO_EN_VALIDATION": False},
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "champion": {"name": champion_name, "family": champion_family, "hyperparameters": selected_params[champion_family]},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "hito3_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

