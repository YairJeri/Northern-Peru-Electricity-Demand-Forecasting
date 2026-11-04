"""Unit and anti-leakage tests for the energy forecasting pipeline."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_forecast.features import (
    add_calendar_lags_and_target,
    assign_temporal_splits,
    run_anti_leakage_checks,
)
from energy_forecast.preprocess import iter_clean_lines, normalize_periodo, normalize_ubigeo
from energy_forecast.train import expanding_calendar_cv


class TestPreprocess(unittest.TestCase):
    def test_normalize_ubigeo_preserves_leading_zeros(self) -> None:
        self.assertEqual(normalize_ubigeo(21801), "021801")
        self.assertEqual(normalize_ubigeo("60101.0"), "060101")
        self.assertEqual(normalize_ubigeo("200101"), "200101")

    def test_normalize_periodo(self) -> None:
        self.assertEqual(normalize_periodo(20240515), 202405)
        self.assertEqual(normalize_periodo("202504"), 202504)

    def test_iter_clean_lines_repairs_unbalanced_quotes_and_tabs(self) -> None:
        raw = io.BytesIO(b'202401;200101;"BT5B\t100.5\n202401;200101;BT5B";50.0\n')
        cleaned = list(iter_clean_lines(raw))
        self.assertEqual(cleaned[0], b"202401;200101;BT5B;100.5\n")
        self.assertEqual(cleaned[1], b"202401;200101;BT5B;50.0\n")


class TestFeaturesAndLeakage(unittest.TestCase):
    def test_calendar_lags_respect_gaps(self) -> None:
        # Series has Jan (202401), skips Feb (202402), has Mar (202403) and Apr (202404)
        cube = pl.DataFrame({
            "DISTRIBUIDORA": ["ENOSA", "ENOSA", "ENOSA"],
            "UBIGEO": ["200101", "200101", "200101"],
            "TARIFA": ["BT5B", "BT5B", "BT5B"],
            "PERIODO": [202401, 202403, 202404],
            "consumo_total_mwh": [100.0, 200.0, 220.0],
            "consumo_mediano": [45.0, 50.0, 52.0],
            "n_registros": [10, 12, 13],
        })
        out = add_calendar_lags_and_target(cube)
        # Only Mar (202403 -> target 202404) has a consecutive t+1 target
        self.assertEqual(out.height, 1)
        row = out.to_dicts()[0]
        self.assertEqual(row["PERIODO"], 202403)
        self.assertEqual(row["TARGET_PERIODO"], 202404)
        self.assertAlmostEqual(row["TARGET_CONSUMO_MWH"], 220.0)
        # Feb (202402) is missing -> lag_1 MUST be None and HAS_LAG1 == 0 (never Jan's 100.0)
        self.assertIsNone(row["lag_1"])
        self.assertEqual(row["HAS_LAG1"], 0)
        self.assertAlmostEqual(row["lag_2"], 100.0)
        self.assertEqual(row["HAS_LAG2"], 1)

    def test_temporal_splits_and_anti_leakage_checks(self) -> None:
        df = pl.DataFrame({
            "DISTRIBUIDORA": ["ENOSA", "ENOSA", "ENOSA", "ENOSA"],
            "UBIGEO": ["200101", "200101", "200101", "200101"],
            "TARIFA": ["BT5B", "BT5B", "BT5B", "BT5B"],
            "PERIODO": [202411, 202412, 202503, 202507],
            "TARGET_PERIODO": [202412, 202501, 202504, 202508],
        })
        with_splits = assign_temporal_splits(df)
        self.assertEqual(with_splits["SPLIT"].to_list(), ["TRAIN", "VALIDATION", "TEST", "FUTURE_HOLDOUT"])
        checks = run_anti_leakage_checks(with_splits)
        self.assertTrue(all(checks.values()), msg=f"Failed checks: {checks}")

    def test_expanding_calendar_cv_is_strictly_chronological(self) -> None:
        periods = [202301 + i for i in range(12)]
        frame = pd.DataFrame({"PERIODO": periods, "val": range(12)})
        splits = expanding_calendar_cv(frame, n_splits=3, validation_months=3)
        self.assertEqual(len(splits), 3)
        for tr_idx, va_idx in splits:
            self.assertLess(frame.loc[tr_idx, "PERIODO"].max(), frame.loc[va_idx, "PERIODO"].min())


if __name__ == "__main__":
    unittest.main()

