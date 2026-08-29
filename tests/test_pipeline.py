"""Unit tests for preprocessing helpers."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from energy_forecast.preprocess import iter_clean_lines, normalize_periodo, normalize_ubigeo


class TestPreprocess(unittest.TestCase):
    def test_normalize_ubigeo_preserves_leading_zeros(self) -> None:
        self.assertEqual(normalize_ubigeo(21801), "021801")
        self.assertEqual(normalize_ubigeo("60101.0"), "060101")

    def test_normalize_periodo(self) -> None:
        self.assertEqual(normalize_periodo(20240515), 202405)

    def test_iter_clean_lines_repairs_unbalanced_quotes_and_tabs(self) -> None:
        raw = io.BytesIO(b'202401;200101;"BT5B\t100.5\n202401;200101;BT5B";50.0\n')
        cleaned = list(iter_clean_lines(raw))
        self.assertEqual(cleaned[0], b"202401;200101;BT5B;100.5\n")
        self.assertEqual(cleaned[1], b"202401;200101;BT5B;50.0\n")
