"""Defensive preprocessing helpers for raw utility billing files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator


def normalize_ubigeo(value: object) -> str:
    """Zero-pad Peruvian 6-digit UBIGEO codes (preserving leading zeros like 02, 06)."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else ""


def normalize_periodo(value: int | str) -> int:
    """Normalize billing period to YYYYMM integer (handles YYYYMMDD inputs)."""
    raw_int = int(str(value).strip())
    return raw_int // 100 if raw_int >= 10_000_000 else raw_int


def iter_clean_lines(source_or_path, bitacora_path: Path | None = None) -> Iterator[bytes]:
    """Yield repaired CSV lines from raw streams with unbalanced quotes or tab/semicolon glitches."""
    state = "normal"
    line_number = 0
    bitacora_file = None
    writer = None

    if bitacora_path is not None:
        bitacora_path.parent.mkdir(parents=True, exist_ok=True)
        bitacora_file = bitacora_path.open("w", encoding="utf-8", newline="")
        writer = csv.writer(bitacora_file, delimiter=";")
        writer.writerow(["linea_inicio", "linea_fin", "tipo_anomalia", "lineas_crudas_antes", "linea_corregida_despues"])

    source = (
        source_or_path.open("rb")
        if hasattr(source_or_path, "open") and not hasattr(source_or_path, "read")
        else source_or_path
    )
    should_close = source != source_or_path
    raw_buffer: list[str] = []
    start_line_num = 0

    try:
        for line in source:
            line_number += 1
            line_orig = line
            line = line.replace(b';";', b'";').replace(b'"""', b'"')
            quote_pos = line.find(b'"')
            has_single_quote = quote_pos != -1 and line.find(b'"', quote_pos + 1) == -1

            if state == "normal":
                if has_single_quote:
                    state = "corrupted"
                    start_line_num = line_number
                    raw_buffer = [line_orig.decode("latin1", errors="replace").rstrip("\r\n")]
                    line_fixed = line.replace(b'"', b"").replace(b"\t", b";")
                    if writer:
                        writer.writerow([
                            start_line_num,
                            line_number,
                            "inicio_comilla_desfasada",
                            raw_buffer[0],
                            line_fixed.decode("latin1", errors="replace").rstrip("\r\n"),
                        ])
                    yield line_fixed
                else:
                    yield line.replace(b"\t", b";")
            else:
                raw_buffer.append(line_orig.decode("latin1", errors="replace").rstrip("\r\n"))
                line_fixed = line.replace(b'"', b"").replace(b"\t", b";")
                if has_single_quote:
                    state = "normal"
                    if writer:
                        writer.writerow([
                            start_line_num,
                            line_number,
                            "fin_comilla_desfasada",
                            " | ".join(raw_buffer),
                            line_fixed.decode("latin1", errors="replace").rstrip("\r\n"),
                        ])
                    raw_buffer = []
                yield line_fixed
    finally:
        if should_close:
            source.close()
        if bitacora_file is not None:
            bitacora_file.close()

