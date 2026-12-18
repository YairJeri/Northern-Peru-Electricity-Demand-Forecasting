# Northern Peru Electricity Demand Forecasting

End-to-end time-series forecasting pipeline and interactive web dashboard predicting next-month (`t+1`) electricity demand (MWh) across **619 districts** in Northern Peru (**ENOSA** & **Hidrandina**), built from **51.4M+ raw utility billing records**.

**[Live Dashboard](https://yairjeri.github.io/Northern-Peru-Electricity-Demand-Forecasting/)** · **[Tests](tests/)** · **[PostgreSQL Schema](database/)**

<a href="https://yairjeri.github.io/Northern-Peru-Electricity-Demand-Forecasting/">
  <img src="showcase.png" width="100%" alt="Northern Peru Electricity Demand Forecasting interactive web dashboard" />
</a>

---

## Key Results

| Split | Model | MAE (MWh) | RMSE (MWh) | WAPE | MAE vs. Persistence |
|---|---|---|---|---|---|
| **VALIDATION** (`2025-01` – `2025-03`, `N=3,828`) | **LightGBM (L1 on `LOG_DELTA`)** | **9.67** | **57.06** | **5.95%** | **+25.58%** |
| **VALIDATION** | CatBoost / Convex Blend | 9.89 | 59.77 | 6.09% | +23.88% |
| **VALIDATION** | XGBoost | 10.20 | 59.14 | 6.28% | +21.49% |
| **VALIDATION** | Persistence (`y_t`) | 12.99 | 77.65 | 7.99% | 0.00% |
| **Blind TEST** (`2025-04` – `2025-07`, `N=4,848`) | **LightGBM (Champion)** | **7.96** | **42.77** | **4.93%** | **+15.77%** |
| **Blind TEST** | Persistence (`y_t`) | 9.45 | 54.06 | 5.86% | 0.00% |

- **Why `LOG_DELTA` + L1 loss?** Demand spans 6 orders of magnitude across rural tariffs and major urban centers (Trujillo, Piura). Predicting relative log-changes (`ln(1 + y_{t+1}) - ln(1 + y_t)`) with L1 loss prevents large districts from dominating gradients and proves far more robust to outliers than L2/RMSE.
- **Temporal integrity:** Calendar-exact lag joins (`MES_IDX`) handle 928 series with missing months without leaking future records or creating false `.shift(1)` lags.

---

## Project Structure

```text
├── src/energy_forecast/     # Modular ML package & CLI
│   ├── config.py            # Paths, splits, and feature definitions
│   ├── preprocess.py        # Defensive CSV/ZIP repair & UBIGEO zero-padding
│   ├── features.py          # Calendar-exact lags, splits & anti-leakage checks
│   ├── train.py             # Expanding calendar CV, RandomizedSearchCV & selection
│   ├── evaluate.py          # Segment metrics & static web JSON exporter
│   └── cli.py               # CLI entrypoint (check / train / export-web)
├── tests/                   # Unit & anti-leakage tests
├── web/                     # Astro + Preact + Plotly.js dashboard source
├── docs/                    # Built static web dashboard (deployed via GitHub Actions)
├── database/                # PostgreSQL schema with CHECK/UNIQUE constraints
├── scripts/                 # DB initialization, persistence & verification
├── notebooks/               # Original CRISP-DM exploration & modeling notebooks
└── pyproject.toml
```

---

## Quickstart

```bash
# 1. Run unit & anti-leakage tests
python -m unittest discover -s tests -v

# 2. Validate dataset temporal integrity
python -m src.energy_forecast.cli check

# 3. Retrain & evaluate on blind TEST
python -m src.energy_forecast.cli train

# 4. Export static web data, build Astro dashboard & preview locally
python scripts/export_web_data.py
cd web && npm install && npm run build && cd ..
python -m http.server 8000 --directory docs
```

