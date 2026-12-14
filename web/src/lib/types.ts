export type ModeId = 'product' | 'hito3' | 'hito2' | 'future_holdout';

export interface UbigeoMeta {
  u: string;   // 6-digit UBIGEO
  d: string;   // Distrito
  p: string;   // Provincia
  dep: string; // Departamento
  up: string;  // 4-digit provincia ubigeo
  ud: string;  // 2-digit departamento ubigeo
}

export interface MetaData {
  distribuidoras: string[];
  tarifas: string[];
  tipos: string[];
  ubigeos: UbigeoMeta[];
}

// [dist_idx, ubigeo_idx, tarifa_idx, periodo, mwh]
export type ProductBaseRow = [number, number, number, number, number];
// [dist_idx, ubigeo_idx, tarifa_idx, periodo, mwh, tipo_idx]
export type ProductGenRow = [number, number, number, number, number, number];

export interface AnomalyRecord {
  DISTRIBUIDORA: string;
  PERIODO: number;
  Real_Original_GWh: number;
  Mediana_Movil_GWh: number;
  Ratio_GWh: number;
}

export interface ProductRegime {
  label: string;
  threshold_min: number;
  threshold_max: number;
  anomalous_keys: [number, number][];
  anomalies: AnomalyRecord[];
  generated: ProductGenRow[];
}

export interface ProductData {
  base: ProductBaseRow[];
  regimes: ProductRegime[];
}

// [dist_idx, ubigeo_idx, tarifa_idx, periodo, target_periodo, target_real, pred_ref, pred_champ]
export type Hito3PredRow = [number, number, number, number, number, number, number, number];
// [dist_idx, ubigeo_idx, tarifa_idx, periodo, mwh]
export type Hito3HistRow = [number, number, number, number, number];

export interface Hito3Data {
  manifest: {
    run_name: string;
    executed_at: string;
    champion: {
      name: string;
      family: string;
      hyperparameters: Record<string, unknown>;
      model_path: string;
    };
    splits: Record<string, string>;
    tuning_metric: string;
    selection_metric: string;
  };
  metrics_test: Record<string, unknown>[];
  metrics_val: Record<string, unknown>[];
  dist_metrics: Record<string, unknown>[];
  tariff_metrics: Record<string, unknown>[];
  ubigeo_metrics: Record<string, unknown>[];
  period_metrics: Record<string, unknown>[];
  range_metrics: Record<string, unknown>[];
  predictions: Hito3PredRow[];
  history: Hito3HistRow[];
}

// [dist_idx, ubigeo_idx, tarifa_idx, periodo, target_periodo, target_real, pred_champ, pred_ref]
export type FutureHoldoutRow = [number, number, number, number, number, number, number, number];

export interface FutureHoldoutData {
  predictions: FutureHoldoutRow[];
}

export interface Hito2Data {
  metrics: {
    CONJUNTO: string;
    MODELO: string;
    MAE: number;
    RMSE: number;
    R2: number;
    MEJORA_MAE_PCT: number;
  }[];
  dist_metrics: {
    DISTRIBUIDORA: string;
    MODELO: string;
    MAE: number;
    RMSE: number;
    R2: number;
    MEJORA_MAE_PCT: number;
  }[];
  tariff_metrics: {
    TARIFA: string;
    OBSERVACIONES: number;
    MAE_REFERENCIA: number;
    MAE_DECISION_TREE: number;
  }[];
}

