import { useEffect, useMemo, useState } from 'preact/hooks';
import PlotlyChart from './PlotlyChart';
import {
  PLOTLY_DARK_BASE,
  addMonthsYm,
  fmtEnergy,
  fmtNum,
  fmtTickMwh,
  formatPeriod,
  percentile,
} from '../lib/format';
import type { MetaData, ProductData, ProductRegime } from '../lib/types';

export interface ProductRow {
  distIdx: number;
  dist: string;
  uIdx: number;
  ubigeo: string;
  tIdx: number;
  tarifa: string;
  periodo: number;
  mwh: number;
  tipo: string;
}

interface ProductViewProps {
  meta: MetaData;
  filtered: ProductRow[];
  regime: ProductRegime;
  horizonMonths: number;
}

type GeoLevel = 'Departamento' | 'Provincia' | 'Distrito';
type MapMetric =
  | 'Consumo proyectado (GWh)'
  | 'Variación vs mes anterior (%)'
  | 'Variación interanual YoY (%)';

const GEO_CACHE: Record<string, Record<string, unknown>> = {};
const MAP_STYLE = { minHeight: '560px' };

function truncatePct(val: number, decimals = 2): number {
  const factor = Math.pow(10, decimals);
  return Math.trunc(val * factor) / factor;
}

export default function ProductView({
  meta,
  filtered,
  regime,
  horizonMonths,
}: ProductViewProps) {
  // Map controls
  const futurePeriods = useMemo(() => {
    const set = new Set<number>();
    for (const r of filtered) {
      if (r.tipo === 'Pronóstico Futuro') set.add(r.periodo);
    }
    return Array.from(set).sort((a, b) => a - b);
  }, [filtered]);

  const [selectedMapPeriod, setSelectedMapPeriod] = useState<number>(
    futurePeriods[0] ?? 202609
  );
  const [geoLevel, setGeoLevel] = useState<GeoLevel>('Provincia');
  const [mapMetric, setMapMetric] = useState<MapMetric>('Consumo proyectado (GWh)');
  const [geoData, setGeoData] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (futurePeriods.length > 0 && !futurePeriods.includes(selectedMapPeriod)) {
      setSelectedMapPeriod(futurePeriods[0]);
    }
  }, [futurePeriods, selectedMapPeriod]);

  useEffect(() => {
    let active = true;
    const fileMap: Record<GeoLevel, string> = {
      Departamento: './data/geo/departamentos.geojson',
      Provincia: './data/geo/provincias.geojson',
      Distrito: './data/geo/distritos.geojson',
    };
    const url = fileMap[geoLevel];
    if (GEO_CACHE[url]) {
      setGeoData(GEO_CACHE[url]);
      return;
    }
    fetch(url)
      .then((res) => res.json())
      .then((json) => {
        GEO_CACHE[url] = json;
        if (active) setGeoData(json);
      })
      .catch(() => {
        if (active) setGeoData(null);
      });
    return () => {
      active = false;
    };
  }, [geoLevel]);

  // 1. KPIs
  const kpis = useMemo(() => {
    let realMwh = 0;
    let recAnomMwh = 0;
    let recMissMwh = 0;
    let futMwh = 0;
    for (const r of filtered) {
      if (r.tipo === 'Real' || r.tipo === 'Real (Anomalía Original)') {
        realMwh += r.mwh;
      } else if (r.tipo === 'Reconstruido (Anomalía)') {
        recAnomMwh += r.mwh;
      } else if (r.tipo === 'Reconstruido (Faltante)') {
        recMissMwh += r.mwh;
      } else if (r.tipo === 'Pronóstico Futuro') {
        futMwh += r.mwh;
      }
    }
    return { realMwh, recAnomMwh, recMissMwh, futMwh };
  }, [filtered]);

  // 2. Time series aggregation: (DISTRIBUIDORA, PERIODO, TIPO)
  const tsProd = useMemo(() => {
    const map = new Map<
      string,
      { dist: string; periodo: number; periodoStr: string; tipo: string; gwh: number }
    >();
    for (const r of filtered) {
      const k = `${r.dist}|${r.periodo}|${r.tipo}`;
      const existing = map.get(k);
      if (existing) {
        existing.gwh += r.mwh / 1e3;
      } else {
        map.set(k, {
          dist: r.dist,
          periodo: r.periodo,
          periodoStr: formatPeriod(r.periodo),
          tipo: r.tipo,
          gwh: r.mwh / 1e3,
        });
      }
    }
    return Array.from(map.values()).sort(
      (a, b) => a.dist.localeCompare(b.dist) || a.periodo - b.periodo
    );
  }, [filtered]);

  const tsTraces = useMemo(() => {
    const traces: Record<string, unknown>[] = [];
    const colorMap: Record<string, string> = { ENOSA: '#0ea5e9', HIDRANDINA: '#22c55e' };
    const recColorMap: Record<string, string> = { ENOSA: '#38bdf8', HIDRANDINA: '#4ade80' };

    const dists = Array.from(new Set(tsProd.map((d) => d.dist))).sort();
    for (const dist of dists) {
      const sub = tsProd.filter((d) => d.dist === dist);
      const cHex = colorMap[dist] ?? '#64748b';
      const cRec = recColorMap[dist] ?? '#f59e0b';

      const origD = sub
        .filter((d) => d.tipo === 'Real' || d.tipo === 'Real (Anomalía Original)')
        .sort((a, b) => a.periodo - b.periodo);
      const anomPts = sub
        .filter((d) => d.tipo === 'Real (Anomalía Original)')
        .sort((a, b) => a.periodo - b.periodo);

      if (origD.length > 0) {
        traces.push({
          x: origD.map((d) => d.periodoStr),
          y: origD.map((d) => d.gwh),
          type: 'scatter',
          mode: 'lines+markers',
          name: `${dist} — Real (Observado)`,
          line: { color: cHex, width: 2.6, dash: 'solid' },
          marker: { size: 5 },
        });
      }
      if (anomPts.length > 0) {
        traces.push({
          x: anomPts.map((d) => d.periodoStr),
          y: anomPts.map((d) => d.gwh),
          type: 'scatter',
          mode: 'markers',
          name: `${dist} — Anomalía detectada`,
          marker: { size: 9, symbol: 'x', color: '#ef4444' },
        });
      }

      const cleanD = sub
        .filter(
          (d) =>
            d.tipo === 'Real' ||
            d.tipo === 'Reconstruido (Anomalía)' ||
            d.tipo === 'Reconstruido (Faltante)'
        )
        .sort((a, b) => a.periodo - b.periodo);
      const recOnly = sub
        .filter(
          (d) => d.tipo === 'Reconstruido (Anomalía)' || d.tipo === 'Reconstruido (Faltante)'
        )
        .sort((a, b) => a.periodo - b.periodo);

      if (recOnly.length > 0 && cleanD.length > 0) {
        const isRec = cleanD.map((d) => d.tipo !== 'Real');
        const showSeg = [...isRec];
        for (let i = 0; i < cleanD.length; i++) {
          if (i + 1 < cleanD.length && isRec[i + 1]) showSeg[i] = true;
          if (i - 1 >= 0 && isRec[i - 1]) showSeg[i] = true;
        }
        traces.push({
          x: cleanD.map((d) => d.periodoStr),
          y: cleanD.map((d, i) => (showSeg[i] ? d.gwh : null)),
          type: 'scatter',
          mode: 'lines',
          name: `${dist} — Reconstrucción (Modelo)`,
          line: { color: cRec, width: 2.4, dash: 'dot' },
          connectgaps: false,
        });
        traces.push({
          x: recOnly.map((d) => d.periodoStr),
          y: recOnly.map((d) => d.gwh),
          type: 'scatter',
          mode: 'markers',
          name: `${dist} — Puntos Reconstruidos`,
          marker: { size: 8, symbol: 'diamond', color: cRec },
        });
      }

      const futD = sub
        .filter((d) => d.tipo === 'Pronóstico Futuro')
        .sort((a, b) => a.periodo - b.periodo);
      if (futD.length > 0) {
        const anchor = cleanD.filter((d) => d.periodo === 202608);
        const futPlot = anchor.length > 0 ? [...anchor, ...futD] : futD;
        traces.push({
          x: futPlot.map((d) => d.periodoStr),
          y: futPlot.map((d) => d.gwh),
          type: 'scatter',
          mode: 'lines+markers',
          name: `${dist} — Pronóstico Futuro`,
          line: { color: cHex, width: 2.8, dash: 'dash' },
          marker: { size: 6, symbol: 'star' },
        });
      }
    }
    return traces;
  }, [tsProd]);

  const tsLayout = useMemo(
    () => ({
      ...PLOTLY_DARK_BASE,
      xaxis: { ...(PLOTLY_DARK_BASE.xaxis as object), title: 'Periodo Mensual' },
      yaxis: { ...(PLOTLY_DARK_BASE.yaxis as object), title: 'Energía Mensual (GWh)' },
      hovermode: 'x unified',
      legend: { orientation: 'h', yanchor: 'bottom', y: 1.02, xanchor: 'left', x: 0 },
      margin: { l: 55, r: 20, t: 55, b: 45 },
      height: 440,
    }),
    []
  );

  // 3. Anomaly comparison table
  const anomalyRows = useMemo(() => {
    if (!regime.anomalies.length) return [];
    const recMap = new Map<string, number>();
    for (const row of tsProd) {
      if (row.tipo === 'Reconstruido (Anomalía)') {
        recMap.set(`${row.dist}|${row.periodo}`, row.gwh);
      }
    }
    return regime.anomalies.map((a) => {
      const rec = recMap.get(`${a.DISTRIBUIDORA}|${a.PERIODO}`) ?? null;
      return {
        ...a,
        Reconstruido_GWh: rec,
        Diferencia_GWh: rec !== null ? rec - a.Real_Original_GWh : null,
      };
    });
  }, [regime, tsProd]);

  // 4. Map aggregation
  const mapComputed = useMemo(() => {
    if (futurePeriods.length === 0) return null;
    const prevPeriod = addMonthsYm(selectedMapPeriod, -1);
    const yoyPeriod = addMonthsYm(selectedMapPeriod, -12);

    const levelCfg = {
      Departamento: {
        featureidkey: 'properties.ubigeo_departamento',
        lineWidth: 0.8,
        unitLabel: 'departamentos',
      },
      Provincia: {
        featureidkey: 'properties.ubigeo_provincia',
        lineWidth: 0.6,
        unitLabel: 'provincias',
      },
      Distrito: {
        featureidkey: 'properties.ubigeo',
        lineWidth: 0.35,
        unitLabel: 'distritos',
      },
    }[geoLevel];

    interface GeoBucket {
      id: string;
      name: string;
      subLine: string;
      dists: Set<string>;
      currMwh: number;
      prevMwh: number;
      yoyMwh: number;
      hasCurr: boolean;
    }

    const buckets = new Map<string, GeoBucket>();
    for (const r of filtered) {
      if (
        r.tipo !== 'Real' &&
        r.tipo !== 'Reconstruido (Anomalía)' &&
        r.tipo !== 'Reconstruido (Faltante)' &&
        r.tipo !== 'Pronóstico Futuro'
      ) {
        continue;
      }
      if (
        r.periodo !== selectedMapPeriod &&
        r.periodo !== prevPeriod &&
        r.periodo !== yoyPeriod
      ) {
        continue;
      }
      const um = meta.ubigeos[r.uIdx];
      if (!um) continue;
      const id =
        geoLevel === 'Departamento'
          ? um.ud
          : geoLevel === 'Provincia'
          ? um.up
          : um.u;
      const name =
        geoLevel === 'Departamento'
          ? um.dep || id
          : geoLevel === 'Provincia'
          ? um.p || id
          : um.d || id;
      const subLine =
        geoLevel === 'Departamento'
          ? 'Nivel Departamental'
          : geoLevel === 'Provincia'
          ? `Dpto: ${um.dep}`
          : `Prov: ${um.p} | Dpto: ${um.dep}`;

      let b = buckets.get(id);
      if (!b) {
        b = {
          id,
          name,
          subLine,
          dists: new Set(),
          currMwh: 0,
          prevMwh: 0,
          yoyMwh: 0,
          hasCurr: false,
        };
        buckets.set(id, b);
      }
      if (r.periodo === selectedMapPeriod) {
        b.currMwh += r.mwh;
        b.dists.add(r.dist);
        b.hasCurr = true;
      } else if (r.periodo === prevPeriod) {
        b.prevMwh += r.mwh;
      } else if (r.periodo === yoyPeriod) {
        b.yoyMwh += r.mwh;
      }
    }

    const rows = Array.from(buckets.values())
      .filter((b) => b.hasCurr)
      .map((b) => {
        const varMom =
          b.prevMwh > 0 ? ((b.currMwh - b.prevMwh) / b.prevMwh) * 100 : null;
        const varYoy =
          b.yoyMwh > 0 ? ((b.currMwh - b.yoyMwh) / b.yoyMwh) * 100 : null;
        return {
          id: b.id,
          name: b.name,
          subLine: b.subLine,
          distribuidora: Array.from(b.dists).sort().join(' / '),
          consumo_mwh: b.currMwh,
          energia_fmt: fmtEnergy(b.currMwh),
          var_mom: varMom,
          var_yoy: varYoy,
        };
      });

    let zVals: number[] = [];
    let zmin = 0;
    let zmax = 1;
    let zmid: number | undefined = undefined;
    let cscale: string | [number, string][] = 'RdYlGn_r';
    let colorbarCfg: Record<string, unknown> = {};
    let rankKey: 'consumo_mwh' | 'var_mom' | 'var_yoy' = 'consumo_mwh';
    let rankLabel = 'Consumo (MWh)';
    let barRange: [number, number] | undefined = undefined;

    if (mapMetric === 'Consumo proyectado (GWh)') {
      zVals = rows.map((r) => Math.log1p(Math.max(0, r.consumo_mwh)));
      zmin = zVals.length ? Math.min(...zVals) : 0;
      zmax = zVals.length ? Math.max(...zVals) : 1;
      if (zmax <= zmin) zmax = zmin + 1;
      const tickVals = Array.from({ length: 6 }, (_, i) => zmin + ((zmax - zmin) * i) / 5);
      colorbarCfg = {
        title: { text: 'Consumo', side: 'top' },
        orientation: 'h',
        thickness: 12,
        len: 0.85,
        x: 0.5,
        xanchor: 'center',
        y: -0.06,
        yanchor: 'top',
        tickvals: tickVals,
        ticktext: tickVals.map((v) => fmtTickMwh(Math.expm1(v))),
      };
    } else {
      rankKey =
        mapMetric === 'Variación vs mes anterior (%)' ? 'var_mom' : 'var_yoy';
      rankLabel = rankKey === 'var_mom' ? 'Var % MoM' : 'Var % YoY';
      const validVar = rows
        .map((r) => r[rankKey])
        .filter((v): v is number => v !== null && Number.isFinite(v));

      if (validVar.length === 0) {
        zmin = -5;
        zmax = 5;
        zmid = 0;
        cscale = 'RdYlGn_r';
      } else {
        const realMin = Math.max(-100, Math.min(...validVar));
        const realMax = Math.min(100, Math.max(...validVar));
        if (realMin < 0 && realMax > 0) {
          const low = Math.max(-100, validVar.length <= 15 ? realMin : percentile(validVar, 2));
          const high = Math.min(100, validVar.length <= 15 ? realMax : percentile(validVar, 98));
          const m = Math.max(Math.abs(low), Math.abs(high), 0.5);
          zmin = -m;
          zmax = m;
          zmid = 0;
          cscale = 'RdYlGn_r';
        } else if (realMax <= 0) {
          let low = Math.max(-100, validVar.length <= 15 ? realMin : percentile(validVar, 5));
          const high = realMax;
          if (Math.abs(high - low) < 0.5) low = high - 0.5;
          zmin = low;
          zmax = high;
          cscale = [
            [0.0, '#14532d'],
            [0.5, '#22c55e'],
            [1.0, '#bbf7d0'],
          ];
        } else {
          const low = realMin;
          let high = Math.min(100, validVar.length <= 15 ? realMax : percentile(validVar, 95));
          if (Math.abs(high - low) < 0.5) high = low + 0.5;
          zmin = low;
          zmax = high;
          cscale = 'YlOrRd';
        }
      }
      zVals = rows.map((r) => {
        const v = r[rankKey] ?? 0;
        return Math.min(zmax, Math.max(zmin, v));
      });
      colorbarCfg = {
        title: { text: rankLabel, side: 'top' },
        orientation: 'h',
        thickness: 12,
        len: 0.85,
        x: 0.5,
        xanchor: 'center',
        y: -0.06,
        yanchor: 'top',
      };
      barRange = [zmin, zmax];
    }

    const top15 = [...rows]
      .sort((a, b) => (b[rankKey] ?? -Infinity) - (a[rankKey] ?? -Infinity))
      .slice(0, 15);

    return {
      rows,
      top15,
      zVals,
      zmin,
      zmax,
      zmid,
      cscale,
      colorbarCfg,
      levelCfg,
      rankKey,
      rankLabel,
      barRange,
    };
  }, [filtered, futurePeriods, selectedMapPeriod, geoLevel, mapMetric, meta.ubigeos]);

  const mapTrace = useMemo(() => {
    if (!mapComputed || !geoData || mapComputed.rows.length === 0) return [];
    const { rows, zVals, zmin, zmax, zmid, cscale, colorbarCfg, levelCfg } =
      mapComputed;
    return [
      {
        type: 'choropleth',
        geojson: geoData,
        locations: rows.map((r) => r.id),
        z: zVals,
        zmin,
        zmax,
        ...(zmid !== undefined ? { zmid } : {}),
        featureidkey: levelCfg.featureidkey,
        colorscale: cscale,
        marker: { line: { color: '#1e293b', width: levelCfg.lineWidth } },
        colorbar: colorbarCfg,
        customdata: rows.map((r) => [
          r.name,
          r.subLine,
          r.distribuidora,
          r.energia_fmt,
          r.var_mom !== null ? truncatePct(r.var_mom, 2) : 0,
          r.var_yoy !== null ? truncatePct(r.var_yoy, 2) : 0,
        ]),
        hovertemplate:
          '<b>%{customdata[0]}</b> (%{location})<br>' +
          '%{customdata[1]}<br>' +
          'Distribuidora: %{customdata[2]}<br>' +
          'Pronóstico: <b>%{customdata[3]}</b><br>' +
          'Var vs mes anterior: <b>%{customdata[4]:+.2f}%</b><br>' +
          'Var interanual (YoY): <b>%{customdata[5]:+.2f}%</b><extra></extra>',
      },
    ];
  }, [mapComputed, geoData]);

  const mapLayout = useMemo(() => {
    const count = mapComputed?.rows.length ?? 0;
    return {
      ...PLOTLY_DARK_BASE,
      height: 560,
      margin: { l: 0, r: 0, t: 8, b: 65 },
      geo: {
        visible: true,
        resolution: 110,
        scope: 'south america',
        projection: { type: 'mercator' },
        showcountries: true,
        countrycolor: '#64748b',
        countrywidth: 1.0,
        showcoastlines: true,
        coastlinecolor: '#64748b',
        coastlinewidth: 0.9,
        showland: true,
        landcolor: '#0f172a',
        showocean: true,
        oceancolor: '#020617',
        showlakes: false,
        fitbounds: count > 0 ? 'locations' : undefined,
        bgcolor: 'rgba(0,0,0,0)',
      },
    };
  }, [mapComputed]);

  const barTrace = useMemo(() => {
    if (!mapComputed || mapComputed.top15.length === 0) return [];
    const barRows = [...mapComputed.top15].reverse();
    const rawVals = barRows.map((r) => r[mapComputed.rankKey] ?? 0);
    const vals = mapComputed.barRange
      ? rawVals.map((v) =>
          Math.min(mapComputed.barRange![1], Math.max(mapComputed.barRange![0], v))
        )
      : rawVals;
    return [
      {
        type: 'bar',
        orientation: 'h',
        x: vals,
        y: barRows.map((r) => r.name),
        customdata: rawVals.map((v) => truncatePct(v, 2)),
        marker: {
          color: vals,
          colorscale: mapComputed.cscale,
          ...(mapComputed.barRange
            ? { cmin: mapComputed.barRange[0], cmax: mapComputed.barRange[1] }
            : {}),
        },
        hovertemplate: '%{y}: <b>%{customdata:.2f}</b><extra></extra>',
      },
    ];
  }, [mapComputed]);

  const barLayout = useMemo(
    () => ({
      ...PLOTLY_DARK_BASE,
      height: 360,
      margin: { l: 130, r: 15, t: 10, b: 35 },
      xaxis: {
        ...(PLOTLY_DARK_BASE.xaxis as object),
        title: mapComputed?.rankLabel ?? '',
        ...(mapComputed?.barRange ? { range: mapComputed.barRange } : {}),
      },
      yaxis: { ...(PLOTLY_DARK_BASE.yaxis as object), automargin: true },
    }),
    [mapComputed?.rankLabel, mapComputed?.barRange]
  );

  // 5. Monthly pivot summary table
  const pivotSummary = useMemo(() => {
    const colKeysSet = new Set<string>();
    const periodsMap = new Map<string, Record<string, number>>();
    for (const r of tsProd) {
      const colKey = `${r.dist} · ${r.tipo}`;
      colKeysSet.add(colKey);
      let row = periodsMap.get(r.periodoStr);
      if (!row) {
        row = {};
        periodsMap.set(r.periodoStr, row);
      }
      row[colKey] = (row[colKey] ?? 0) + r.gwh;
    }
    const cols = Array.from(colKeysSet).sort();
    const periods = Array.from(periodsMap.keys()).sort();
    return { cols, periods, periodsMap };
  }, [tsProd]);

  return (
    <div>
      <h2 class="section-title">Reconstrucción de Anomalías y Pronóstico Futuro</h2>

      <div class="kpi-grid kpi-grid-4">
        <div class="kpi-card">
          <span class="kpi-label">Consumo Real Reportado</span>
          <span class="kpi-value">{fmtNum(kpis.realMwh / 1e3, 2)} GWh</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Anomalías Reconstruidas</span>
          <span class="kpi-value">{fmtNum(kpis.recAnomMwh / 1e3, 2)} GWh</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Meses Faltantes Reconstruidos</span>
          <span class="kpi-value">{fmtNum(kpis.recMissMwh / 1e3, 2)} GWh</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Pronóstico Futuro (+{horizonMonths}m)</span>
          <span class="kpi-value">{fmtNum(kpis.futMwh / 1e3, 2)} GWh</span>
        </div>
      </div>

      <div class="panel">
        <h3 class="subsection-title" style={{ marginTop: 0 }}>
          Serie Temporal
        </h3>
        <PlotlyChart data={tsTraces} layout={tsLayout} />
      </div>

      {anomalyRows.length > 0 && (
        <div class="panel">
          <h3 class="subsection-title">
            Anomalías Históricas Detectadas y Reconstrucción Contrafactual
          </h3>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>DISTRIBUIDORA</th>
                  <th>PERIODO</th>
                  <th>Real_Original_GWh</th>
                  <th>Mediana_Movil_GWh</th>
                  <th>Ratio_GWh</th>
                  <th>Reconstruido_GWh</th>
                  <th>Diferencia_GWh</th>
                </tr>
              </thead>
              <tbody>
                {anomalyRows.map((a) => (
                  <tr key={`${a.DISTRIBUIDORA}-${a.PERIODO}`}>
                    <td>{a.DISTRIBUIDORA}</td>
                    <td>{formatPeriod(a.PERIODO)}</td>
                    <td>{a.Real_Original_GWh.toFixed(3)}</td>
                    <td>{a.Mediana_Movil_GWh.toFixed(3)}</td>
                    <td>{a.Ratio_GWh.toFixed(3)}</td>
                    <td>
                      {a.Reconstruido_GWh !== null ? a.Reconstruido_GWh.toFixed(3) : '—'}
                    </td>
                    <td>
                      {a.Diferencia_GWh !== null
                        ? `${a.Diferencia_GWh >= 0 ? '+' : ''}${a.Diferencia_GWh.toFixed(3)}`
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Mapa territorial GeoJSON */}
      <div class="panel">
        <h3 class="section-title" style={{ marginTop: 0 }}>
          Mapa de Pronóstico Futuro (GeoJSON)
        </h3>
        {futurePeriods.length === 0 ? (
          <div class="alert alert-info">
            No hay periodos futuros disponibles para los filtros seleccionados.
          </div>
        ) : (
          <>
            <div class="map-controls">
              <div class="control-group">
                <span class="sidebar-label">Mes futuro a proyectar</span>
                <select
                  class="select-input"
                  value={selectedMapPeriod}
                  onChange={(e) =>
                    setSelectedMapPeriod(Number((e.target as HTMLSelectElement).value))
                  }
                >
                  {futurePeriods.map((p) => (
                    <option key={p} value={p}>
                      {formatPeriod(p)}
                    </option>
                  ))}
                </select>
              </div>

              <div class="control-group">
                <span class="sidebar-label">Nivel territorial</span>
                <div class="pill-group">
                  {(['Departamento', 'Provincia', 'Distrito'] as GeoLevel[]).map((lvl) => (
                    <button
                      type="button"
                      key={lvl}
                      class={`pill-btn ${geoLevel === lvl ? 'active' : ''}`}
                      onClick={() => setGeoLevel(lvl)}
                    >
                      {lvl}
                    </button>
                  ))}
                </div>
              </div>

              <div class="control-group">
                <span class="sidebar-label">Métrica del mapa</span>
                <div class="pill-group">
                  {(
                    [
                      'Consumo proyectado (GWh)',
                      'Variación vs mes anterior (%)',
                      'Variación interanual YoY (%)',
                    ] as MapMetric[]
                  ).map((m) => (
                    <button
                      type="button"
                      key={m}
                      class={`pill-btn ${mapMetric === m ? 'active' : ''}`}
                      onClick={() => setMapMetric(m)}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div class="grid-map">
              <div>
                <h4 class="subsection-title" style={{ marginTop: 0 }}>
                  {mapMetric} — {formatPeriod(selectedMapPeriod)} ·{' '}
                  {mapComputed?.rows.length ?? 0} {mapComputed?.levelCfg.unitLabel ?? ''}
                </h4>
                {geoData ? (
                  <PlotlyChart
                    data={mapTrace}
                    layout={mapLayout}
                    style={MAP_STYLE}
                  />
                ) : (
                  <div class="loading-box">
                    <div class="spinner" />
                    <span>Cargando geometrías GeoJSON...</span>
                  </div>
                )}
              </div>

              <div>
                <h4 class="subsection-title" style={{ marginTop: 0 }}>
                  Top {geoLevel}s — {formatPeriod(selectedMapPeriod)}
                </h4>
                <PlotlyChart data={barTrace} layout={barLayout} />
                {mapComputed && (
                  <div class="table-wrap table-scroll" style={{ marginTop: '0.75rem' }}>
                    <table class="data-table">
                      <thead>
                        <tr>
                          <th>{geoLevel}</th>
                          <th>DISTRIBUIDORA</th>
                          <th>Pronóstico</th>
                          <th>Var_MoM_pct</th>
                          <th>Var_YoY_pct</th>
                        </tr>
                      </thead>
                      <tbody>
                        {mapComputed.top15.map((r) => (
                          <tr key={r.id}>
                            <td>{r.name}</td>
                            <td>{r.distribuidora}</td>
                            <td>{r.energia_fmt}</td>
                            <td>
                              {r.var_mom !== null
                                ? `${truncatePct(r.var_mom, 2).toFixed(2)}%`
                                : '—'}
                            </td>
                            <td>
                              {r.var_yoy !== null
                                ? `${truncatePct(r.var_yoy, 2).toFixed(2)}%`
                                : '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Resumen Mensual Pivot */}
      <div class="panel">
        <h3 class="subsection-title">
          Resumen Mensual (Real vs Reconstruido vs Pronóstico Futuro)
        </h3>
        <div class="table-wrap table-scroll" style={{ maxHeight: '380px' }}>
          <table class="data-table">
            <thead>
              <tr>
                <th>Periodo</th>
                {pivotSummary.cols.map((c) => (
                  <th key={c}>{c} (GWh)</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {pivotSummary.periods.map((p) => {
                const row = pivotSummary.periodsMap.get(p)!;
                return (
                  <tr key={p}>
                    <td>{p}</td>
                    {pivotSummary.cols.map((c) => (
                      <td key={c}>
                        {row[c] !== undefined ? row[c].toFixed(3) : '—'}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

