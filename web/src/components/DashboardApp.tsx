import { useEffect, useMemo, useState } from 'preact/hooks';
import { addMonthsYm, toTitleCase } from '../lib/format';
import type { MetaData, ProductData } from '../lib/types';
import ProductView, { type ProductRow } from './ProductView';

const DATA_CACHE: {
  meta?: MetaData;
  product?: ProductData;
} = {};

export default function DashboardApp() {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Product sliders
  const [horizonMonths, setHorizonMonths] = useState(4);
  const [gwhThreshold, setGwhThreshold] = useState(0.8);

  // Chained filters
  const [selectedDist, setSelectedDist] = useState('Todas');
  const [selectedUbigeo, setSelectedUbigeo] = useState('Todos');
  const [selectedTarifa, setSelectedTarifa] = useState('Todas');

  // Data state
  const [meta, setMeta] = useState<MetaData | null>(DATA_CACHE.meta ?? null);
  const [productData, setProductData] = useState<ProductData | null>(
    DATA_CACHE.product ?? null
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        if (!DATA_CACHE.meta) {
          const res = await fetch('./data/meta.json');
          if (!res.ok) throw new Error(`HTTP ${res.status} al cargar meta.json`);
          DATA_CACHE.meta = (await res.json()) as MetaData;
        }
        if (!DATA_CACHE.product) {
          const res = await fetch('./data/product.json');
          if (!res.ok) throw new Error(`HTTP ${res.status} al cargar product.json`);
          DATA_CACHE.product = (await res.json()) as ProductData;
        }
        if (active) {
          setMeta(DATA_CACHE.meta);
          setProductData(DATA_CACHE.product);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Error cargando datos');
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, []);

  const ubigeoLabels = useMemo(() => {
    const map = new Map<string, string>();
    if (!meta) return map;
    for (const u of meta.ubigeos) {
      if (u.d && u.d !== u.u) {
        const distN = toTitleCase(u.d);
        const depN = u.dep ? toTitleCase(u.dep) : '';
        map.set(u.u, depN ? `${distN} (${depN}) — ${u.u}` : `${distN} — ${u.u}`);
      }
    }
    return map;
  }, [meta]);

  const activeRegime = useMemo(() => {
    if (!productData) return null;
    return (
      productData.regimes.find(
        (r) => gwhThreshold >= r.threshold_min && gwhThreshold < r.threshold_max
      ) ?? productData.regimes[productData.regimes.length - 1]
    );
  }, [productData, gwhThreshold]);

  const allRows = useMemo(() => {
    if (!meta || !productData || !activeRegime) return [];
    const anomSet = new Set(
      activeRegime.anomalous_keys.map(([d, p]) => `${d}|${p}`)
    );
    const maxFutPeriod = addMonthsYm(202608, horizonMonths);
    const out: ProductRow[] = [];

    for (const r of productData.base) {
      const isAnom = anomSet.has(`${r[0]}|${r[3]}`);
      out.push({
        distIdx: r[0],
        dist: meta.distribuidoras[r[0]],
        uIdx: r[1],
        ubigeo: meta.ubigeos[r[1]]?.u ?? '',
        tIdx: r[2],
        tarifa: meta.tarifas[r[2]],
        periodo: r[3],
        mwh: r[4],
        tipo: isAnom ? 'Real (Anomalía Original)' : 'Real',
      });
    }

    for (const r of activeRegime.generated) {
      const tipo = meta.tipos[r[5]];
      if (tipo === 'Pronóstico Futuro' && r[3] > maxFutPeriod) continue;
      out.push({
        distIdx: r[0],
        dist: meta.distribuidoras[r[0]],
        uIdx: r[1],
        ubigeo: meta.ubigeos[r[1]]?.u ?? '',
        tIdx: r[2],
        tarifa: meta.tarifas[r[2]],
        periodo: r[3],
        mwh: r[4],
        tipo,
      });
    }
    return out;
  }, [meta, productData, activeRegime, horizonMonths]);

  // Chained filter options
  const distOptions = useMemo(() => {
    const s = new Set<string>();
    for (const r of allRows) s.add(r.dist);
    return ['Todas', ...Array.from(s).sort()];
  }, [allRows]);

  const byDist = useMemo(() => {
    if (selectedDist === 'Todas') return allRows;
    return allRows.filter((r) => r.dist === selectedDist);
  }, [allRows, selectedDist]);

  const ubigeoOptions = useMemo(() => {
    const s = new Set<string>();
    for (const r of byDist) {
      if (ubigeoLabels.size > 0 && !ubigeoLabels.has(r.ubigeo)) {
        continue;
      }
      s.add(r.ubigeo);
    }
    const sorted = Array.from(s).sort((a, b) =>
      (ubigeoLabels.get(a) ?? a).localeCompare(ubigeoLabels.get(b) ?? b)
    );
    return ['Todos', ...sorted];
  }, [byDist, ubigeoLabels]);

  useEffect(() => {
    if (selectedDist !== 'Todas' && !distOptions.includes(selectedDist)) {
      setSelectedDist('Todas');
    }
  }, [distOptions, selectedDist]);

  useEffect(() => {
    if (selectedUbigeo !== 'Todos' && !ubigeoOptions.includes(selectedUbigeo)) {
      setSelectedUbigeo('Todos');
    }
  }, [ubigeoOptions, selectedUbigeo]);

  const byUbigeo = useMemo(() => {
    if (selectedUbigeo === 'Todos') return byDist;
    return byDist.filter((r) => r.ubigeo === selectedUbigeo);
  }, [byDist, selectedUbigeo]);

  const tariffOptions = useMemo(() => {
    const s = new Set<string>();
    for (const r of byUbigeo) s.add(r.tarifa);
    return ['Todas', ...Array.from(s).sort()];
  }, [byUbigeo]);

  useEffect(() => {
    if (selectedTarifa !== 'Todas' && !tariffOptions.includes(selectedTarifa)) {
      setSelectedTarifa('Todas');
    }
  }, [tariffOptions, selectedTarifa]);

  const filtered = useMemo(() => {
    if (selectedTarifa === 'Todas') return byUbigeo;
    return byUbigeo.filter((r) => r.tarifa === selectedTarifa);
  }, [byUbigeo, selectedTarifa]);

  return (
    <div class="app-shell">
      <aside class={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div class="sidebar-header">
          <h2 class="sidebar-title">Configuración</h2>
          <button
            type="button"
            class="mobile-menu-btn"
            onClick={() => setSidebarOpen(false)}
          >
            ✕
          </button>
        </div>

        <div class="sidebar-section">
          <div class="control-group">
            <div class="control-header">
              <span>Horizonte futuro (meses tras 2026-08)</span>
              <span class="control-val">{horizonMonths}m</span>
            </div>
            <input
              type="range"
              min={1}
              max={6}
              step={1}
              value={horizonMonths}
              onInput={(e) =>
                setHorizonMonths(Number((e.target as HTMLInputElement).value))
              }
            />
          </div>

          <div class="control-group">
            <div class="control-header">
              <span>Umbral caída de GWh (ratio vs mediana 5m)</span>
              <span class="control-val">{gwhThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={0.95}
              step={0.05}
              value={gwhThreshold}
              onInput={(e) =>
                setGwhThreshold(Number((e.target as HTMLInputElement).value))
              }
            />
          </div>
        </div>

        <div class="source-caption">
          Fuente de datos: <strong>Cubo + Modelo Hito 3</strong>
        </div>

        <hr class="sidebar-divider" />

        <div class="sidebar-section">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}
          >
            <span class="sidebar-label">Filtros Territoriales y Tarifarios</span>
            {(selectedDist !== 'Todas' ||
              selectedUbigeo !== 'Todos' ||
              selectedTarifa !== 'Todas') && (
              <button
                type="button"
                class="btn-ghost"
                onClick={() => {
                  setSelectedDist('Todas');
                  setSelectedUbigeo('Todos');
                  setSelectedTarifa('Todas');
                }}
              >
                Limpiar
              </button>
            )}
          </div>

          <div class="control-group">
            <span class="control-header">Distribuidora</span>
            <select
              class="select-input"
              value={selectedDist}
              onChange={(e) =>
                setSelectedDist((e.target as HTMLSelectElement).value)
              }
            >
              {distOptions.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div class="control-group">
            <span class="control-header">Distrito (UBIGEO)</span>
            <select
              class="select-input"
              value={selectedUbigeo}
              onChange={(e) =>
                setSelectedUbigeo((e.target as HTMLSelectElement).value)
              }
            >
              {ubigeoOptions.map((u) => (
                <option key={u} value={u}>
                  {u === 'Todos' ? 'Todos' : ubigeoLabels.get(u) ?? u}
                </option>
              ))}
            </select>
          </div>

          <div class="control-group">
            <span class="control-header">Tarifa Eléctrica</span>
            <select
              class="select-input"
              value={selectedTarifa}
              onChange={(e) =>
                setSelectedTarifa((e.target as HTMLSelectElement).value)
              }
            >
              {tariffOptions.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div class="sidebar-metric">
          <div class="sidebar-metric-label">Observaciones seleccionadas</div>
          <div class="sidebar-metric-value">
            {filtered.length.toLocaleString('en-US')}
          </div>
        </div>
      </aside>

      <main class="main-content">
        <header class="page-header">
          <div>
            <h1 class="page-title">Plataforma de Predicción de Demanda Eléctrica</h1>
            <p class="page-subtitle">ENOSA &amp; Hidrandina — Evaluación CRISP-DM</p>
          </div>
          <button
            type="button"
            class="mobile-menu-btn"
            onClick={() => setSidebarOpen(true)}
          >
            ☰ Configuración y Filtros
          </button>
        </header>

        {error && <div class="alert alert-warning">Error: {error}</div>}

        {loading ? (
          <div class="loading-box">
            <div class="spinner" />
            <span>Cargando datos del modelo y series históricas...</span>
          </div>
        ) : filtered.length === 0 ? (
          <div class="alert alert-warning">
            No existen registros para la combinación de filtros seleccionada.
          </div>
        ) : meta && activeRegime ? (
          <ProductView
            meta={meta}
            filtered={filtered}
            regime={activeRegime}
            horizonMonths={horizonMonths}
          />
        ) : null}
      </main>
    </div>
  );
}
