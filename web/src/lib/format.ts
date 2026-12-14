export function formatPeriod(ym: number | string): string {
  const s = String(ym);
  return s.length === 6 ? `${s.slice(0, 4)}-${s.slice(4)}` : s;
}

export function addMonthsYm(ym: number, delta: number): number {
  const y = Math.floor(ym / 100);
  const m = ym % 100;
  const idx = y * 12 + (m - 1) + delta;
  const ny = Math.floor(idx / 12);
  const nm = ((idx % 12) + 12) % 12;
  return ny * 100 + (nm + 1);
}

export function toTitleCase(str: string): string {
  return str
    .toLowerCase()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function fmtEnergy(mwh: number | null | undefined): string {
  if (mwh === null || mwh === undefined || Number.isNaN(mwh)) return '0.0 kWh';
  if (mwh >= 1000.0) return `${(mwh / 1e3).toFixed(3)} GWh`;
  if (mwh >= 1.0) return `${mwh.toFixed(2)} MWh (${(mwh / 1e3).toFixed(3)} GWh)`;
  return `${(mwh * 1e3).toFixed(1)} kWh (${mwh.toFixed(3)} MWh)`;
}

export function fmtTickMwh(mwh: number): string {
  if (mwh >= 1000.0) return `${(mwh / 1e3).toPrecision(2)} GWh`;
  if (mwh >= 1.0) return `${Math.round(mwh)} MWh`;
  return `${Math.round(mwh * 1e3)} kWh`;
}

export function fmtNum(val: number, decimals = 2): string {
  return val.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function percentile(arr: number[], p: number): number {
  if (arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export const PLOTLY_DARK_BASE: Record<string, unknown> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(15, 23, 42, 0.45)',
  font: { color: '#e2e8f0', family: 'Inter, system-ui, sans-serif', size: 12 },
  hoverlabel: {
    bgcolor: '#0f172a',
    bordercolor: '#334155',
    font: { color: '#f1f5f9', size: 12, family: 'Inter, system-ui, sans-serif' },
  },
  xaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.14)',
    zerolinecolor: 'rgba(148, 163, 184, 0.25)',
  },
  yaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.14)',
    zerolinecolor: 'rgba(148, 163, 184, 0.25)',
  },
};

