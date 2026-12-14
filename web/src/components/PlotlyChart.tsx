import { useEffect, useRef } from 'preact/hooks';

interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
  config?: Record<string, unknown>;
  style?: Record<string, string | number>;
}

type PlotlyModule = {
  react: (el: HTMLElement, d: unknown[], l: unknown, c?: unknown) => Promise<unknown>;
  purge: (el: HTMLElement) => void;
  Plots: { resize: (el: HTMLElement) => void };
};

let cachedPlotly: PlotlyModule | null = null;
let plotlyPromise: Promise<PlotlyModule> | null = null;

function getPlotly(): Promise<PlotlyModule> {
  if (cachedPlotly) return Promise.resolve(cachedPlotly);
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min').then((mod) => {
      cachedPlotly = (mod.default ?? mod) as unknown as PlotlyModule;
      return cachedPlotly;
    });
  }
  return plotlyPromise;
}

const DEFAULT_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['lasso2d', 'select2d'],
};

export default function PlotlyChart({ data, layout, config, style }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    getPlotly().then((Plotly) => {
      if (!active || !containerRef.current) return;
      Plotly.react(
        containerRef.current,
        data,
        layout,
        config ? { ...DEFAULT_CONFIG, ...config } : DEFAULT_CONFIG
      );
    });
    return () => {
      active = false;
    };
  }, [data, layout, config]);

  useEffect(() => {
    const onResize = () => {
      if (cachedPlotly && containerRef.current) {
        cachedPlotly.Plots.resize(containerRef.current);
      }
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      if (cachedPlotly && containerRef.current) {
        cachedPlotly.purge(containerRef.current);
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      style={{ width: '100%', minHeight: '320px', ...style }}
    />
  );
}
