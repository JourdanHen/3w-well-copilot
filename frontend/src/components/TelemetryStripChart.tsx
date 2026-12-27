import React from "react";
import type { TelemetryPoint } from "../types";

export interface SeriesConfig {
  key: keyof TelemetryPoint;
  label: string;
  color: string;
  unit: string;
}

interface TelemetryStripChartProps {
  title: string;
  subtitle: string;
  points: TelemetryPoint[];
  series: SeriesConfig[];
  hoverIndex: number | null;
  onHoverIndex: (idx: number | null) => void;
  fixedDomain?: [number, number];
}

export const TelemetryStripChart: React.FC<TelemetryStripChartProps> = ({
  title,
  subtitle,
  points,
  series,
  hoverIndex,
  onHoverIndex,
  fixedDomain,
}) => {
  const width = 760;
  const height = 165;
  const padL = 54;
  const padR = 16;
  const padT = 14;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allValues: number[] = [];
  for (const pt of points) {
    for (const s of series) {
      const v = pt[s.key];
      if (typeof v === "number" && Number.isFinite(v)) {
        allValues.push(v);
      }
    }
  }

  let minY = fixedDomain ? fixedDomain[0] : 0;
  let maxY = fixedDomain ? fixedDomain[1] : 1;
  if (!fixedDomain && allValues.length > 0) {
    const rawMin = Math.min(...allValues);
    const rawMax = Math.max(...allValues);
    const span = Math.max(0.05, rawMax - rawMin);
    minY = rawMin - span * 0.12;
    maxY = rawMax + span * 0.12;
  }

  const n = points.length;
  const xAt = (i: number): number =>
    n <= 1 ? padL : padL + (i / (n - 1)) * plotW;
  const yAt = (val: number): number =>
    padT + plotH - ((val - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  // Regiões sombreadas de período transiente (+100)
  const transientSpans: Array<[number, number]> = [];
  let activeStart: number | null = null;
  for (let i = 0; i < n; i++) {
    if (points[i].is_transient) {
      if (activeStart === null) activeStart = i;
    } else if (activeStart !== null) {
      transientSpans.push([activeStart, i - 1]);
      activeStart = null;
    }
  }
  if (activeStart !== null) {
    transientSpans.push([activeStart, n - 1]);
  }

  const confirmedIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (points[i].alarm_confirmed) confirmedIndices.push(i);
  }

  const buildPath = (key: keyof TelemetryPoint): string => {
    const cmds: string[] = [];
    let penDown = false;
    for (let i = 0; i < n; i++) {
      const raw = points[i][key];
      if (typeof raw !== "number" || !Number.isFinite(raw)) {
        penDown = false;
        continue;
      }
      const x = xAt(i).toFixed(1);
      const y = yAt(raw).toFixed(1);
      cmds.push(`${penDown ? "L" : "M"}${x},${y}`);
      penDown = true;
    }
    return cmds.join(" ");
  };

  const activeIdx =
    hoverIndex !== null && hoverIndex >= 0 && hoverIndex < n
      ? hoverIndex
      : n > 0
        ? n - 1
        : null;
  const activePoint = activeIdx !== null ? points[activeIdx] : null;

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (n === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(padL, Math.min(padL + plotW, relX));
    const ratio = (clamped - padL) / Math.max(1, plotW);
    onHoverIndex(Math.round(ratio * Math.max(0, n - 1)));
  };

  return (
    <div className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-3.5 shadow-sm">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold tracking-wide text-slate-200 uppercase">
            {title}
          </h3>
          <p className="text-[11px] text-slate-400">{subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
          {series.map((s) => {
            const val = activePoint ? activePoint[s.key] : null;
            return (
              <div key={String(s.key)} className="flex items-center gap-1.5">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: s.color }}
                />
                <span className="text-slate-300">{s.label}:</span>
                <span className="font-semibold text-slate-100">
                  {typeof val === "number" ? `${val.toFixed(2)} ${s.unit}` : "—"}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-38 w-full select-none overflow-visible"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => onHoverIndex(null)}
        role="img"
        aria-label={title}
      >
        {/* Linhas de grade horizontais */}
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const labelVal = minY + (maxY - minY) * frac;
          return (
            <g key={frac}>
              <line
                x1={padL}
                x2={padL + plotW}
                y1={y}
                y2={y}
                stroke="#162b3d"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono"
              >
                {labelVal.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* Faixas sombreadas de fase transiente (+100) */}
        {transientSpans.map(([sIdx, eIdx], idx) => {
          const x1 = xAt(sIdx);
          const x2 = Math.max(x1 + 3, xAt(eIdx));
          return (
            <g key={`tr-${idx}`}>
              <rect
                x={x1}
                y={padT}
                width={x2 - x1}
                height={plotH}
                fill="#f97316"
                fillOpacity={0.13}
              />
              <text
                x={x1 + 4}
                y={padT + 11}
                className="fill-orange-300 text-[9px] font-mono"
              >
                Transiente (+100)
              </text>
            </g>
          );
        })}

        {/* Séries temporais */}
        {allValues.length > 0 ? (
          series.map((s) => (
            <path
              key={String(s.key)}
              d={buildPath(s.key)}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ))
        ) : (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2}
            textAnchor="middle"
            className="fill-slate-500 text-xs"
          >
            Sem leitura ativa neste conjunto de canais para o poço selecionado
          </text>
        )}

        {/* Linhas verticais de confirmação ISA-18.2 */}
        {confirmedIndices.map((cIdx) => {
          const cx = xAt(cIdx);
          return (
            <g key={`conf-${cIdx}`}>
              <line
                x1={cx}
                x2={cx}
                y1={padT}
                y2={padT + plotH}
                stroke="#f43f5e"
                strokeWidth={1.75}
                strokeDasharray="4 2"
              />
              <text
                x={Math.min(padL + plotW - 68, cx + 4)}
                y={padT + plotH - 5}
                className="fill-rose-400 text-[9px] font-semibold font-mono"
              >
                ISA-18.2 Confirmado
              </text>
            </g>
          );
        })}

        {/* Cursor sincronizado */}
        {hoverIndex !== null && hoverIndex >= 0 && hoverIndex < n && (
          <line
            x1={xAt(hoverIndex)}
            x2={xAt(hoverIndex)}
            y1={padT}
            y2={padT + plotH}
            stroke="#38bdf8"
            strokeOpacity={0.65}
            strokeWidth={1}
          />
        )}

        {/* Eixo de tempo inferior */}
        {n > 0 && (
          <>
            <text
              x={padL}
              y={height - 5}
              className="fill-slate-500 text-[10px] font-mono"
            >
              {points[0].timestamp.slice(11, 19)}
            </text>
            <text
              x={padL + plotW}
              y={height - 5}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {activePoint ? activePoint.timestamp.slice(11, 19) : ""}
            </text>
          </>
        )}
      </svg>
    </div>
  );
};
