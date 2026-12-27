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
    if (rawMax <= 1.05 && rawMin >= 0 && rawMax - rawMin < 0.2) {
      // Escala limpa [0..1] para estados discretos de válvulas constantes
      minY = 0;
      maxY = 1.05;
    } else {
      const span = Math.max(0.2, rawMax - rawMin);
      minY = rawMin >= 0 ? Math.max(0, rawMin - span * 0.12) : rawMin - span * 0.12;
      maxY = rawMax + span * 0.12;
    }
  }

  const n = points.length;
  const xAt = (i: number): number =>
    n <= 1 ? padL : padL + (i / (n - 1)) * plotW;
  const yAt = (val: number): number =>
    padT + plotH - ((val - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  // Regiões sombreadas de período transiente (+100) em Ouro Petrobras (#FDC82F)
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

  // Exibe apenas o instante exato da 1ª confirmação ISA-18.2 (evita poluição visual de múltiplos marcadores no cooldown)
  const firstConfirmedIdx = points.findIndex((pt) => Boolean(pt.alarm_confirmed));
  const confirmedIndices: number[] = firstConfirmedIdx >= 0 ? [firstConfirmedIdx] : [];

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
    <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-xs">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
        <div className="flex items-start gap-2">
          <span className="mt-0.5 inline-block h-3.5 w-1 rounded-full bg-[#008542]" />
          <div>
            <h3 className="text-xs font-bold tracking-wide text-slate-800 uppercase">
              {title}
            </h3>
            <p className="text-[11px] text-slate-500">{subtitle}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          {series.map((s) => {
            const val = activePoint ? activePoint[s.key] : null;
            return (
              <div
                key={String(s.key)}
                className="flex items-center gap-1.5 rounded-lg border border-slate-200/80 bg-[#F8FAFC] px-2.5 py-0.5"
              >
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: s.color }}
                />
                <span className="text-slate-600">{s.label}:</span>
                <span className="font-bold text-slate-900">
                  {typeof val === "number" ? `${val.toFixed(2)} ${s.unit}` : "—"}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-38 w-full select-none overflow-visible rounded-xl border border-slate-100 bg-[#FAFCFB]"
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
                stroke="#E2E8F0"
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

        {/* Faixas sombreadas de fase transiente (+100) em Amarelo Ouro Petrobras */}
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
                fill="#FDC82F"
                fillOpacity={0.24}
              />
              <text
                x={x1 + 4}
                y={padT + 11}
                className="fill-[#8A6100] text-[9px] font-bold font-mono"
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
              strokeWidth={2.25}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ))
        ) : (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2}
            textAnchor="middle"
            className="fill-slate-400 text-xs font-medium"
          >
            {n > 0
              ? "Sensores deste grupo ausentes/não instrumentados neste poço (NaN nativo)"
              : "Clique em “Iniciar Replay” para transmitir a telemetria 1 Hz deste poço"}
          </text>
        )}

        {/* Marcador vertical único do instante de confirmação ISA-18.2 */}
        {confirmedIndices.map((cIdx) => {
          const cx = xAt(cIdx);
          const placeLeft = cx > padL + plotW - 125;
          return (
            <g key={`conf-${cIdx}`}>
              <line
                x1={cx}
                x2={cx}
                y1={padT}
                y2={padT + plotH}
                stroke="#B42318"
                strokeWidth={2}
                strokeDasharray="4 2"
              />
              <rect
                x={placeLeft ? cx - 114 : cx + 4}
                y={padT + plotH - 18}
                width={110}
                height={15}
                rx={4}
                fill="#FEF3F2"
                stroke="#FECDCA"
              />
              <text
                x={placeLeft ? cx - 59 : cx + 59}
                y={padT + plotH - 7.5}
                textAnchor="middle"
                className="fill-[#B42318] text-[9px] font-bold font-mono"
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
            stroke="#006298"
            strokeOpacity={0.6}
            strokeWidth={1.2}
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
              className="fill-slate-700 text-[10px] font-semibold font-mono"
            >
              {activePoint ? activePoint.timestamp.slice(11, 19) : ""}
            </text>
          </>
        )}
      </svg>
    </div>
  );
};
