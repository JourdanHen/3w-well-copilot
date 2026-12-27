import {
  Activity,
  AlertTriangle,
  BookOpenCheck,
  CheckCircle2,
  Cpu,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { SopDrawer } from "./components/SopDrawer";
import { TelemetryStripChart } from "./components/TelemetryStripChart";
import type {
  CopilotDiagnosis,
  DetectionResult,
  SOPDetail,
  ScenarioInfo,
  SeverityLevel,
  TelemetryPoint,
  TickPayload,
} from "./types";

const MAX_CHART_POINTS = 140;

const EVENT_LABELS_PT: Record<number, string> = {
  [-1]: "Anomalia Não Catalogada (Open-World)",
  0: "Operação Normal",
  1: "Aumento Súbito de BSW",
  2: "Fechamento Espúrio de DHSV",
  3: "Golfada Severa",
  8: "Hidrato na Linha de Produção",
};

const GATE_REASON_PT: Record<string, string> = {
  confirmed_k_of_n: "Confirmado (3/5)",
  open_world_confirmed: "Open-World (3/5)",
  suppressed_cooldown: "Em Cooldown (60s)",
  hysteresis_active: "Mantido (Histerese)",
  below_k_of_n: "Pré-alarme (< 3/5)",
  open_world_pending_k_of_n: "Suspeita Open-World",
  normal_cleared: "Normalizado",
  normal: "Operação Estável",
  ws_stream: "Monitorando",
};

function formatFeatureLabel(rawFeature: string): string {
  const clean = rawFeature.includes("__") ? rawFeature.split("__")[1] : rawFeature;
  const map: Record<string, string> = {
    z_anchor: "desvio Z vs. início",
    rel_anchor: "variação % vs. início",
    rel_delta_win: "variação na janela 180s",
    rel_slope_win: "taxa de subida/queda",
    cv_win: "volatilidade local",
    rel_iqr_win: "dispersão IQR",
    rel_p2p_win: "amplitude 180s",
    osc_zero_cross: "frequência de oscilação",
    wav_high_ratio: "energia wavelet alta freq.",
    wav_low_ratio: "energia wavelet baixa freq.",
    rel_delta_15m: "tendência 15 min",
    rel_p2p_30m: "amplitude pico-a-pico 30 min",
    slope_flips_30m: "inversões cíclicas 30 min",
    delta_anchor: "mudança de estado da válvula",
  };
  return map[clean] ?? rawFeature;
}

function cleanActionText(txt: string): string {
  return txt
    .replace(/\$\\Delta P\$/g, "ΔP")
    .replace(/\$\\sigma\^2\s*=\s*0\$/g, "σ² = 0")
    .replace(/\*/g, "")
    .replace(/`/g, "");
}

const SEVERITY_BADGE: Record<SeverityLevel, string> = {
  NORMAL: "border-[#A7DFC1] bg-[#E8F5EE] text-[#006B35]",
  LOW: "border-[#B6D9EE] bg-[#EBF5FB] text-[#006298]",
  MEDIUM: "border-[#FDE08D] bg-[#FFF9E6] text-[#8A6100]",
  HIGH: "border-orange-300 bg-orange-50 text-orange-800",
  CRITICAL: "border-[#FECDCA] bg-[#FEF3F2] text-[#B42318]",
};

export const App: React.FC = () => {
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("");
  const [speed, setSpeed] = useState<number>(10);
  const [startNearEvent, setStartNearEvent] = useState<boolean>(true);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const [points, setPoints] = useState<TelemetryPoint[]>([]);
  const [latestTick, setLatestTick] = useState<TickPayload | null>(null);
  const [diagnosis, setDiagnosis] = useState<CopilotDiagnosis | null>(null);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [isRequestingDiagnosis, setIsRequestingDiagnosis] = useState<boolean>(false);

  const [activeSop, setActiveSop] = useState<SOPDetail | null>(null);
  const [highlightedSection, setHighlightedSection] = useState<string | null>(null);
  const [modelSummary, setModelSummary] = useState<string>(
    "LightGBM + TreeSHAP C++ · < 15 ms/janela"
  );

  const eventSourceRef = useRef<EventSource | null>(null);
  const pausedRef = useRef<boolean>(false);

  const closeStream = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
  }, []);

  useEffect(() => {
    fetch("/api/scenarios")
      .then((r) => r.json())
      .then((data) => {
        const list: ScenarioInfo[] = data.scenarios ?? [];
        setScenarios(list);
        const preferred = list.find((s) => s.event_class === 8) ?? list[0];
        if (preferred) setSelectedScenarioId(preferred.scenario_id);
      })
      .catch(() => {});

    fetch("/api/metrics")
      .then((r) => r.json())
      .then((rep) => {
        if (rep?.online_latency_ms && rep?.models_comparison?.lightgbm) {
          const ms = rep.online_latency_ms.predict_plus_treeshap_mean_ms;
          const f1Mix = rep.models_comparison.lightgbm.test_mixed.macro_f1;
          const f1Real = rep.models_comparison.lightgbm.test_real_only.macro_f1;
          setModelSummary(
            `LightGBM + TreeSHAP: ${ms} ms · F1 Real ${f1Real} · F1 Misto ${f1Mix}`
          );
        }
      })
      .catch(() => {});

    return () => closeStream();
  }, [closeStream]);

  const startStream = useCallback(
    (scenarioId: string, spd: number, nearEvent: boolean) => {
      if (!scenarioId) return;
      closeStream();
      setPoints([]);
      setLatestTick(null);
      setDiagnosis(null);
      pausedRef.current = false;
      setIsPlaying(true);

      const url = `/api/stream?scenario_id=${encodeURIComponent(
        scenarioId
      )}&speed=${spd}&step_seconds=15&start_near_event=${nearEvent}&max_windows=160`;
      const es = new EventSource(url);
      eventSourceRef.current = es;

      es.addEventListener("init", (ev) => {
        const parsed = JSON.parse((ev as MessageEvent).data);
        if (Array.isArray(parsed.seed_points)) {
          setPoints(parsed.seed_points);
        }
      });

      es.addEventListener("tick", (ev) => {
        if (pausedRef.current) return;
        const tick: TickPayload = JSON.parse((ev as MessageEvent).data);
        const enrichedPt: TelemetryPoint = {
          ...tick.telemetry_point,
          is_transient: tick.ground_truth.is_transient,
          alarm_confirmed: tick.detection.alarm_confirmed,
        };
        setLatestTick(tick);
        setPoints((prev) => [...prev.slice(-(MAX_CHART_POINTS - 1)), enrichedPt]);
        if (tick.diagnosis) {
          setDiagnosis(tick.diagnosis);
        }
      });

      es.addEventListener("complete", () => {
        setIsPlaying(false);
        es.close();
      });

      es.onerror = () => {
        setIsPlaying(false);
        es.close();
      };
    },
    [closeStream]
  );

  const handlePlayPause = () => {
    if (!eventSourceRef.current) {
      startStream(selectedScenarioId, speed, startNearEvent);
      return;
    }
    pausedRef.current = !pausedRef.current;
    setIsPlaying(!pausedRef.current);
  };

  const handleReset = () => {
    closeStream();
    setPoints([]);
    setLatestTick(null);
    setDiagnosis(null);
    setIsPlaying(false);
  };

  const handleManualDiagnose = async () => {
    if (!latestTick) return;
    setIsRequestingDiagnosis(true);
    try {
      const resp = await fetch("/api/diagnose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(latestTick.detection),
      });
      if (resp.ok) {
        const data: CopilotDiagnosis = await resp.json();
        setDiagnosis(data);
      }
    } finally {
      setIsRequestingDiagnosis(false);
    }
  };

  const handleOpenCitation = async (docId: string, section: string) => {
    const resp = await fetch(`/api/sops/${encodeURIComponent(docId)}`);
    if (resp.ok) {
      const detail: SOPDetail = await resp.json();
      setActiveSop(detail);
      setHighlightedSection(section);
    }
  };

  const det: DetectionResult | null = latestTick?.detection ?? null;
  const maxAbsShap = det?.top_drivers?.length
    ? Math.max(0.01, ...det.top_drivers.map((d) => Math.abs(d.shap_value)))
    : 1;

  const isAnomalyDetected = Boolean(det && det.predicted_class !== 0);
  const isAlarmActive = Boolean(latestTick?.alarm_state.is_alarm_active);
  const isTransient = Boolean(latestTick?.ground_truth.is_transient);

  return (
    <div className="min-h-screen bg-[#F4F7F6] text-[#121926]">
      {/* Filete de Identidade Petrobras (Verde #008542 · Ouro #FDC82F · Azul Offshore #006298) */}
      <div className="h-1.5 w-full bg-gradient-to-r from-[#008542] via-[#FDC82F] to-[#006298]" />

      {/* Cabeçalho Editorial Claro */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 shadow-2xs backdrop-blur-md">
        <div className="mx-auto flex max-w-[1520px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
          <div className="flex items-center gap-3">
            <div className="relative flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-[#008542] text-white shadow-xs">
              <Gauge className="h-5 w-5" />
              <span className="absolute inset-x-0 bottom-0 h-1 bg-[#FDC82F]" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900">
                  3W Well Copilot
                </h1>
                <span className="inline-flex items-center gap-1 rounded-full border border-[#A7DFC1] bg-[#E8F5EE] px-2.5 py-0.5 text-[11px] font-bold text-[#006B35]">
                  <CheckCircle2 className="h-3 w-3 text-[#008542]" />
                  Petrobras 3W Dataset v2.0.0 · 1 Hz
                </span>
              </div>
              <p className="text-xs font-mono text-slate-500">{modelSummary}</p>
            </div>
          </div>

          {/* Controles de Poço & Replay */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Selecionar poço ou cenário"
              value={selectedScenarioId}
              onChange={(e) => {
                setSelectedScenarioId(e.target.value);
                handleReset();
              }}
              className="h-9 rounded-xl border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 shadow-2xs focus:border-[#008542] focus:outline-none"
            >
              {scenarios.map((sc) => (
                <option key={sc.scenario_id} value={sc.scenario_id}>
                  {sc.badge} — {sc.event_name_pt}
                </option>
              ))}
            </select>

            <label className="flex h-9 cursor-pointer items-center gap-1.5 rounded-xl border border-slate-200 bg-[#F8FAFC] px-3 text-xs font-semibold text-slate-700 hover:bg-slate-100">
              <input
                type="checkbox"
                checked={startNearEvent}
                onChange={(e) => setStartNearEvent(e.target.checked)}
                className="accent-[#008542]"
              />
              Pré-evento
            </label>

            <div className="flex h-9 items-center rounded-xl border border-slate-200 bg-slate-100 p-0.5">
              {[1, 10, 60].map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => {
                    setSpeed(spd);
                    if (eventSourceRef.current) {
                      startStream(selectedScenarioId, spd, startNearEvent);
                    }
                  }}
                  className={`h-7 rounded-lg px-2.5 text-xs font-mono font-bold transition ${
                    speed === spd
                      ? "bg-[#006298] text-white shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {spd}x
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handlePlayPause}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-[#008542] px-4 text-xs font-bold text-white shadow-xs transition hover:bg-[#006B35]"
            >
              {isPlaying ? (
                <>
                  <Pause className="h-3.5 w-3.5" /> Pausar
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" /> Iniciar Replay
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleReset}
              className="inline-flex h-9 items-center gap-1 rounded-xl border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>

            <button
              type="button"
              disabled={!latestTick || isRequestingDiagnosis}
              onClick={handleManualDiagnose}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-[#B6D9EE] bg-[#EBF5FB] px-3.5 text-xs font-bold text-[#006298] transition hover:bg-[#D8ECF8] disabled:opacity-45"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {isRequestingDiagnosis ? "Gerando..." : "Consultar Copiloto"}
            </button>
          </div>
        </div>
      </header>

      {/* Conteúdo Principal */}
      <main className="mx-auto max-w-[1520px] px-4 py-4 sm:px-5">
        {/* 4 KPIs Superiores (Estilo Editorial Claro com Paleta Petrobras) */}
        <section
          aria-label="Indicadores operacionais em tempo real"
          className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4"
        >
          {/* KPI 1: Classificação */}
          <div
            className={`rounded-2xl border p-3.5 shadow-2xs ${
              isAnomalyDetected
                ? "border-[#FECDCA] bg-[#FEF3F2]"
                : "border-slate-200 bg-white"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>Classificação Atual (Camada 2A)</span>
              {det && (
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-mono font-bold ${
                    isAnomalyDetected
                      ? "bg-white text-[#B42318]"
                      : "bg-[#E8F5EE] text-[#006B35]"
                  }`}
                >
                  {(det.confidence * 100).toFixed(1)}%
                </span>
              )}
            </div>
            <p
              className={`mt-1.5 text-base font-bold ${
                isAnomalyDetected ? "text-[#912018]" : "text-slate-900"
              }`}
            >
              {det
                ? EVENT_LABELS_PT[det.predicted_class] ?? det.event_key
                : "Aguardando stream..."}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Janela deslizante causal de 180 s
            </p>
          </div>

          {/* KPI 2: Gate ISA-18.2 */}
          <div
            className={`rounded-2xl border p-3.5 shadow-2xs ${
              isAlarmActive
                ? "border-[#FECDCA] bg-[#FEF3F2]"
                : isTransient
                  ? "border-[#FDE08D] bg-[#FFF9E6]"
                  : "border-[#A7DFC1] bg-[#E8F5EE]"
            }`}
          >
            <div
              className={`flex items-center justify-between text-xs font-semibold ${
                isAlarmActive
                  ? "text-[#B42318]"
                  : isTransient
                    ? "text-[#8A6100]"
                    : "text-[#006B35]"
              }`}
            >
              <span>Gate de Alarme ISA-18.2</span>
              {isAlarmActive ? (
                <ShieldAlert className="h-4 w-4 text-[#B42318]" />
              ) : isTransient ? (
                <Activity className="h-4 w-4 text-[#B58100]" />
              ) : (
                <CheckCircle2 className="h-4 w-4 text-[#008542]" />
              )}
            </div>
            <p
              className={`mt-1.5 text-base font-bold ${
                isAlarmActive
                  ? "text-[#912018]"
                  : isTransient
                    ? "text-[#7A5400]"
                    : "text-[#005A2B]"
              }`}
            >
              {isAlarmActive
                ? `ALARME ATIVO · ${
                    GATE_REASON_PT[latestTick?.alarm_state.reason ?? ""] ??
                    latestTick?.alarm_state.reason
                  }`
                : isTransient
                  ? "FASE TRANSIENTE (+100)"
                  : latestTick
                    ? `ESTÁVEL · ${
                        GATE_REASON_PT[latestTick.alarm_state.reason] ??
                        latestTick.alarm_state.reason
                      }`
                    : "PRONTO"}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-600">
              Confirmação 3 de 5 janelas · Cooldown 60 s
            </p>
          </div>

          {/* KPI 3: Open-World Guard (Azul Offshore Petrobras #006298) */}
          <div className="rounded-2xl border border-[#B6D9EE] bg-[#EBF5FB] p-3.5 shadow-2xs">
            <div className="flex items-center justify-between text-xs font-semibold text-[#006298]">
              <span>Guarda Open-World (Entropia)</span>
              <span className="rounded-full border border-[#B6D9EE] bg-white px-2 py-0.5 text-[10.5px] font-bold text-[#006298]">
                {det?.is_open_world_unknown ? "OPEN-WORLD" : "Catalogado"}
              </span>
            </div>
            <p className="mt-1.5 font-mono text-base font-bold text-[#004E7A]">
              {det ? `H = ${det.entropy.toFixed(3)} / 1.350` : "H = —"}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-600">
              Proteção contra falhas fora do escopo MVP
            </p>
          </div>

          {/* KPI 4: Saúde Valve-Aware */}
          <div
            className={`rounded-2xl border p-3.5 shadow-2xs ${
              det && !det.sensor_integrity.is_telemetry_reliable
                ? "border-[#FDE08D] bg-[#FFF9E6]"
                : "border-slate-200 bg-white"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>Saúde Valve-Aware (SOP-00)</span>
              <span className="rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[10.5px] font-mono font-semibold text-slate-700">
                {latestTick
                  ? `Janela ${latestTick.window_index + 1}/${latestTick.total_windows}`
                  : "Janela 0"}
              </span>
            </div>
            <p
              className={`mt-1.5 text-base font-bold ${
                det && !det.sensor_integrity.is_telemetry_reliable
                  ? "text-[#8A6100]"
                  : "text-[#008542]"
              }`}
            >
              {det
                ? det.sensor_integrity.is_telemetry_reliable
                  ? "18 Contínuos Íntegros"
                  : "Degradação Detectada"
                : "9 ESTADO-* Protegidos"}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Zero falso travamento em válvulas discretas
            </p>
          </div>
        </section>

        {/* Grade Principal em 2 Colunas */}
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Coluna Esquerda (7/12): 3 Gráficos Multivariados Sincronizados */}
          <div className="space-y-3.5 xl:col-span-7">
            <TelemetryStripChart
              title="Pressões Subsuperfície, ANM e Superfície [MPa]"
              subtitle="Faixa amarelo-ouro = período transiente (+100) · Linha tracejada = confirmação ISA-18.2"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "p_pdg_mpa", label: "P-PDG", color: "#006298", unit: "MPa" },
                { key: "p_tpt_mpa", label: "P-TPT", color: "#008542", unit: "MPa" },
                { key: "p_mon_ckp_mpa", label: "P-MON-CKP", color: "#D97706", unit: "MPa" },
              ]}
            />

            <TelemetryStripChart
              title="Perfil Termodinâmico ANM & Choke [°C]"
              subtitle="Unificação causal T-CKP (T-MON-CKP / T-JUS-CKP) para assinatura Joule-Thomson"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "t_tpt_c", label: "T-TPT", color: "#008542", unit: "°C" },
                { key: "t_ckp_c", label: "T-CKP", color: "#B42318", unit: "°C" },
              ]}
            />

            <TelemetryStripChart
              title="Estados Discretos de Válvulas & Abertura de Choke"
              subtitle="ESTADO-DHSV [0..1] isento de falso frozen-sensor (SOP-00 §2.2) · ABER-CKP [%]"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "estado_dhsv", label: "ESTADO-DHSV", color: "#006298", unit: "" },
                { key: "aber_ckp_pct", label: "ABER-CKP", color: "#008542", unit: "%" },
              ]}
            />
          </div>

          {/* Coluna Direita (5/12): TreeSHAP + Card do Copiloto Agêntico */}
          <div className="space-y-4 xl:col-span-5">
            {/* Painel TreeSHAP */}
            <section className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-xs">
              <div className="mb-3 flex items-center justify-between border-b border-slate-100 pb-2.5">
                <div className="flex items-center gap-2">
                  <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#EBF5FB] text-[#006298]">
                    <Cpu className="h-4 w-4" />
                  </div>
                  <h2 className="text-xs font-bold tracking-wide text-slate-800 uppercase">
                    Atribuição Física Local — Top-5 TreeSHAP
                  </h2>
                </div>
                <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-mono text-slate-600">
                  C++ pred_contrib
                </span>
              </div>

              {det && det.top_drivers.length > 0 ? (
                <div className="space-y-2.5">
                  {det.top_drivers.map((drv, idx) => {
                    const widthPct = Math.min(
                      100,
                      (Math.abs(drv.shap_value) / maxAbsShap) * 100
                    );
                    const isPositive = drv.shap_value >= 0;
                    return (
                      <div
                        key={`${drv.sensor}-${drv.feature_name}-${idx}`}
                        className="space-y-1"
                      >
                        <div className="flex items-center justify-between text-xs font-mono">
                          <span className="font-bold text-slate-800">
                            {drv.sensor}{" "}
                            <span className="font-sans font-normal text-slate-500">
                              · {formatFeatureLabel(drv.feature_name)}
                            </span>
                          </span>
                          <span
                            className={`font-bold ${
                              isPositive ? "text-[#006298]" : "text-[#008542]"
                            }`}
                          >
                            SHAP {drv.shap_value >= 0 ? "+" : ""}
                            {drv.shap_value.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className={`h-full rounded-full ${
                              isPositive ? "bg-[#006298]" : "bg-[#008542]"
                            }`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-xs text-slate-500">
                  Inicie o replay para visualizar os 5 sensores/atributos dominantes na janela causal.
                </p>
              )}

              {det && (
                <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px]">
                  <span className="text-slate-500">
                    Travados:{" "}
                    <strong className="font-mono text-slate-800">
                      {det.sensor_integrity.frozen_continuous_sensors.join(", ") ||
                        "nenhum"}
                    </strong>
                  </span>
                  <span className="text-slate-500">
                    NaN &gt; 30%:{" "}
                    <strong className="font-mono text-slate-800">
                      {det.sensor_integrity.high_missing_sensors.join(", ") ||
                        "nenhum"}
                    </strong>
                  </span>
                </div>
              )}
            </section>

            {/* Card do Copiloto Agêntico + Hybrid RAG */}
            <section className="overflow-hidden rounded-2xl border border-slate-200/90 bg-white shadow-xs">
              <div className="h-1 w-full bg-gradient-to-r from-[#008542] via-[#FDC82F] to-[#006298]" />
              <div className="p-4">
                <div className="mb-3 flex items-center justify-between border-b border-slate-100 pb-2.5">
                  <div className="flex items-center gap-2">
                    <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#E8F5EE] text-[#008542]">
                      <BookOpenCheck className="h-4 w-4" />
                    </div>
                    <h2 className="text-xs font-bold tracking-wide text-slate-800 uppercase">
                      Laudo do Copiloto Agêntico (Hybrid RAG BM25 + Dense)
                    </h2>
                  </div>
                  {diagnosis && (
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-mono font-bold ${
                        SEVERITY_BADGE[diagnosis.severity]
                      }`}
                    >
                      {diagnosis.severity}
                    </span>
                  )}
                </div>

                {diagnosis ? (
                  <div className="space-y-3.5">
                    <div>
                      <h3 className="text-base font-bold text-slate-900">
                        {diagnosis.event_name_pt}
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-slate-600">
                        {diagnosis.summary}
                      </p>
                    </div>

                    {/* Travas Críticas de Segurança (ex.: SOP-02 §3.2 / SOP-08 §3.2) */}
                    {diagnosis.safety_warnings.length > 0 && (
                      <div className="rounded-2xl border border-[#FECDCA] bg-[#FEF3F2] p-3.5">
                        <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-[#B42318] uppercase">
                          <AlertTriangle className="h-4 w-4" />
                          Travas Críticas de Segurança Operacional
                        </div>
                        <ul className="space-y-1.5 text-xs leading-relaxed text-[#912018]">
                          {Array.from(
                            new Set(diagnosis.safety_warnings.map(cleanActionText))
                          ).map((warn, i) => (
                            <li key={i}>{warn}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Ações Operacionais Recomendadas */}
                    <div>
                      <h4 className="mb-1.5 text-[11px] font-bold tracking-wide text-slate-500 uppercase">
                        Ações Operacionais Recomendadas
                      </h4>
                      <ol className="list-decimal space-y-1.5 pl-4 text-xs leading-relaxed text-slate-800">
                        {Array.from(
                          new Set(diagnosis.recommended_actions.map(cleanActionText))
                        ).map((act, i) => (
                          <li key={i}>{act}</li>
                        ))}
                      </ol>
                    </div>

                    {/* Citações Clicáveis */}
                    <div>
                      <h4 className="mb-1.5 text-[11px] font-bold tracking-wide text-slate-500 uppercase">
                        Citações Auditadas (clique para abrir o SOP)
                      </h4>
                      <div className="flex flex-wrap gap-2">
                        {diagnosis.citations.map((cit) => (
                          <button
                            key={`${cit.doc_id}-${cit.section}`}
                            type="button"
                            onClick={() => handleOpenCitation(cit.doc_id, cit.section)}
                            className="rounded-xl border border-[#A7DFC1] bg-[#E8F5EE] px-2.5 py-1 text-xs font-mono font-bold text-[#006B35] transition hover:bg-[#D3EEDF]"
                          >
                            [{cit.doc_id} {cit.section}]
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-slate-300 bg-[#F8FAFC] p-4 text-xs leading-relaxed text-slate-600">
                    O Copiloto é acionado automaticamente assim que o Gate{" "}
                    <strong className="text-slate-900">ISA-18.2</strong> confirma 3 de 5
                    janelas anômalas (evitando chamadas desnecessárias ao LLM), ou a qualquer
                    momento clicando em{" "}
                    <strong className="text-[#006298]">Consultar Copiloto</strong>.
                  </div>
                )}
              </div>
            </section>
          </div>
        </div>
      </main>

      <SopDrawer
        sop={activeSop}
        highlightedSection={highlightedSection}
        onClose={() => setActiveSop(null)}
      />
    </div>
  );
};

export default App;
