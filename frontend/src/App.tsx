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

const SEVERITY_BADGE: Record<SeverityLevel, string> = {
  NORMAL: "bg-teal-500/15 text-teal-300 border-teal-500/40",
  LOW: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  MEDIUM: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  HIGH: "bg-orange-500/20 text-orange-300 border-orange-500/40",
  CRITICAL: "bg-rose-500/20 text-rose-300 border-rose-500/50",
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
        const preferred =
          list.find((s) => s.event_class === 8) ?? list[0];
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

  return (
    <div className="min-h-screen bg-[#071018] text-slate-100">
      {/* Top Control Room Header */}
      <header className="border-b border-[#183044] bg-[#0a1622]/95 px-5 py-3.5 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1540px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-teal-500/30 bg-teal-500/15 text-teal-300">
              <Gauge className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-100">
                  3W Well Copilot
                </h1>
                <span className="rounded-full border border-teal-500/30 bg-teal-950/60 px-2.5 py-0.5 text-[11px] font-mono text-teal-300">
                  Petrobras 3W v2.0.0 · 1 Hz
                </span>
              </div>
              <p className="text-xs font-mono text-slate-400">{modelSummary}</p>
            </div>
          </div>

          {/* Playback & Scenario Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Selecionar poço ou cenário"
              value={selectedScenarioId}
              onChange={(e) => {
                setSelectedScenarioId(e.target.value);
                handleReset();
              }}
              className="rounded-lg border border-[#21415c] bg-[#0e1e2c] px-3 py-1.5 text-xs font-medium text-slate-100 focus:border-teal-400 focus:outline-none"
            >
              {scenarios.map((sc) => (
                <option key={sc.scenario_id} value={sc.scenario_id}>
                  {sc.badge} — {sc.event_name_pt}
                </option>
              ))}
            </select>

            <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#1d3950] bg-[#0e1e2c] px-2.5 py-1.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={startNearEvent}
                onChange={(e) => setStartNearEvent(e.target.checked)}
                className="accent-teal-500"
              />
              Pré-evento
            </label>

            <div className="flex items-center rounded-lg border border-[#1d3950] bg-[#0e1e2c] p-0.5">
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
                  className={`rounded-md px-2.5 py-1 text-xs font-mono font-semibold transition ${
                    speed === spd
                      ? "bg-teal-500 text-slate-950"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  {spd}x
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handlePlayPause}
              className="flex items-center gap-1.5 rounded-lg bg-teal-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 shadow-sm transition hover:bg-teal-400"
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
              className="flex items-center gap-1 rounded-lg border border-[#22425e] bg-[#102131] px-2.5 py-1.5 text-xs text-slate-300 hover:bg-[#162d42]"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>

            <button
              type="button"
              disabled={!latestTick || isRequestingDiagnosis}
              onClick={handleManualDiagnose}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-40"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {isRequestingDiagnosis ? "Gerando..." : "Consultar Copiloto"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Control Room Grid */}
      <main className="mx-auto max-w-[1540px] px-5 py-4">
        {/* Status Strip (ISA-18.2 + Confidence + Entropy + Window Progress) */}
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-3.5">
            <span className="text-[11px] font-medium text-slate-400 uppercase">
              Classificação Atual (Camada 2A)
            </span>
            <div className="mt-1 flex items-center justify-between">
              <span className="text-sm font-bold text-slate-100">
                {det
                  ? EVENT_LABELS_PT[det.predicted_class] ?? det.event_key
                  : "Aguardando stream..."}
              </span>
              {det && (
                <span className="rounded bg-slate-800 px-2 py-0.5 text-xs font-mono text-cyan-300">
                  {(det.confidence * 100).toFixed(1)}%
                </span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-3.5">
            <span className="text-[11px] font-medium text-slate-400 uppercase">
              Gate de Alarme ISA-18.2 (3 de 5 + Cooldown 60s)
            </span>
            <div className="mt-1 flex items-center justify-between">
              {latestTick?.alarm_state.is_alarm_active ? (
                <span className="inline-flex items-center gap-1.5 text-sm font-bold text-rose-400">
                  <ShieldAlert className="h-4 w-4" />
                  ALARME ATIVO ({latestTick.alarm_state.reason})
                </span>
              ) : latestTick?.ground_truth.is_transient ? (
                <span className="inline-flex items-center gap-1.5 text-sm font-bold text-orange-300">
                  <Activity className="h-4 w-4" />
                  FASE TRANSIENTE (+100)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-teal-300">
                  <CheckCircle2 className="h-4 w-4" />
                  {latestTick ? `ESTÁVEL (${latestTick.alarm_state.reason})` : "PRONTO"}
                </span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-3.5">
            <span className="text-[11px] font-medium text-slate-400 uppercase">
              Guarda Open-World (Entropia de Shannon)
            </span>
            <div className="mt-1 flex items-center justify-between">
              <span className="font-mono text-sm font-bold text-slate-100">
                {det ? `H = ${det.entropy.toFixed(3)} / 1.350` : "H = —"}
              </span>
              {det?.is_open_world_unknown ? (
                <span className="rounded border border-purple-500/40 bg-purple-500/20 px-2 py-0.5 text-[11px] font-semibold text-purple-200">
                  OPEN-WORLD
                </span>
              ) : (
                <span className="text-xs text-teal-400">Escopo Catalogado</span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-3.5">
            <span className="text-[11px] font-medium text-slate-400 uppercase">
              Saúde Valve-Aware (SOP-00)
            </span>
            <div className="mt-1 flex items-center justify-between">
              <span
                className={`text-sm font-bold ${
                  det?.sensor_integrity.is_telemetry_reliable !== false
                    ? "text-teal-300"
                    : "text-amber-300"
                }`}
              >
                {det
                  ? det.sensor_integrity.is_telemetry_reliable
                    ? "18 Contínuos Íntegros"
                    : "Degradação Detectada"
                  : "9 ESTADO-* Protegidos"}
              </span>
              <span className="rounded bg-[#112436] px-2 py-0.5 text-[11px] font-mono text-slate-300">
                {latestTick
                  ? `Janela ${latestTick.window_index + 1}/${latestTick.total_windows}`
                  : "Janela 0"}
              </span>
            </div>
          </div>
        </div>

        {/* Two-Column Main Body: Left = 3 Synchronized Charts | Right = TreeSHAP + Sensor Health + Copilot Card */}
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Left Column (7/12): Multivariate Synchronized Curves */}
          <div className="space-y-3.5 xl:col-span-7">
            <TelemetryStripChart
              title="Pressões Subsuperfície, ANM e Superfície [MPa]"
              subtitle="Faixa laranja = período transiente (+100) · Linha tracejada = confirmação ISA-18.2"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "p_pdg_mpa", label: "P-PDG", color: "#38bdf8", unit: "MPa" },
                { key: "p_tpt_mpa", label: "P-TPT", color: "#14b8a6", unit: "MPa" },
                { key: "p_mon_ckp_mpa", label: "P-MON-CKP", color: "#fb923c", unit: "MPa" },
              ]}
            />

            <TelemetryStripChart
              title="Perfil Termodinâmico ANM & Choke [°C]"
              subtitle="Unificação causal T-CKP (T-MON-CKP / T-JUS-CKP) para assinatura Joule-Thomson"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "t_tpt_c", label: "T-TPT", color: "#2dd4bf", unit: "°C" },
                { key: "t_ckp_c", label: "T-CKP", color: "#f43f5e", unit: "°C" },
              ]}
            />

            <TelemetryStripChart
              title="Estados Discretos de Válvulas & Abertura de Choke"
              subtitle="ESTADO-DHSV [0..1] isento de falso frozen-sensor (SOP-00 §2.2) · ABER-CKP [%]"
              points={points}
              hoverIndex={hoverIndex}
              onHoverIndex={setHoverIndex}
              series={[
                { key: "estado_dhsv", label: "ESTADO-DHSV", color: "#a78bfa", unit: "" },
                { key: "aber_ckp_pct", label: "ABER-CKP", color: "#34d399", unit: "%" },
              ]}
            />
          </div>

          {/* Right Column (5/12): TreeSHAP Drivers + Valve-Aware Audit + Copilot RAG Card */}
          <div className="space-y-4 xl:col-span-5">
            {/* TreeSHAP Top-5 Physical Drivers */}
            <section className="rounded-xl border border-[#1a3348] bg-[#0c1824] p-4">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="h-4 w-4 text-cyan-400" />
                  <h2 className="text-xs font-semibold tracking-wide text-slate-200 uppercase">
                    Atribuição Física Local — Top-5 TreeSHAP
                  </h2>
                </div>
                <span className="text-[11px] font-mono text-slate-400">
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
                      <div key={`${drv.sensor}-${drv.feature_name}-${idx}`} className="space-y-1">
                        <div className="flex items-center justify-between text-xs font-mono">
                          <span className="font-semibold text-slate-200">
                            {drv.sensor}{" "}
                            <span className="font-normal text-slate-400">
                              ({drv.feature_name})
                            </span>
                          </span>
                          <span
                            className={
                              isPositive ? "text-rose-300" : "text-teal-300"
                            }
                          >
                            SHAP {drv.shap_value >= 0 ? "+" : ""}
                            {drv.shap_value.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[#132637]">
                          <div
                            className={`h-full rounded-full ${
                              isPositive ? "bg-rose-500" : "bg-teal-500"
                            }`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-xs text-slate-400">
                  Inicie o replay para visualizar os 5 sensores/atributos dominantes na janela causal.
                </p>
              )}

              {/* Sensor Integrity Mini-Footer */}
              {det && (
                <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-[#162b3d] pt-2.5 text-[11px]">
                  <span className="text-slate-400">
                    Travados:{" "}
                    <strong className="font-mono text-slate-200">
                      {det.sensor_integrity.frozen_continuous_sensors.join(", ") || "nenhum"}
                    </strong>
                  </span>
                  <span className="text-slate-400">
                    NaN &gt; 30%:{" "}
                    <strong className="font-mono text-slate-200">
                      {det.sensor_integrity.high_missing_sensors.join(", ") || "nenhum"}
                    </strong>
                  </span>
                </div>
              )}
            </section>

            {/* Copilot Agent + Hybrid RAG Diagnostic Card */}
            <section className="rounded-xl border border-[#1f3d56] bg-[#0d1b28] p-4 shadow-md">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <BookOpenCheck className="h-4 w-4 text-teal-400" />
                  <h2 className="text-xs font-semibold tracking-wide text-slate-200 uppercase">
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
                    <h3 className="text-base font-bold text-slate-100">
                      {diagnosis.event_name_pt}
                    </h3>
                    <p className="mt-1 text-xs leading-relaxed text-slate-300">
                      {diagnosis.summary}
                    </p>
                  </div>

                  {/* Mandatory Safety Warnings (e.g. SOP-02 §3.2 / SOP-08 §3.2) */}
                  {diagnosis.safety_warnings.length > 0 && (
                    <div className="rounded-xl border border-rose-500/45 bg-rose-950/35 p-3">
                      <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-rose-300 uppercase">
                        <AlertTriangle className="h-4 w-4" />
                        Travas Críticas de Segurança Operacional
                      </div>
                      <ul className="space-y-1.5 text-xs leading-relaxed text-rose-100">
                        {diagnosis.safety_warnings.map((warn, i) => (
                          <li key={i}>{warn}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Recommended Actions */}
                  <div>
                    <h4 className="mb-1.5 text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
                      Ações Operacionais Recomendadas
                    </h4>
                    <ol className="list-decimal space-y-1.5 pl-4 text-xs leading-relaxed text-slate-200">
                      {diagnosis.recommended_actions.map((act, i) => (
                        <li key={i}>{act}</li>
                      ))}
                    </ol>
                  </div>

                  {/* Clickable SOP Citations */}
                  <div>
                    <h4 className="mb-1.5 text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
                      Citações Auditadas (clique para abrir o SOP)
                    </h4>
                    <div className="flex flex-wrap gap-2">
                      {diagnosis.citations.map((cit) => (
                        <button
                          key={`${cit.doc_id}-${cit.section}`}
                          type="button"
                          onClick={() => handleOpenCitation(cit.doc_id, cit.section)}
                          className="rounded-lg border border-teal-500/35 bg-teal-950/50 px-2.5 py-1 text-xs font-mono font-semibold text-teal-200 transition hover:border-teal-400 hover:bg-teal-900/50"
                        >
                          [{cit.doc_id} {cit.section}]
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="rounded-lg border border-dashed border-[#1e3a52] bg-[#09141e] p-4 text-xs leading-relaxed text-slate-400">
                  O Copiloto é acionado automaticamente assim que o Gate{" "}
                  <strong className="text-slate-200">ISA-18.2</strong> confirma 3 de 5
                  janelas anômalas (evitando chamadas desnecessárias ao LLM), ou a qualquer
                  momento clicando em{" "}
                  <strong className="text-cyan-300">Consultar Copiloto</strong>.
                </div>
              )}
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
