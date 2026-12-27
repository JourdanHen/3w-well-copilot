"""Camada 4A — API FastAPI de Sala de Controle (REST + SSE `1 Hz` + WebSocket).

Integra de ponta a ponta as Camadas 1, 2 e 3:
- `GET  /api/health`        : status operacional do detector, base 3W, RAG e modo do Agente.
- `GET  /api/metrics`       : relatório de benchmark M2 (`models/metrics_report.json`).
- `GET  /api/scenarios`     : catálogo curado de poços/cenários reais (MVP `0, 1, 2, 3, 8` + *Open-World*).
- `GET  /api/sops/{doc_id}` : conteúdo integral e cláusulas `§N.M` de um SOP para inspeção clicável na UI.
- `POST /api/diagnose`      : acionamento sob demanda do `WellDiagnosticCopilot` sobre um `DetectionResult`.
- `GET  /api/stream`        : streaming causal via Server-Sent Events (`1x / 10x / 60x`, pré-evento ou completo).
- `WS   /api/ws/replay`     : streaming bidirecional WebSocket com `pause`, `resume`, `set_speed` e `diagnose`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from well_copilot.agent import DEFAULT_SOPS_DIR, HybridSOPIndex, WellDiagnosticCopilot
from well_copilot.detection import (
    CausalFeatureExtractor,
    DetectionPipeline,
    ISA182AlarmGate,
    TreeSHAPExplainer,
    WellAnomalyClassifier,
)
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.replay import (
    InstanceMetadata,
    LoadedInstance,
    ReplayStreamer,
    load_instance,
    scan_instances,
)
from well_copilot.replay.stream import TelemetryWindow
from well_copilot.schemas import CopilotDiagnosis, DetectionResult

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "3w_v2"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_detector_mvp.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics_report.json"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


def _safe_float(val: Any, scale: float = 1.0) -> float | None:
    if val is None:
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f * scale, 4)


def _extract_telemetry_point(df: pd.DataFrame, row_pos: int = -1) -> dict[str, Any]:
    """Converte uma linha do DataFrame `1 Hz` para unidades de engenharia legíveis na UI (`MPa`, `°C`, `%`)."""
    row = df.iloc[row_pos]
    ts = pd.Timestamp(df.index[row_pos]).isoformat()

    t_mon = _safe_float(row.get("T-MON-CKP"))
    t_jus = _safe_float(row.get("T-JUS-CKP"))
    t_ckp = t_mon if t_mon is not None else t_jus

    p_pdg = _safe_float(row.get("P-PDG"), scale=1e-6)
    if p_pdg == 0.0:
        p_pdg = None  # Canal PDG desligado/morto (ex.: WELL-00001 / WELL-00002)

    return {
        "timestamp": ts,
        "p_pdg_mpa": p_pdg,
        "p_tpt_mpa": _safe_float(row.get("P-TPT"), scale=1e-6),
        "p_mon_ckp_mpa": _safe_float(row.get("P-MON-CKP"), scale=1e-6),
        "t_tpt_c": _safe_float(row.get("T-TPT")),
        "t_ckp_c": t_ckp,
        "aber_ckp_pct": _safe_float(row.get("ABER-CKP")),
        "qgl_m3s": _safe_float(row.get("QGL")),
        "estado_dhsv": _safe_float(row.get("ESTADO-DHSV")),
    }


def _compute_smart_start_index(
    inst: LoadedInstance,
    window_seconds: int,
    lead_in_seconds: int = 450,
) -> int:
    """Localiza o ponto causal `~lead_in_seconds` antes do início do transiente/falha para demos ágeis."""
    if inst.meta.event_class == 0:
        return 0
    non_normal = np.where((inst.base_class.to_numpy(dtype="float64", na_value=0.0) > 0) | inst.is_transient.to_numpy())[0]
    if len(non_normal) == 0:
        return 0
    onset_row = int(non_normal[0])
    # Mantém margem de janelas normais antes do início do evento
    return max(0, onset_row - window_seconds - lead_in_seconds)


def _prime_anchor_from_origin(extractor: CausalFeatureExtractor, inst: LoadedInstance, window_seconds: int) -> None:
    """Inicializa a âncora saudável (`t_0..t_0+180s`) do extrator antes de um seek causal."""
    if len(inst.telemetry) >= min(30, window_seconds):
        origin_win = inst.telemetry.iloc[: min(window_seconds, len(inst.telemetry))]
        _ = extractor.extract_window(origin_win)


@dataclass
class ControlRoomState:
    registry: EventsRegistry
    rag_index: HybridSOPIndex
    copilot: WellDiagnosticCopilot
    classifier: WellAnomalyClassifier
    scenarios: dict[str, tuple[InstanceMetadata, dict[str, Any]]]


def _train_fallback_sample_classifier(reg: EventsRegistry) -> WellAnomalyClassifier:
    """Fallback leve caso `models/lgbm_detector_mvp.joblib` não exista (ex.: clone limpo em CI)."""
    from well_copilot.detection import extract_episode_features

    metas = scan_instances(SAMPLES_DIR, registry=reg, active_only=True)
    xs, ys = [], []
    for m in metas:
        inst = load_instance(m, registry=reg)
        ep = extract_episode_features(inst, registry=reg, window_seconds=reg.window_seconds, step_seconds=60, max_windows=30)
        valid = ep.y_base >= 0
        if np.any(valid):
            xs.append(ep.X[valid])
            ys.append(ep.y_base[valid])
    clf = WellAnomalyClassifier(model_type="lightgbm", random_state=42, model_params={"n_estimators": 40})
    clf.fit(np.vstack(xs), np.concatenate(ys))
    return clf


def _discover_scenarios(reg: EventsRegistry) -> dict[str, tuple[InstanceMetadata, dict[str, Any]]]:
    """Monta lista curada de cenários reais (priorizando `data/samples/` + extras reais de `data/raw/3w_v2/`)."""
    catalog: dict[str, tuple[InstanceMetadata, dict[str, Any]]] = {}

    sample_metas = scan_instances(SAMPLES_DIR, registry=reg, active_only=True)
    for m in sample_metas:
        spec = reg.events[m.event_class]
        sid = f"sample-c{m.event_class}-{m.well_id.lower()}"
        catalog[sid] = (
            m,
            {
                "scenario_id": sid,
                "instance_id": m.instance_id,
                "well_id": m.well_id,
                "event_class": m.event_class,
                "event_key": spec.key,
                "event_name_pt": spec.name_pt,
                "severity": spec.default_severity,
                "source": m.source,
                "is_open_world_demo": False,
                "badge": f"Classe {m.event_class} · {m.well_id}",
            },
        )

    # Adiciona 1 cenário real fora do MVP (Classe 6 — Restrição Rápida no PCK) para demonstrar o Open-World Guard ao vivo
    ow_candidate = RAW_DATA_DIR / "6" / "WELL-00002_20140325160304.parquet"
    if ow_candidate.exists():
        spec6 = reg.events[6]
        m_ow = InstanceMetadata(
            instance_id="6/WELL-00002_20140325160304.parquet",
            path=ow_candidate.resolve(),
            event_class=6,
            source="real",
            well_id="WELL-00002",
        )
        sid_ow = "openworld-c6-well-00002"
        catalog[sid_ow] = (
            m_ow,
            {
                "scenario_id": sid_ow,
                "instance_id": m_ow.instance_id,
                "well_id": m_ow.well_id,
                "event_class": 6,
                "event_key": spec6.key,
                "event_name_pt": f"{spec6.name_pt} (Teste Open-World)",
                "severity": "HIGH",
                "source": "real",
                "is_open_world_demo": True,
                "badge": "Open-World (Classe 6 fora do MVP) · WELL-00002",
            },
        )

    return catalog


def build_control_room_state() -> ControlRoomState:
    reg = load_registry()
    rag_index = HybridSOPIndex(sops_dir=DEFAULT_SOPS_DIR)
    copilot = WellDiagnosticCopilot(rag_index=rag_index, registry=reg, mode="auto")
    clf = WellAnomalyClassifier.load(MODEL_PATH) if MODEL_PATH.exists() else _train_fallback_sample_classifier(reg)
    scenarios = _discover_scenarios(reg)
    return ControlRoomState(
        registry=reg,
        rag_index=rag_index,
        copilot=copilot,
        classifier=clf,
        scenarios=scenarios,
    )


def _slice_instance_for_replay(
    inst: LoadedInstance,
    window_seconds: int,
    start_near_event: bool,
    max_duration_seconds: int = 7200,
) -> tuple[LoadedInstance, int]:
    start_idx = _compute_smart_start_index(inst, window_seconds=window_seconds) if start_near_event else 0
    end_idx = min(len(inst.telemetry), start_idx + max_duration_seconds)
    if start_idx == 0 and end_idx == len(inst.telemetry):
        return inst, 0
    sliced = LoadedInstance(
        meta=inst.meta,
        telemetry=inst.telemetry.iloc[start_idx:end_idx],
        raw_class=inst.raw_class.iloc[start_idx:end_idx],
        base_class=inst.base_class.iloc[start_idx:end_idx],
        is_transient=inst.is_transient.iloc[start_idx:end_idx],
        state=inst.state.iloc[start_idx:end_idx] if inst.state is not None else None,
    )
    return sliced, start_idx


def _build_tick_payload(
    win: TelemetryWindow,
    det: DetectionResult,
    is_alarm_active: bool,
    gate_reason: str,
    diagnosis: CopilotDiagnosis | None,
    total_windows: int,
) -> dict[str, Any]:
    return {
        "window_index": win.window_index,
        "total_windows": total_windows,
        "instance_id": win.instance_id,
        "well_id": win.well_id,
        "elapsed_sim_seconds": win.elapsed_sim_seconds,
        "ground_truth": {
            "raw_label": win.current_raw_label,
            "base_class": win.current_base_class,
            "is_transient": win.is_transient,
        },
        "telemetry_point": _extract_telemetry_point(win.telemetry, -1),
        "detection": det.model_dump(mode="json"),
        "alarm_state": {
            "is_alarm_active": is_alarm_active,
            "alarm_confirmed": det.alarm_confirmed,
            "reason": gate_reason,
        },
        "diagnosis": diagnosis.model_dump(mode="json") if diagnosis is not None else None,
    }


def create_app(state: ControlRoomState | None = None) -> FastAPI:
    app_state = state or build_control_room_state()

    app = FastAPI(
        title="3W Well Copilot — Control Room API",
        version="1.0.0",
        description="Streaming 1 Hz anomaly detection (LightGBM + TreeSHAP + ISA-18.2) & Hybrid RAG Copilot.",
    )
    app.state.copilot_state = app_state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        st: ControlRoomState = app.state.copilot_state
        return {
            "status": "ok",
            "dataset_version": st.registry.dataset_version,
            "full_dataset_available": RAW_DATA_DIR.exists(),
            "trained_model_artifact": MODEL_PATH.exists(),
            "active_classes": sorted(st.registry.active_events.keys()),
            "n_sop_chunks": len(st.rag_index.chunks),
            "n_scenarios": len(st.scenarios),
            "agent_backend": st.copilot._resolve_backend(),
        }

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        if not METRICS_PATH.exists():
            return {"milestone": "M2", "available": False}
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    @app.get("/api/scenarios")
    def list_scenarios() -> dict[str, Any]:
        st: ControlRoomState = app.state.copilot_state
        return {
            "scenarios": [info for _, info in st.scenarios.values()],
            "window_seconds": st.registry.window_seconds,
            "default_step_seconds": st.registry.step_seconds,
        }

    @app.get("/api/sops")
    def list_sops() -> dict[str, Any]:
        st: ControlRoomState = app.state.copilot_state
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for ch in st.rag_index.chunks:
            by_doc.setdefault(ch.doc_id, []).append(
                {
                    "section": ch.section,
                    "section_title": ch.section_title,
                    "event_class": ch.event_class,
                    "excerpt": ch.excerpt,
                    "primary_tags": list(ch.primary_tags),
                }
            )
        return {"sops": by_doc}

    @app.get("/api/sops/{doc_id}")
    def get_sop_detail(doc_id: str) -> dict[str, Any]:
        st: ControlRoomState = app.state.copilot_state
        doc_norm = doc_id.strip().upper()
        chunks = [c for c in st.rag_index.chunks if c.doc_id.upper() == doc_norm]
        if not chunks:
            raise HTTPException(status_code=404, detail=f"SOP {doc_id!r} não encontrado.")
        src_path = st.rag_index.sops_dir / chunks[0].source_file
        raw_md = src_path.read_text(encoding="utf-8") if src_path.exists() else ""
        return {
            "doc_id": chunks[0].doc_id,
            "event_class": chunks[0].event_class,
            "event_key": chunks[0].event_key,
            "domain": chunks[0].domain,
            "source_file": chunks[0].source_file,
            "raw_markdown": raw_md,
            "clauses": [
                {
                    "section": c.section,
                    "section_title": c.section_title,
                    "excerpt": c.excerpt,
                    "primary_tags": list(c.primary_tags),
                }
                for c in chunks
            ],
        }

    @app.post("/api/diagnose")
    def manual_diagnose(detection: DetectionResult) -> dict[str, Any]:
        st: ControlRoomState = app.state.copilot_state
        diag = st.copilot.diagnose(detection)
        return diag.model_dump(mode="json")

    @app.get("/api/stream")
    async def stream_scenario_sse(
        scenario_id: str = Query(..., description="ID retornado por /api/scenarios"),
        speed: float = Query(10.0, ge=0.5, le=240.0),
        step_seconds: int = Query(15, ge=5, le=600),
        start_near_event: bool = Query(True),
        max_windows: int = Query(160, ge=5, le=1000),
    ) -> StreamingResponse:
        st: ControlRoomState = app.state.copilot_state
        if scenario_id not in st.scenarios:
            raise HTTPException(status_code=404, detail=f"Cenário {scenario_id!r} não encontrado.")

        meta, sc_info = st.scenarios[scenario_id]
        full_inst = load_instance(meta, registry=st.registry)
        sliced_inst, start_offset = _slice_instance_for_replay(
            full_inst,
            window_seconds=st.registry.window_seconds,
            start_near_event=start_near_event,
            max_duration_seconds=max(3600, max_windows * step_seconds + st.registry.window_seconds),
        )

        # Limiar de entropia ajustado quando o cenário selecionado é explicitamente o demo Open-World
        ow_entropy = 0.80 if sc_info.get("is_open_world_demo") else None
        gate = ISA182AlarmGate(registry=st.registry, open_world_max_entropy=ow_entropy)
        pipeline = DetectionPipeline(
            classifier=st.classifier,
            registry=st.registry,
            alarm_gate=gate,
            explainer=TreeSHAPExplainer(st.classifier),
        )
        if start_offset > 0:
            _prime_anchor_from_origin(pipeline.extractor, full_inst, st.registry.window_seconds)

        streamer = ReplayStreamer(
            window_seconds=st.registry.window_seconds,
            step_seconds=step_seconds,
            speed_multiplier=None,  # intervalo controlado abaixo para resposta imediata ao cliente
        )
        positions = streamer._window_positions(len(sliced_inst.telemetry))
        total_win = min(len(positions), max_windows)
        sleep_sec = max(0.04, min(1.5, float(step_seconds) / (float(speed) * 15.0)))

        async def _event_gen() -> AsyncIterator[str]:
            # Envia histórico inicial da 1ª janela (180s downsample a cada 10s) para popular os gráficos de imediato
            for idx, win in enumerate(streamer.iter_windows(sliced_inst)):
                if idx >= max_windows:
                    break
                if idx == 0:
                    seed_points = [
                        _extract_telemetry_point(win.telemetry, pos)
                        for pos in range(0, len(win.telemetry) - 1, 10)
                    ]
                    yield f"event: init\ndata: {json.dumps({'scenario': sc_info, 'seed_points': seed_points, 'total_windows': total_win})}\n\n"

                feat_vec = pipeline.extractor.extract_window(win.telemetry)
                health = pipeline.alarm_gate and None  # avaliado abaixo de forma unificada
                from well_copilot.detection.health import evaluate_sensor_health

                health = evaluate_sensor_health(win.telemetry, registry=st.registry)
                pred = pipeline.classifier.predict_window(feat_vec)
                win_end_dt = win.window_end.to_pydatetime()
                decision = pipeline.alarm_gate.evaluate(pred, window_end=win_end_dt)

                drivers = []
                if (
                    decision.alarm_confirmed
                    or decision.is_alarm_active
                    or decision.is_open_world_unknown
                    or pred.predicted_class != 0
                    or idx == 0
                ):
                    exp_cls = (
                        decision.effective_class
                        if decision.effective_class in pipeline.classifier.class_codes
                        else pred.predicted_class
                    )
                    drivers = pipeline.explainer.explain_window(feat_vec, win.telemetry, exp_cls, top_k=5)

                det = DetectionResult(
                    well_id=win.well_id,
                    window_start=win.window_start.to_pydatetime(),
                    window_end=win_end_dt,
                    predicted_class=decision.effective_class if decision.is_open_world_unknown else pred.predicted_class,
                    event_key=(
                        decision.event_key
                        if decision.is_open_world_unknown
                        else st.registry.events[pred.predicted_class].key
                    ),
                    confidence=round(pred.confidence, 6),
                    entropy=round(pred.entropy, 6),
                    is_open_world_unknown=decision.is_open_world_unknown,
                    alarm_confirmed=decision.alarm_confirmed,
                    sensor_integrity=health,
                    top_drivers=drivers,
                )

                diag = st.copilot.diagnose(det) if st.copilot.should_invoke(det) else None
                payload = _build_tick_payload(
                    win=win,
                    det=det,
                    is_alarm_active=decision.is_alarm_active,
                    gate_reason=decision.reason,
                    diagnosis=diag,
                    total_windows=total_win,
                )
                yield f"event: tick\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                await asyncio.sleep(sleep_sec)

            yield 'event: complete\ndata: {"status": "finished"}\n\n'

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/api/ws/replay")
    async def websocket_replay(ws: WebSocket) -> None:
        await ws.accept()
        st: ControlRoomState = app.state.copilot_state
        params = ws.query_params
        scenario_id = params.get("scenario_id") or next(iter(st.scenarios.keys()))
        if scenario_id not in st.scenarios:
            await ws.send_json({"type": "error", "detail": f"Cenário {scenario_id!r} inválido."})
            await ws.close()
            return

        speed = float(params.get("speed", "10.0"))
        step_seconds = int(params.get("step_seconds", "15"))
        start_near_event = params.get("start_near_event", "true").lower() != "false"
        paused = False

        meta, sc_info = st.scenarios[scenario_id]
        full_inst = load_instance(meta, registry=st.registry)
        sliced_inst, start_offset = _slice_instance_for_replay(
            full_inst,
            window_seconds=st.registry.window_seconds,
            start_near_event=start_near_event,
        )
        ow_entropy = 0.80 if sc_info.get("is_open_world_demo") else None
        gate = ISA182AlarmGate(registry=st.registry, open_world_max_entropy=ow_entropy)
        pipeline = DetectionPipeline(classifier=st.classifier, registry=st.registry, alarm_gate=gate)
        if start_offset > 0:
            _prime_anchor_from_origin(pipeline.extractor, full_inst, st.registry.window_seconds)

        streamer = ReplayStreamer(window_seconds=st.registry.window_seconds, step_seconds=step_seconds)
        total_win = len(streamer._window_positions(len(sliced_inst.telemetry)))

        try:
            for win in streamer.iter_windows(sliced_inst):
                # Drena comandos não-bloqueantes enviados pela UI (pause/resume/speed)
                while True:
                    try:
                        cmd = await asyncio.wait_for(ws.receive_json(), timeout=0.005 if not paused else 0.25)
                        action = cmd.get("action")
                        if action == "pause":
                            paused = True
                        elif action == "resume":
                            paused = False
                        elif action == "set_speed":
                            speed = max(0.5, min(240.0, float(cmd.get("speed", speed))))
                        elif action == "stop":
                            await ws.close()
                            return
                    except TimeoutError:
                        if not paused:
                            break

                det = pipeline.process_window(win)
                diag = st.copilot.diagnose(det) if st.copilot.should_invoke(det) else None
                await ws.send_json(
                    {
                        "type": "tick",
                        **_build_tick_payload(
                            win=win,
                            det=det,
                            is_alarm_active=pipeline.alarm_gate._active_class != 0,
                            gate_reason="ws_stream",
                            diagnosis=diag,
                            total_windows=total_win,
                        ),
                    }
                )
                await asyncio.sleep(max(0.03, min(1.5, float(step_seconds) / (speed * 15.0))))

            await ws.send_json({"type": "complete"})
        except WebSocketDisconnect:
            return

    if FRONTEND_DIST_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")

    return app


app = create_app()
