"""Testes automatizados do Marco M3: Gate de Alarme ISA-18.2, Histerese, Cooldown e Open-World Guard."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from well_copilot.detection import (
    OPEN_WORLD_CLASS_CODE,
    OPEN_WORLD_EVENT_KEY,
    DetectionPipeline,
    ISA182AlarmGate,
    WellAnomalyClassifier,
    WindowPrediction,
)
from well_copilot.registry import load_registry
from well_copilot.replay import ReplayStreamer, load_instance, scan_instances
from well_copilot.schemas import DetectionResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_3W_DIR = PROJECT_ROOT / "data" / "raw" / "3w_v2"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
TRAINED_LGBM_PATH = PROJECT_ROOT / "models" / "lgbm_detector_mvp.joblib"


def _make_pred(probs: dict[int, float]) -> WindowPrediction:
    best_cls = max(probs, key=probs.__getitem__)
    conf = float(probs[best_cls])
    vals = np.clip(np.asarray(list(probs.values()), dtype=np.float64), 1e-12, 1.0)
    ent = float(-np.sum(vals * np.log(vals)))
    return WindowPrediction(
        predicted_class=best_cls,
        confidence=conf,
        entropy=ent,
        probabilities=probs,
    )


def test_isolated_spike_never_confirms_alarm() -> None:
    """Exit Gate M3 #1: ruído/oscilação isolada (0 -> 8 -> 0) não confirma alarme."""
    gate = ISA182AlarmGate(registry=load_registry())
    t0 = datetime(2026, 1, 1, 0, 0, 0)

    seq = [
        _make_pred({0: 0.94, 1: 0.01, 2: 0.01, 3: 0.02, 8: 0.02}),
        _make_pred({0: 0.08, 1: 0.02, 2: 0.02, 3: 0.03, 8: 0.85}),  # spike isolado
        _make_pred({0: 0.93, 1: 0.02, 2: 0.01, 3: 0.02, 8: 0.02}),
        _make_pred({0: 0.09, 1: 0.02, 2: 0.02, 3: 0.02, 8: 0.85}),  # 2º spike isolado (< 3/5)
        _make_pred({0: 0.95, 1: 0.01, 2: 0.01, 3: 0.01, 8: 0.02}),
    ]

    decisions = [gate.evaluate(p, t0 + timedelta(seconds=15 * i)) for i, p in enumerate(seq)]
    assert all(not d.alarm_confirmed for d in decisions)
    assert all(not d.is_alarm_active for d in decisions)


def test_sustained_anomaly_confirms_once_within_cooldown_and_uses_hysteresis() -> None:
    """Exit Gate M3 #2: 3 de 5 confirma exatamente 1 disparo no cooldown e aplica histerese no retorno."""
    gate = ISA182AlarmGate(registry=load_registry(), cooldown_seconds=60.0)
    t0 = datetime(2026, 1, 1, 0, 0, 0)

    anom = _make_pred({0: 0.05, 1: 0.02, 2: 0.02, 3: 0.01, 8: 0.90})
    norm = _make_pred({0: 0.95, 1: 0.01, 2: 0.01, 3: 0.01, 8: 0.02})

    # 6 janelas espaçadas de 15s (0..75s):
    # t=0 (1/5), t=15 (2/5), t=30 (3/5 -> CONFIRMA!), t=45 (cooldown), t=60 (cooldown), t=75 (cooldown)
    d0 = gate.evaluate(anom, t0 + timedelta(seconds=0))
    d1 = gate.evaluate(anom, t0 + timedelta(seconds=15))
    d2 = gate.evaluate(anom, t0 + timedelta(seconds=30))  # 3ª detecção -> confirma
    d3 = gate.evaluate(anom, t0 + timedelta(seconds=45))  # 15s desde confirmação -> suprimido
    d4 = gate.evaluate(anom, t0 + timedelta(seconds=60))  # 30s desde confirmação -> suprimido
    d5 = gate.evaluate(anom, t0 + timedelta(seconds=75))  # 45s desde confirmação -> suprimido

    assert [d.alarm_confirmed for d in (d0, d1, d2, d3, d4, d5)] == [False, False, True, False, False, False]
    assert d2.effective_class == 8
    assert d2.event_key == "HYDRATE_IN_PRODUCTION_LINE"
    assert d3.reason == "suppressed_cooldown"
    assert d5.is_alarm_active is True

    # Após 60s da confirmação (t=90s), novo disparo é permitido se a anomalia persistir
    d6 = gate.evaluate(anom, t0 + timedelta(seconds=90))
    assert d6.alarm_confirmed is True

    # Histerese: 1 ou 2 janelas normais NÃO limpam o alarme imediatamente; 3ª janela normal limpa
    c1 = gate.evaluate(norm, t0 + timedelta(seconds=105))
    c2 = gate.evaluate(norm, t0 + timedelta(seconds=120))
    c3 = gate.evaluate(norm, t0 + timedelta(seconds=135))
    assert c1.is_alarm_active is True
    assert c2.is_alarm_active is True
    assert c3.is_alarm_active is False
    assert c3.reason == "normal_cleared"


def test_open_world_guard_flags_high_entropy_unknown_anomaly() -> None:
    """Exit Gate M3 #3: alta entropia probabilística sem classe dominante aciona Open-World."""
    gate = ISA182AlarmGate(registry=load_registry())
    t0 = datetime(2026, 1, 1, 0, 0, 0)

    # Distribuição difusa (H ≈ 1.59 >= 1.35) simulando evento fora do escopo MVP (ex.: Classe 4 ou 6)
    uncertain = _make_pred({0: 0.22, 1: 0.22, 2: 0.20, 3: 0.19, 8: 0.17})
    assert uncertain.entropy >= gate.open_world_max_entropy

    decisions = [gate.evaluate(uncertain, t0 + timedelta(seconds=15 * i)) for i in range(4)]
    assert all(d.is_open_world_unknown for d in decisions)
    assert decisions[0].alarm_confirmed is False
    assert decisions[1].alarm_confirmed is False
    assert decisions[2].alarm_confirmed is True
    assert decisions[2].effective_class == OPEN_WORLD_CLASS_CODE
    assert decisions[2].event_key == OPEN_WORLD_EVENT_KEY
    assert decisions[3].alarm_confirmed is False  # suprimido pelo cooldown


@pytest.mark.skipif(not TRAINED_LGBM_PATH.exists(), reason="Artefato LightGBM M2 ainda não treinado")
def test_detection_pipeline_end_to_end_on_real_sample_emits_valid_detection_result() -> None:
    """Integração completa Camada 1 -> Camada 2A -> Camada 2B emitindo contrato Pydantic DetectionResult."""
    reg = load_registry()
    clf = WellAnomalyClassifier.load(TRAINED_LGBM_PATH)
    pipeline = DetectionPipeline(classifier=clf, registry=reg)

    hydrate_meta = next(
        m for m in scan_instances(SAMPLES_DIR, registry=reg, active_only=True) if m.event_class == 8
    )
    inst = load_instance(hydrate_meta, registry=reg)
    # Episódio real de hidrato dura ~41h; passo de 600s percorre do regime normal até a falha completa
    streamer = ReplayStreamer(window_seconds=reg.window_seconds, step_seconds=600, speed_multiplier=None)

    results: list[DetectionResult] = [pipeline.process_window(win) for win in streamer.iter_windows(inst)]

    assert len(results) > 20
    assert all(isinstance(r, DetectionResult) and r.well_id == inst.meta.well_id for r in results)
    confirmed = [r for r in results if r.alarm_confirmed]
    assert len(confirmed) >= 1
    assert confirmed[0].predicted_class == 8
    assert confirmed[0].event_key == "HYDRATE_IN_PRODUCTION_LINE"
    assert len(confirmed[0].top_drivers) == 5


@pytest.mark.skipif(
    not (TRAINED_LGBM_PATH.exists() and (RAW_3W_DIR / "4").exists()),
    reason="Dataset completo 3W v2.0.0 ou modelo M2 indisponível",
)
def test_open_world_guard_runs_cleanly_on_out_of_scope_class_4_and_6_instances() -> None:
    """Valida injeção de séries reais fora do MVP (Classes 4 e 6) no pipeline com Guarda Open-World."""
    reg = load_registry()
    clf = WellAnomalyClassifier.load(TRAINED_LGBM_PATH)
    # Limiar sensível no teste de estresse para garantir validação do fluxo Open-World em série real fora do MVP
    gate = ISA182AlarmGate(registry=reg, open_world_max_entropy=0.80)
    pipeline = DetectionPipeline(classifier=clf, registry=reg, alarm_gate=gate)

    out_of_scope_files = sorted((RAW_3W_DIR / "6").glob("WELL-*.parquet"))[:4]
    assert len(out_of_scope_files) >= 3

    open_world_hits = 0
    for pq in out_of_scope_files:
        pipeline.reset()
        inst = load_instance(pq, registry=reg, dataset_root=RAW_3W_DIR)
        streamer = ReplayStreamer(window_seconds=reg.window_seconds, step_seconds=600, speed_multiplier=None)
        for win in streamer.iter_windows(inst):
            res = pipeline.process_window(win)
            assert isinstance(res, DetectionResult)
            if res.is_open_world_unknown:
                open_world_hits += 1

    assert open_world_hits > 0
