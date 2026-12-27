"""Camada 2B — Máquina de Estados de Alarme ISA-18.2, Guarda Open-World e Pipeline Integrado.

Rationaliza disparos da Camada 2A antes de acionar o Agente LLM (Camada 3):
- Confirmação *k-de-n* (`3` em `5` janelas consecutivas) eliminando *alarm chattering* de ruído isolado.
- Histerese de retorno ao normal (exige estabilidade sustentada em Classe `0` para limpar alarme ativo).
- *Cooldown* temporal (`60 s`) garantindo no máximo 1 disparo de agente por janela de contenção.
- Guarda *Open-World* por entropia probabilística (`H >= open_world_max_entropy`) para sinalizar
  anomalias fora do catálogo MVP (ex.: Classes `4, 5, 6, 7, 9` quando `enabled: false`).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime

from well_copilot.detection.classifier import WellAnomalyClassifier, WindowPrediction
from well_copilot.detection.explainer import TreeSHAPExplainer
from well_copilot.detection.features import CausalFeatureExtractor
from well_copilot.detection.health import evaluate_sensor_health
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.replay.stream import TelemetryWindow
from well_copilot.schemas import DetectionResult, FeatureContribution

OPEN_WORLD_CLASS_CODE = -1
OPEN_WORLD_EVENT_KEY = "OPEN_WORLD_UNKNOWN"


@dataclass(frozen=True)
class AlarmGateDecision:
    """Decisão auditável emitida pela máquina de estados ISA-18.2 a cada janela."""

    alarm_confirmed: bool
    is_alarm_active: bool
    is_open_world_unknown: bool
    effective_class: int
    event_key: str
    reason: str


class ISA182AlarmGate:
    """Máquina de estados racionalizada (ISA-18.2) por poço com Guarda Open-World."""

    def __init__(
        self,
        registry: EventsRegistry | None = None,
        confirm_k: int | None = None,
        confirm_n: int | None = None,
        min_confidence: float | None = None,
        open_world_max_entropy: float | None = None,
        cooldown_seconds: float | None = None,
        clear_k: int | None = None,
    ) -> None:
        self.registry = registry or load_registry()
        cfg = self.registry.alarm_gate
        k_cfg, n_cfg = cfg.get("confirm_k_of_n", [3, 5])

        self.confirm_k = int(confirm_k if confirm_k is not None else k_cfg)
        self.confirm_n = int(confirm_n if confirm_n is not None else n_cfg)
        self.clear_k = int(clear_k if clear_k is not None else self.confirm_k)
        self.min_confidence = float(min_confidence if min_confidence is not None else cfg.get("min_confidence", 0.70))
        self.open_world_max_entropy = float(
            open_world_max_entropy
            if open_world_max_entropy is not None
            else cfg.get("open_world_max_entropy", 1.35)
        )
        self.cooldown_seconds = float(
            cooldown_seconds if cooldown_seconds is not None else cfg.get("cooldown_seconds", 60.0)
        )

        if not (1 <= self.confirm_k <= self.confirm_n):
            raise ValueError(f"confirm_k_of_n inválido: ({self.confirm_k}, {self.confirm_n})")

        self._votes: deque[int | None] = deque(maxlen=self.confirm_n)
        self._active_class: int = 0
        self._last_trigger_ts: datetime | None = None
        self._last_triggered_class: int | None = None

    def reset(self) -> None:
        self._votes.clear()
        self._active_class = 0
        self._last_trigger_ts = None
        self._last_triggered_class = None

    def _event_key_for(self, code: int) -> str:
        if code == OPEN_WORLD_CLASS_CODE:
            return OPEN_WORLD_EVENT_KEY
        spec = self.registry.events.get(code)
        return spec.key if spec is not None else f"CLASS_{code}"

    def _classify_vote(self, prediction: WindowPrediction) -> tuple[int | None, bool]:
        """Traduz a distribuição de probabilidade em voto discreto (`0`, `1..9`, `-1` ou `None`)."""
        p_normal = float(prediction.probabilities.get(0, 0.0))

        # Guarda Open-World: alta entropia sem dominância da operação normal
        if prediction.entropy >= self.open_world_max_entropy and p_normal < self.min_confidence:
            return OPEN_WORLD_CLASS_CODE, True

        if prediction.predicted_class == 0:
            if prediction.confidence >= self.min_confidence:
                return 0, False
            return None, False

        # Classe anômala catalogada com confiança suficiente
        if prediction.confidence >= self.min_confidence:
            return int(prediction.predicted_class), False

        # Desvio da operação normal, mas sem confiança suficiente em nenhuma classe do MVP
        if p_normal < (1.0 - self.min_confidence) and prediction.entropy >= 0.85 * self.open_world_max_entropy:
            return OPEN_WORLD_CLASS_CODE, True

        return None, False

    def evaluate(self, prediction: WindowPrediction, window_end: datetime) -> AlarmGateDecision:
        """Processa uma predição causal de janela e atualiza a máquina de estados ISA-18.2."""
        vote, window_is_open_world = self._classify_vote(prediction)
        self._votes.append(vote)

        counts = Counter(v for v in self._votes if v is not None)

        # 1. Verifica confirmação k-de-n para anomalias (catalogadas ou Open-World)
        anomaly_candidates = [
            (cls_code, cnt)
            for cls_code, cnt in counts.items()
            if cls_code != 0 and cnt >= self.confirm_k
        ]
        if anomaly_candidates:
            # Desempata pela maior contagem e, em seguida, pelo voto mais recente
            anomaly_candidates.sort(key=lambda item: (item[1], item[0] == vote), reverse=True)
            winner_class = anomaly_candidates[0][0]
            self._active_class = winner_class
            is_ow = winner_class == OPEN_WORLD_CLASS_CODE or window_is_open_world

            in_cooldown = (
                self._last_trigger_ts is not None
                and self._last_triggered_class == winner_class
                and (window_end - self._last_trigger_ts).total_seconds() < self.cooldown_seconds
            )
            if in_cooldown:
                return AlarmGateDecision(
                    alarm_confirmed=False,
                    is_alarm_active=True,
                    is_open_world_unknown=is_ow,
                    effective_class=winner_class,
                    event_key=self._event_key_for(winner_class),
                    reason="suppressed_cooldown",
                )

            self._last_trigger_ts = window_end
            self._last_triggered_class = winner_class
            return AlarmGateDecision(
                alarm_confirmed=True,
                is_alarm_active=True,
                is_open_world_unknown=is_ow,
                effective_class=winner_class,
                event_key=self._event_key_for(winner_class),
                reason="open_world_confirmed" if winner_class == OPEN_WORLD_CLASS_CODE else "confirmed_k_of_n",
            )

        # 2. Histerese: se há alarme ativo, só retorna ao normal com clear_k janelas normais
        if self._active_class != 0:
            if counts.get(0, 0) >= self.clear_k:
                self._active_class = 0
                return AlarmGateDecision(
                    alarm_confirmed=False,
                    is_alarm_active=False,
                    is_open_world_unknown=False,
                    effective_class=0,
                    event_key=self._event_key_for(0),
                    reason="normal_cleared",
                )
            return AlarmGateDecision(
                alarm_confirmed=False,
                is_alarm_active=True,
                is_open_world_unknown=self._active_class == OPEN_WORLD_CLASS_CODE or window_is_open_world,
                effective_class=self._active_class,
                event_key=self._event_key_for(self._active_class),
                reason="hysteresis_active",
            )

        # 3. Sem alarme ativo (normal ou oscilação isolada abaixo de k-de-n)
        if window_is_open_world:
            return AlarmGateDecision(
                alarm_confirmed=False,
                is_alarm_active=False,
                is_open_world_unknown=True,
                effective_class=OPEN_WORLD_CLASS_CODE,
                event_key=OPEN_WORLD_EVENT_KEY,
                reason="open_world_pending_k_of_n",
            )

        return AlarmGateDecision(
            alarm_confirmed=False,
            is_alarm_active=False,
            is_open_world_unknown=False,
            effective_class=int(prediction.predicted_class),
            event_key=self._event_key_for(int(prediction.predicted_class)),
            reason="normal" if prediction.predicted_class == 0 else "below_k_of_n",
        )


class DetectionPipeline:
    """Orquestrador determinístico da Camada 2 (Saúde + Features + ML + TreeSHAP + ISA-18.2)."""

    def __init__(
        self,
        classifier: WellAnomalyClassifier,
        registry: EventsRegistry | None = None,
        alarm_gate: ISA182AlarmGate | None = None,
        explainer: TreeSHAPExplainer | None = None,
        top_k_drivers: int = 5,
        always_explain: bool = False,
    ) -> None:
        self.registry = registry or load_registry()
        self.classifier = classifier
        self.extractor = CausalFeatureExtractor(registry=self.registry)
        self.explainer = explainer or TreeSHAPExplainer(classifier)
        self.alarm_gate = alarm_gate or ISA182AlarmGate(registry=self.registry)
        self.top_k_drivers = top_k_drivers
        self.always_explain = always_explain

    def reset(self) -> None:
        self.extractor.reset()
        self.alarm_gate.reset()

    def process_window(self, window: TelemetryWindow) -> DetectionResult:
        """Executa toda a Camada 2 sobre uma janela causal e devolve o contrato `DetectionResult`."""
        health = evaluate_sensor_health(window.telemetry, registry=self.registry)
        feat_vec = self.extractor.extract_window(window.telemetry)
        pred = self.classifier.predict_window(feat_vec)
        win_end_dt = window.window_end.to_pydatetime() if hasattr(window.window_end, "to_pydatetime") else window.window_end
        win_start_dt = (
            window.window_start.to_pydatetime() if hasattr(window.window_start, "to_pydatetime") else window.window_start
        )
        decision = self.alarm_gate.evaluate(pred, window_end=win_end_dt)

        drivers: list[FeatureContribution] = []
        should_explain = (
            self.always_explain
            or decision.alarm_confirmed
            or decision.is_alarm_active
            or decision.is_open_world_unknown
            or pred.predicted_class != 0
        )
        if should_explain:
            explain_class = (
                decision.effective_class
                if decision.effective_class in self.classifier.class_codes
                else pred.predicted_class
            )
            drivers = self.explainer.explain_window(
                feature_vector=feat_vec,
                telemetry_window=window.telemetry,
                predicted_class=explain_class,
                top_k=self.top_k_drivers,
            )

        return DetectionResult(
            well_id=window.well_id,
            window_start=win_start_dt,
            window_end=win_end_dt,
            predicted_class=decision.effective_class if decision.is_open_world_unknown else pred.predicted_class,
            event_key=decision.event_key if decision.is_open_world_unknown else self._event_key(pred.predicted_class),
            confidence=round(pred.confidence, 6),
            entropy=round(pred.entropy, 6),
            is_open_world_unknown=decision.is_open_world_unknown,
            alarm_confirmed=decision.alarm_confirmed,
            sensor_integrity=health,
            top_drivers=drivers,
        )

    def _event_key(self, class_code: int) -> str:
        spec = self.registry.events.get(class_code)
        return spec.key if spec is not None else f"CLASS_{class_code}"
