"""Camada 2 — Limpeza Valve-Aware, Extração Multiescala, LightGBM/XGBoost/RF, TreeSHAP e ISA-18.2."""

from well_copilot.detection.alarm_gate import (
    OPEN_WORLD_CLASS_CODE,
    OPEN_WORLD_EVENT_KEY,
    AlarmGateDecision,
    DetectionPipeline,
    ISA182AlarmGate,
)
from well_copilot.detection.classifier import (
    ModelBackend,
    WellAnomalyClassifier,
    WindowPrediction,
    evaluate_episodes,
)
from well_copilot.detection.explainer import TreeSHAPExplainer
from well_copilot.detection.features import (
    BASE_PHYSICAL_CHANNELS,
    FEATURE_NAMES,
    CausalFeatureExtractor,
    EpisodeFeatureTable,
    extract_episode_features,
    resolve_sensor_tag_for_channel,
)
from well_copilot.detection.health import (
    CORE_CONTINUOUS_SENSORS,
    evaluate_sensor_health,
    sanitize_physical_bounds,
)

__all__ = [
    "BASE_PHYSICAL_CHANNELS",
    "CORE_CONTINUOUS_SENSORS",
    "FEATURE_NAMES",
    "OPEN_WORLD_CLASS_CODE",
    "OPEN_WORLD_EVENT_KEY",
    "AlarmGateDecision",
    "CausalFeatureExtractor",
    "DetectionPipeline",
    "EpisodeFeatureTable",
    "ISA182AlarmGate",
    "ModelBackend",
    "TreeSHAPExplainer",
    "WellAnomalyClassifier",
    "WindowPrediction",
    "evaluate_episodes",
    "evaluate_sensor_health",
    "extract_episode_features",
    "resolve_sensor_tag_for_channel",
    "sanitize_physical_bounds",
]
