"""Contratos de dados tipados (Pydantic v2) entre as 4 camadas do sistema."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["NORMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


class SensorIntegrityStatus(BaseModel):
    """Resultado da validação valve-aware sobre uma janela deslizante."""

    frozen_continuous_sensors: list[str] = Field(default_factory=list)
    high_missing_sensors: list[str] = Field(default_factory=list)
    is_telemetry_reliable: bool = True
    notes: str = ""


class FeatureContribution(BaseModel):
    """Atribuição local determinística (TreeSHAP) de uma variável/feature."""

    sensor: str
    feature_name: str
    shap_value: float
    current_value: float | None = None
    delta_in_window: float | None = None


class DetectionResult(BaseModel):
    """Saída matemática da Camada 2 (Motor ML + Alarm Gate ISA-18.2)."""

    well_id: str
    window_start: datetime
    window_end: datetime
    predicted_class: int
    event_key: str
    confidence: float = Field(ge=0.0, le=1.0)
    entropy: float = Field(ge=0.0)
    is_open_world_unknown: bool = False
    alarm_confirmed: bool = False
    sensor_integrity: SensorIntegrityStatus
    top_drivers: list[FeatureContribution] = Field(default_factory=list)


class SOPCitation(BaseModel):
    """Citação rastreável recuperada via Hybrid RAG."""

    doc_id: str
    section: str
    excerpt: str


class CopilotDiagnosis(BaseModel):
    """Laudo operacional estruturado entregue pela Camada 3 (Agente + RAG) à UI."""

    well_id: str
    timestamp: datetime
    event_class: int | None
    event_name_pt: str
    severity: SeverityLevel
    instrumentation_valid: bool
    summary: str
    supporting_variables: list[str]
    recommended_actions: list[str]
    safety_warnings: list[str] = Field(default_factory=list)
    citations: list[SOPCitation] = Field(default_factory=list)
