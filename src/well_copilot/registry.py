"""Carregador declarativo do catálogo de classes e sensores (`configs/events_registry.yaml`).

Garante que a expansão do MVP (4 falhas) para todas as 10 classes (0..9) do 3W Dataset v2.0.0
ocorra apenas por configuração + adição de SOP, sem alterar código-fonte.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "configs" / "events_registry.yaml"


class EventSpec(BaseModel):
    code: int
    key: str
    name_en: str
    name_pt: str
    enabled: bool = False
    mvp_phase: int = 1
    has_transient: bool = False
    transient_code: int | None = None
    domain: str
    default_severity: str
    primary_sensors: list[str] = Field(default_factory=list)
    physical_signature: str
    sop_file: str | None = None


class EventsRegistry(BaseModel):
    dataset_version: str
    dataset_path: str
    sampling_rate_hz: float
    transient_offset: int
    window_seconds: int
    step_seconds: int
    continuous_sensors: list[str]
    discrete_valve_states: list[str]
    alarm_gate: dict[str, Any]
    events: dict[int, EventSpec]

    @property
    def active_events(self) -> dict[int, EventSpec]:
        """Retorna apenas as classes habilitadas para a fase atual (MVP ou Full 3W)."""
        return {code: spec for code, spec in self.events.items() if spec.enabled}

    def normalize_label(self, raw_label: int) -> tuple[int, bool]:
        """Converte rótulos transientes (ex.: 108 -> (8, True)) usando `transient_offset`."""
        if raw_label >= self.transient_offset:
            return raw_label - self.transient_offset, True
        return raw_label, False


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> EventsRegistry:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    ds = raw["dataset"]
    tel = raw["telemetry"]
    events = {
        int(code): EventSpec(code=int(code), **spec)
        for code, spec in raw["events"].items()
    }
    return EventsRegistry(
        dataset_version=ds["version"],
        dataset_path=ds["path"],
        sampling_rate_hz=float(ds["sampling_rate_hz"]),
        transient_offset=int(ds["transient_offset"]),
        window_seconds=int(ds["window_seconds"]),
        step_seconds=int(ds["step_seconds"]),
        continuous_sensors=list(tel["continuous_sensors"]),
        discrete_valve_states=list(tel["discrete_valve_states"]),
        alarm_gate=dict(raw["alarm_gate"]),
        events=events,
    )
