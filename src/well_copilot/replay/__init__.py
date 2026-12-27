"""Camada 1 — Simulador de Telemetria 1 Hz, Loader 3W v2.0.0 e Split Anti-Leakage."""

from well_copilot.replay.loader import (
    InstanceMetadata,
    LoadedInstance,
    SourceType,
    load_instance,
    parse_instance_metadata,
    scan_instances,
)
from well_copilot.replay.splitter import DatasetSplit, split_instances, validate_no_leakage
from well_copilot.replay.stream import ReplayStreamer, TelemetryWindow

__all__ = [
    "DatasetSplit",
    "InstanceMetadata",
    "LoadedInstance",
    "ReplayStreamer",
    "SourceType",
    "TelemetryWindow",
    "load_instance",
    "parse_instance_metadata",
    "scan_instances",
    "split_instances",
    "validate_no_leakage",
]
