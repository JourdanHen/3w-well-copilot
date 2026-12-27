"""Camada 1A — Carregador e scanner de metadados do Petrobras 3W Dataset v2.0.0 (.parquet).

Separa estritamente as 27 variáveis físicas/válvulas das colunas de rótulo (`class`, `state`),
evitando vazamento de `state` como feature e colisões de nomes (`SIMULATED_00001.parquet`) entre classes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from well_copilot.registry import EventsRegistry, load_registry

SourceType = Literal["real", "simulated", "drawn"]


@dataclass(frozen=True)
class InstanceMetadata:
    """Metadados canônicos de um arquivo `.parquet` do 3W Dataset v2.0.0."""

    instance_id: str          # Ex.: "8/WELL-00029_20201020231724.parquet" ou "2/SIMULATED_00001.parquet"
    path: Path
    event_class: int          # Diretório da classe (0..9)
    source: SourceType        # "real" | "simulated" | "drawn"
    well_id: str              # Ex.: "WELL-00029" (real) ou "SIMULATED:2:00001" (sintético isolado)
    capture_timestamp: str | None = None


@dataclass
class LoadedInstance:
    """Série temporal multivariada carregada com telemetria e rótulos desacoplados."""

    meta: InstanceMetadata
    telemetry: pd.DataFrame   # Índice DatetimeIndex (1 Hz) e exatamente as 27 colunas de telemetria
    raw_class: pd.Series      # Int64 nullable (0..9 ou 101..109 ou <NA>)
    base_class: pd.Series     # Int64 nullable normalizado (108 -> 8)
    is_transient: pd.Series   # bool (True onde raw_class >= transient_offset)
    state: pd.Series | None   # Int64 nullable (status operacional do poço na v2.0.0, fora das features)


def parse_instance_metadata(file_path: Path | str, dataset_root: Path | str | None = None) -> InstanceMetadata:
    path = Path(file_path).resolve()
    try:
        event_class = int(path.parent.name)
    except ValueError as exc:
        raise ValueError(f"Diretório pai '{path.parent.name}' não é um código de classe inteiro (0..9): {path}") from exc

    if dataset_root is not None:
        instance_id = path.relative_to(Path(dataset_root).resolve()).as_posix()
    else:
        instance_id = f"{event_class}/{path.name}"

    stem = path.stem
    if stem.startswith("WELL-"):
        source: SourceType = "real"
        parts = stem.split("_", maxsplit=1)
        well_id = parts[0]
        capture_ts = parts[1] if len(parts) > 1 else None
    elif stem.startswith("SIMULATED_"):
        source = "simulated"
        seq = stem.removeprefix("SIMULATED_")
        well_id = f"SIMULATED:{event_class}:{seq}"
        capture_ts = None
    elif stem.startswith("DRAWN_"):
        source = "drawn"
        seq = stem.removeprefix("DRAWN_")
        well_id = f"DRAWN:{event_class}:{seq}"
        capture_ts = None
    else:
        raise ValueError(f"Prefixo de origem desconhecido no arquivo 3W: {path.name}")

    return InstanceMetadata(
        instance_id=instance_id,
        path=path,
        event_class=event_class,
        source=source,
        well_id=well_id,
        capture_timestamp=capture_ts,
    )


def scan_instances(
    dataset_dir: Path | str | None = None,
    registry: EventsRegistry | None = None,
    active_only: bool = True,
    sources: Sequence[SourceType] | None = None,
) -> list[InstanceMetadata]:
    """Varre os diretórios de classes do 3W sem carregar os dados Parquet em RAM."""
    reg = registry or load_registry()
    root = Path(dataset_dir) if dataset_dir is not None else (Path(__file__).resolve().parents[3] / reg.dataset_path)
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Diretório do dataset não encontrado: {root}")

    target_classes = sorted(reg.active_events.keys() if active_only else reg.events.keys())
    allowed_sources = set(sources) if sources is not None else None

    instances: list[InstanceMetadata] = []
    for cls_code in target_classes:
        cls_dir = root / str(cls_code)
        if not cls_dir.is_dir():
            continue
        for pq_path in sorted(cls_dir.glob("*.parquet")):
            meta = parse_instance_metadata(pq_path, dataset_root=root)
            if allowed_sources is None or meta.source in allowed_sources:
                instances.append(meta)
    return instances


def load_instance(
    meta_or_path: InstanceMetadata | Path | str,
    registry: EventsRegistry | None = None,
    dataset_root: Path | str | None = None,
) -> LoadedInstance:
    """Carrega um arquivo `.parquet` garantindo ordem temporal monotônica e schema fixo de 27 sensores."""
    reg = registry or load_registry()
    meta = (
        meta_or_path
        if isinstance(meta_or_path, InstanceMetadata)
        else parse_instance_metadata(meta_or_path, dataset_root=dataset_root)
    )

    df = pd.read_parquet(meta.path, engine="pyarrow")
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        df.index = pd.to_datetime(df.index)

    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    telemetry_cols = reg.continuous_sensors + reg.discrete_valve_states
    telemetry = df.reindex(columns=telemetry_cols).astype("float64")

    if "class" in df.columns:
        raw_class = df["class"].astype("Int64")
    else:
        raw_class = pd.Series(pd.array([np.nan] * len(df), dtype="Int64"), index=df.index, name="class")

    offset = reg.transient_offset
    is_transient = (raw_class.notna() & (raw_class >= offset)).astype(bool)
    base_vals = raw_class.where(~is_transient, raw_class - offset).astype("Int64")
    base_vals.name = "base_class"

    state = df["state"].astype("Int64") if "state" in df.columns else None

    return LoadedInstance(
        meta=meta,
        telemetry=telemetry,
        raw_class=raw_class,
        base_class=base_vals,
        is_transient=is_transient,
        state=state,
    )
