"""Camada 2A (Saúde de Instrumentação) — Validação e Limpeza Valve-Aware (SOP-00).

Garante que estados discretos de válvulas (`ESTADO-*` em {0.0, 0.5, 1.0}) NUNCA gerem
falso-positivo de sensor travado (*frozen sensor*), restringindo testes de variância nula
e perda parcial de sinal (`NaN > 30%`) às 18 variáveis físicas contínuas.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.schemas import SensorIntegrityStatus

CORE_CONTINUOUS_SENSORS: tuple[str, ...] = ("P-PDG", "P-TPT", "T-TPT", "P-MON-CKP")


def sanitize_physical_bounds(
    telemetry: pd.DataFrame,
    registry: EventsRegistry | None = None,
) -> pd.DataFrame:
    """Mascara ruídos fisicamente impossíveis nos canais contínuos preservando `ESTADO-*` (vetorizado em NumPy)."""
    reg = registry or load_registry()
    cols = list(telemetry.columns)
    col_idx = {c: i for i, c in enumerate(cols)}
    mat = telemetry.to_numpy(dtype=np.float64, copy=True)

    for col in reg.continuous_sensors:
        idx = col_idx.get(col)
        if idx is None:
            continue
        arr = mat[:, idx]
        if col.startswith(("P-", "PT-")):
            bad = (arr < 0.0) | (arr > 2.5e9)
        elif col.startswith("T-"):
            bad = (arr < -50.0) | (arr > 250.0)
        elif col.startswith("Q"):
            bad = (arr < -1.0) | (arr > 100.0)
        elif col.startswith("ABER-"):
            bad = (arr < -5.0) | (arr > 105.0)
        else:
            continue
        arr[bad] = np.nan

    return pd.DataFrame(mat, index=telemetry.index, columns=cols)


def evaluate_sensor_health(
    telemetry: pd.DataFrame,
    registry: EventsRegistry | None = None,
    frozen_window_seconds: int = 60,
    max_missing_ratio: float = 0.30,
    monitored_sensors: Sequence[str] | None = None,
) -> SensorIntegrityStatus:
    """Avalia integridade da janela aplicando regra *valve-aware* (SOP-00 §2 e §3) em < 0.5 ms."""
    reg = registry or load_registry()
    valve_set = set(reg.discrete_valve_states)
    candidates = (
        [c for c in monitored_sensors if c not in valve_set]
        if monitored_sensors is not None
        else list(reg.continuous_sensors)
    )
    explicit_monitor = monitored_sensors is not None

    n_rows = len(telemetry)
    if n_rows == 0:
        return SensorIntegrityStatus(
            frozen_continuous_sensors=[],
            high_missing_sensors=list(candidates),
            is_telemetry_reliable=False,
            notes="Janela vazia recebida na triagem de instrumentação.",
        )

    frozen: list[str] = []
    high_missing: list[str] = []

    check_len = min(n_rows, max(2, int(frozen_window_seconds)))
    min_valid = max(2, int(check_len * (1.0 - max_missing_ratio)))
    col_idx = {c: i for i, c in enumerate(telemetry.columns)}
    mat = telemetry.to_numpy(dtype=np.float64, copy=False)
    nan_ratios: dict[str, float] = {}

    for col in candidates:
        idx = col_idx.get(col)
        if idx is None:
            if explicit_monitor:
                high_missing.append(col)
            continue

        arr = mat[:, idx]
        nan_mask = np.isnan(arr)
        nan_ratio = float(np.sum(nan_mask)) / n_rows
        nan_ratios[col] = nan_ratio

        if (explicit_monitor and nan_ratio > max_missing_ratio) or (
            not explicit_monitor and (max_missing_ratio < nan_ratio < 1.0)
        ):
            high_missing.append(col)

        tail = arr[-check_len:]
        valid_tail = tail[~np.isnan(tail)]
        if len(valid_tail) >= min_valid and float(np.max(valid_tail) - np.min(valid_tail)) == 0.0:
            frozen.append(col)

    frozen_set = set(frozen)
    active_core = [
        c
        for c in CORE_CONTINUOUS_SENSORS
        if c in col_idx
        and nan_ratios.get(c, float(np.mean(np.isnan(mat[:, col_idx[c]])))) <= max_missing_ratio
        and c not in frozen_set
    ]
    reliable = len(active_core) >= 2 and len(high_missing) <= 2

    notes_parts: list[str] = []
    if frozen:
        notes_parts.append(f"Sensores contínuos congelados (>= {check_len}s): {', '.join(frozen)}.")
    if high_missing:
        notes_parts.append(
            f"Canais com perda elevada de leitura (> {int(max_missing_ratio * 100)}% NaN): {', '.join(high_missing)}."
        )
    if not notes_parts:
        notes_parts.append("Telemetria contínua íntegra; estados de válvulas preservados (valve-aware).")

    return SensorIntegrityStatus(
        frozen_continuous_sensors=frozen,
        high_missing_sensors=high_missing,
        is_telemetry_reliable=reliable,
        notes=" ".join(notes_parts),
    )
