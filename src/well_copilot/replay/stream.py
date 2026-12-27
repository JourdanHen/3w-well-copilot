"""Camada 1C — Motor de Replay Causal 1 Hz em Janelas Deslizantes (Zero Look-Ahead).

Emite janelas estritamente causais `[t_end - window + 1s .. t_end]` sobre instâncias
do 3W Dataset v2.0.0, suportando modo síncrono (batch/treino/pytest) e assíncrono
com controle de velocidade (`1x..60x` e `pause_event`) para a API FastAPI / Sala de Controle.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

import pandas as pd

from well_copilot.replay.loader import LoadedInstance


@dataclass(frozen=True)
class TelemetryWindow:
    """Janela deslizante causal emitida pelo simulador de telemetria."""

    window_index: int
    instance_id: str
    well_id: str
    source: str
    event_class: int
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    telemetry: pd.DataFrame          # Estritamente `index <= window_end` (27 colunas)
    current_raw_label: int | None    # Rótulo da amostra mais recente da janela
    current_base_class: int | None   # Classe base normalizada (ex.: 108 -> 8)
    is_transient: bool
    elapsed_sim_seconds: float


class ReplayStreamer:
    """Gerador de janelas deslizantes causais sobre séries temporais a `1 Hz`."""

    def __init__(
        self,
        window_seconds: int = 180,
        step_seconds: int = 15,
        speed_multiplier: float | None = None,
    ) -> None:
        if window_seconds <= 0 or step_seconds <= 0:
            raise ValueError("window_seconds e step_seconds devem ser positivos.")
        self.window_seconds = int(window_seconds)
        self.step_seconds = int(step_seconds)
        self.speed_multiplier = speed_multiplier

    def _build_window(self, instance: LoadedInstance, win_idx: int, start_pos: int, end_pos: int) -> TelemetryWindow:
        # Fatia por posição `[start_pos : end_pos]` exclusiva em `end_pos` -> última linha é `end_pos - 1`
        tel_slice = instance.telemetry.iloc[start_pos:end_pos]
        raw_slice = instance.raw_class.iloc[start_pos:end_pos]
        base_slice = instance.base_class.iloc[start_pos:end_pos]
        trans_slice = instance.is_transient.iloc[start_pos:end_pos]

        win_start = pd.Timestamp(tel_slice.index[0])
        win_end = pd.Timestamp(tel_slice.index[-1])
        origin_ts = pd.Timestamp(instance.telemetry.index[0])

        last_raw = raw_slice.iloc[-1]
        if pd.isna(last_raw):
            valid_raw = raw_slice.dropna()
            raw_val = int(valid_raw.iloc[-1]) if len(valid_raw) > 0 else None
        else:
            raw_val = int(last_raw)

        last_base = base_slice.iloc[-1]
        if pd.isna(last_base):
            valid_base = base_slice.dropna()
            base_val = int(valid_base.iloc[-1]) if len(valid_base) > 0 else None
        else:
            base_val = int(last_base)

        if pd.isna(last_raw):
            valid_idx = raw_slice.last_valid_index()
            trans_flag = bool(trans_slice.loc[valid_idx]) if valid_idx is not None else False
        else:
            trans_flag = bool(trans_slice.iloc[-1])

        return TelemetryWindow(
            window_index=win_idx,
            instance_id=instance.meta.instance_id,
            well_id=instance.meta.well_id,
            source=instance.meta.source,
            event_class=instance.meta.event_class,
            window_start=win_start,
            window_end=win_end,
            telemetry=tel_slice,
            current_raw_label=raw_val,
            current_base_class=base_val,
            is_transient=trans_flag,
            elapsed_sim_seconds=float((win_end - origin_ts).total_seconds()),
        )

    def _window_positions(self, n_rows: int) -> list[tuple[int, int]]:
        if n_rows == 0:
            return []
        if n_rows <= self.window_seconds:
            return [(0, n_rows)]
        positions: list[tuple[int, int]] = []
        for end_pos in range(self.window_seconds, n_rows + 1, self.step_seconds):
            positions.append((end_pos - self.window_seconds, end_pos))
        # Garante cobertura do final do arquivo se o último passo não cair exato em n_rows
        if positions[-1][1] < n_rows:
            positions.append((max(0, n_rows - self.window_seconds), n_rows))
        return positions

    def iter_windows(self, instance: LoadedInstance) -> Iterator[TelemetryWindow]:
        """Iterador síncrono causal (respeita `speed_multiplier` apenas se definido `> 0`)."""
        positions = self._window_positions(len(instance.telemetry))
        delay = (
            self.step_seconds / self.speed_multiplier
            if (self.speed_multiplier is not None and self.speed_multiplier > 0)
            else 0.0
        )
        for win_idx, (start_pos, end_pos) in enumerate(positions):
            if win_idx > 0 and delay > 0.0:
                time.sleep(delay)
            yield self._build_window(instance, win_idx, start_pos, end_pos)

    async def aiter_windows(
        self,
        instance: LoadedInstance,
        pause_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TelemetryWindow]:
        """Stream assíncrono causal para FastAPI SSE/WebSocket com suporte a Pause/Resume."""
        positions = self._window_positions(len(instance.telemetry))
        delay = (
            self.step_seconds / self.speed_multiplier
            if (self.speed_multiplier is not None and self.speed_multiplier > 0)
            else 0.0
        )
        for win_idx, (start_pos, end_pos) in enumerate(positions):
            if pause_event is not None:
                await pause_event.wait()
            if win_idx > 0 and delay > 0.0:
                await asyncio.sleep(delay)
            yield self._build_window(instance, win_idx, start_pos, end_pos)
