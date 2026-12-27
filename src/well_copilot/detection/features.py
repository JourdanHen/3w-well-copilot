"""Camada 2A (Engenharia de Atributos) — Extração Causal Multiescala e Anti-Shortcut.

Projetada sobre três descobertas empíricas do 3W Dataset v2.0.0:
1. Prevenção de *Shortcut Learning* Sim-to-Real: arquivos `SIMULATED_*` não populam `P-ANULAR`,
   `T-PDG` nem `ESTADO-*`; usar presença/ausência bruta desses canais vicia árvores a separar
   "simulação vs. poço real" em vez da física da falha.
2. Unificação termodinâmica de superfície (`T-CKP`): poços reais de Hidrato (Classe 8) registram
   temperatura do choke em `T-MON-CKP`, enquanto simulações OLGA registram em `T-JUS-CKP`.
3. Invariância de poço e multiescala causal: combina desvios relativos à âncora causal inicial
   do poço (`t_0..t_0+180s`), derivadas e energia *wavelet* (`db2`) na janela de `180 s`,
   gradientes diferenciais físicos (`P-PDG - P-TPT` e `P-TPT - P-MON-CKP`) e memória causal
   de `15 min` e `30 min` para capturar desde fechamento rápido de DHSV até ciclos de Golfada Severa.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pywt

from well_copilot.detection.health import sanitize_physical_bounds
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.replay.loader import LoadedInstance
from well_copilot.replay.stream import ReplayStreamer

# Canais físicos base invariantes entre poços reais e simulações OLGA + diferenciais físicos
BASE_PHYSICAL_CHANNELS: tuple[str, ...] = (
    "P-PDG",
    "P-TPT",
    "T-TPT",
    "P-MON-CKP",
    "T-CKP",        # T-MON-CKP com fallback causal para T-JUS-CKP
    "P-JUS-CKP",
    "P-JUS-CKGL",
    "QGL",
    "DP-WELLBORE",  # P-PDG - P-TPT (coluna hidrostática + perda na DHSV)
    "DP-FLOWLINE",  # P-TPT - P-MON-CKP (perda de carga na linha submarina -> Hidrato)
)

# Pisos físicos de ruído para evitar explosão numérica em denominadores de canais estáveis
CHANNEL_NOISE_FLOOR: dict[str, float] = {
    "P-PDG": 2.0e4,        # 0.2 bar
    "P-TPT": 2.0e4,
    "P-MON-CKP": 2.0e4,
    "P-JUS-CKP": 2.0e4,
    "P-JUS-CKGL": 2.0e4,
    "DP-WELLBORE": 2.0e4,
    "DP-FLOWLINE": 2.0e4,
    "T-TPT": 0.25,         # 0.25 °C
    "T-CKP": 0.25,
    "QGL": 1.0e-3,         # 0.001 m³/s
}

CHANNEL_SCALE_FLOOR: dict[str, float] = {
    "P-PDG": 1.0e5,
    "P-TPT": 1.0e5,
    "P-MON-CKP": 1.0e5,
    "P-JUS-CKP": 1.0e5,
    "P-JUS-CKGL": 1.0e5,
    "DP-WELLBORE": 1.0e5,
    "DP-FLOWLINE": 1.0e5,
    "T-TPT": 5.0,
    "T-CKP": 5.0,
    "QGL": 1.0e-2,
}

PER_CHANNEL_METRICS: tuple[str, ...] = (
    "rel_anchor",
    "z_anchor",
    "rel_delta_win",
    "rel_slope_win",
    "cv_win",
    "rel_iqr_win",
    "rel_p2p_win",
    "osc_zero_cross",
    "wav_high_ratio",
    "wav_low_ratio",
    "rel_delta_15m",
    "rel_p2p_30m",
    "slope_flips_30m",
)

FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"{ch}__{m}" for ch in BASE_PHYSICAL_CHANNELS for m in PER_CHANNEL_METRICS]
    + ["ESTADO-DHSV__delta_anchor"]
)


def resolve_sensor_tag_for_channel(channel: str, telemetry: pd.DataFrame) -> str:
    """Mapeia canais compostos de volta para uma das 27 tags oficiais do `dataset.ini`."""
    if channel == "T-CKP":
        if "T-MON-CKP" in telemetry.columns and telemetry["T-MON-CKP"].notna().any():
            return "T-MON-CKP"
        return "T-JUS-CKP"
    if channel == "DP-WELLBORE":
        return "P-PDG"
    if channel == "DP-FLOWLINE":
        return "P-TPT"
    return channel


def _build_channel_matrix(clean_df: pd.DataFrame) -> dict[str, np.ndarray]:
    def _col(name: str) -> np.ndarray:
        if name in clean_df.columns:
            return clean_df[name].to_numpy(dtype=np.float64, copy=False)
        return np.full(len(clean_df), np.nan, dtype=np.float64)

    p_pdg = _col("P-PDG")
    p_tpt = _col("P-TPT")
    t_tpt = _col("T-TPT")
    p_mon_ckp = _col("P-MON-CKP")
    t_mon_ckp = _col("T-MON-CKP")
    t_jus_ckp = _col("T-JUS-CKP")
    t_ckp = np.where(~np.isnan(t_mon_ckp), t_mon_ckp, t_jus_ckp)

    return {
        "P-PDG": p_pdg,
        "P-TPT": p_tpt,
        "T-TPT": t_tpt,
        "P-MON-CKP": p_mon_ckp,
        "T-CKP": t_ckp,
        "P-JUS-CKP": _col("P-JUS-CKP"),
        "P-JUS-CKGL": _col("P-JUS-CKGL"),
        "QGL": _col("QGL"),
        "DP-WELLBORE": p_pdg - p_tpt,
        "DP-FLOWLINE": p_tpt - p_mon_ckp,
    }


def _wavelet_energy_ratios(vals: np.ndarray) -> tuple[float, float]:
    """Calcula fração de energia wavelet (`db2`, 3 níveis) de alta vs. baixa frequência."""
    if len(vals) < 16:
        return 0.0, 0.0
    centered = vals - float(np.mean(vals))
    total_energy = float(np.dot(centered, centered))
    if total_energy <= 1e-12:
        return 0.0, 0.0
    coeffs = pywt.wavedec(centered, wavelet="db2", level=3, mode="symmetric")
    # coeffs = [cA3, cD3, cD2, cD1]
    e_high = float(np.dot(coeffs[-1], coeffs[-1]) + np.dot(coeffs[-2], coeffs[-2]))
    e_low_detail = float(np.dot(coeffs[1], coeffs[1]))
    denom = float(sum(np.dot(c, c) for c in coeffs)) + 1e-12
    return float(np.clip(e_high / denom, 0.0, 1.0)), float(np.clip(e_low_detail / denom, 0.0, 1.0))


@dataclass
class _ChannelHistory:
    anchor_mean: float | None = None
    anchor_std: float | None = None
    recent_means: deque[tuple[float, float]] | None = None  # (elapsed_sec, win_mean)


class CausalFeatureExtractor:
    """Extrator online causal (mantém apenas âncora inicial e histórico curto do episódio)."""

    def __init__(self, registry: EventsRegistry | None = None) -> None:
        self.registry = registry or load_registry()
        self._history: dict[str, _ChannelHistory] = {}
        self._dhsv_anchor: float | None = None
        self._origin_ts: pd.Timestamp | None = None
        self.reset()

    def reset(self) -> None:
        self._history = {
            ch: _ChannelHistory(recent_means=deque(maxlen=256))
            for ch in BASE_PHYSICAL_CHANNELS
        }
        self._dhsv_anchor = None
        self._origin_ts = None

    def advance_history_only(
        self,
        channels: dict[str, np.ndarray],
        dhsv_arr: np.ndarray | None,
        elapsed_s: float,
    ) -> None:
        """Atualiza apenas âncora e histórico causal de médias (O(1)) em passos intermediários não amostrados."""
        for ch in BASE_PHYSICAL_CHANNELS:
            raw_arr = channels[ch]
            valid_mask = ~np.isnan(raw_arr)
            if int(np.sum(valid_mask)) < 4:
                continue
            vals = raw_arr[valid_mask]
            mean_w = float(np.mean(vals))
            hist = self._history[ch]
            assert hist.recent_means is not None
            if hist.anchor_mean is None:
                hist.anchor_mean = mean_w
                hist.anchor_std = float(np.std(vals))
            hist.recent_means.append((elapsed_s, mean_w))

        if self._dhsv_anchor is None and dhsv_arr is not None:
            valid_dhsv = dhsv_arr[~np.isnan(dhsv_arr)]
            if len(valid_dhsv) > 0:
                self._dhsv_anchor = float(valid_dhsv[-1])

    def extract_from_arrays(
        self,
        channels: dict[str, np.ndarray],
        dhsv_arr: np.ndarray | None,
        elapsed_s: float,
    ) -> np.ndarray:
        """Núcleo NumPy puro O(N) compartilhado entre modo streaming online e batch por episódio."""
        feats = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float64)
        offset = 0

        for ch in BASE_PHYSICAL_CHANNELS:
            raw_arr = channels[ch]
            valid_mask = ~np.isnan(raw_arr)
            n_valid = int(np.sum(valid_mask))
            hist = self._history[ch]
            assert hist.recent_means is not None

            if n_valid < 4:
                offset += len(PER_CHANNEL_METRICS)
                continue

            if n_valid < len(raw_arr):
                idx = np.arange(len(raw_arr), dtype=np.float64)
                vals = np.interp(idx, idx[valid_mask], raw_arr[valid_mask])
            else:
                vals = raw_arr

            mean_w = float(np.mean(vals))
            std_w = float(np.std(vals))
            # Canal morto/desligado (ex.: P-PDG == 0.0 constante em WELL-00001/WELL-00002):
            # preserva NaN nativo para roteamento de árvores em vez de falso 0.0 ("normal").
            if std_w == 0.0 and mean_w == 0.0:
                offset += len(PER_CHANNEL_METRICS)
                continue
            if hist.anchor_mean is None:
                hist.anchor_mean = mean_w
                hist.anchor_std = std_w

            anc_mean = hist.anchor_mean
            anc_std = max(hist.anchor_std or 0.0, CHANNEL_NOISE_FLOOR[ch])
            denom_anchor = max(abs(anc_mean), CHANNEL_SCALE_FLOOR[ch])
            denom_local = max(abs(mean_w), CHANNEL_SCALE_FLOOR[ch])

            rel_anchor = float(np.clip((mean_w - anc_mean) / denom_anchor, -25.0, 25.0))
            z_anchor = float(np.clip((mean_w - anc_mean) / anc_std, -50.0, 50.0))

            edge = max(3, min(30, len(vals) // 6))
            delta_win = float(np.mean(vals[-edge:]) - np.mean(vals[:edge]))
            rel_delta_win = float(np.clip(delta_win / denom_anchor, -15.0, 15.0))

            n = len(vals)
            t_centered = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
            denom_t = float(np.dot(t_centered, t_centered)) + 1e-12
            slope_per_sec = float(np.dot(t_centered, vals - mean_w) / denom_t)
            rel_slope_win = float(np.clip((slope_per_sec * n) / denom_anchor, -15.0, 15.0))

            cv_win = float(np.clip(std_w / denom_local, 0.0, 10.0))
            q25, q75 = np.percentile(vals, [25.0, 75.0])
            rel_iqr_win = float(np.clip(float(q75 - q25) / denom_local, 0.0, 15.0))
            rel_p2p_win = float(np.clip(float(np.max(vals) - np.min(vals)) / denom_local, 0.0, 20.0))

            centered = vals - mean_w
            if std_w > CHANNEL_NOISE_FLOOR[ch] * 0.1:
                signs = np.sign(centered)
                osc_zc = float(np.sum(signs[1:] * signs[:-1] < 0)) / max(1, n - 1)
            else:
                osc_zc = 0.0

            wav_high, wav_low = _wavelet_energy_ratios(vals)

            hist.recent_means.append((elapsed_s, mean_w))
            pts_15m = [m for ts, m in hist.recent_means if elapsed_s - ts <= 900.0]
            pts_30m = [m for ts, m in hist.recent_means if elapsed_s - ts <= 1800.0]

            rel_delta_15m = (
                float(np.clip((mean_w - pts_15m[0]) / denom_anchor, -25.0, 25.0))
                if len(pts_15m) >= 2
                else rel_delta_win
            )
            if len(pts_30m) >= 3:
                arr_30 = np.asarray(pts_30m, dtype=np.float64)
                rel_p2p_30m = float(np.clip(float(np.max(arr_30) - np.min(arr_30)) / denom_local, 0.0, 25.0))
                diffs = np.diff(arr_30)
                deadband = CHANNEL_NOISE_FLOOR[ch] * 0.25
                active_diffs = diffs[np.abs(diffs) > deadband]
                if len(active_diffs) >= 2:
                    flips = float(np.sum(active_diffs[1:] * active_diffs[:-1] < 0)) / (len(active_diffs) - 1)
                else:
                    flips = 0.0
            else:
                rel_p2p_30m = rel_p2p_win
                flips = 0.0

            feats[offset : offset + 13] = (
                rel_anchor,
                z_anchor,
                rel_delta_win,
                rel_slope_win,
                cv_win,
                rel_iqr_win,
                rel_p2p_win,
                osc_zc,
                wav_high,
                wav_low,
                rel_delta_15m,
                rel_p2p_30m,
                flips,
            )
            offset += 13

        dhsv_delta = 0.0
        if dhsv_arr is not None:
            valid_dhsv = dhsv_arr[~np.isnan(dhsv_arr)]
            if len(valid_dhsv) > 0:
                curr_dhsv = float(valid_dhsv[-1])
                if self._dhsv_anchor is None:
                    self._dhsv_anchor = curr_dhsv
                dhsv_delta = float(curr_dhsv - self._dhsv_anchor)
        feats[offset] = dhsv_delta

        return feats

    def extract_window(self, telemetry: pd.DataFrame) -> np.ndarray:
        """Extrai vetor `float64` de `len(FEATURE_NAMES)` estritamente causal (`<= window_end`)."""
        clean = sanitize_physical_bounds(telemetry, registry=self.registry)
        channels = _build_channel_matrix(clean)
        win_end = pd.Timestamp(clean.index[-1])
        if self._origin_ts is None:
            self._origin_ts = pd.Timestamp(clean.index[0])
        elapsed_s = float((win_end - self._origin_ts).total_seconds())
        dhsv_arr = (
            clean["ESTADO-DHSV"].to_numpy(dtype=np.float64, copy=False)
            if "ESTADO-DHSV" in clean.columns
            else None
        )
        return self.extract_from_arrays(channels, dhsv_arr, elapsed_s)


@dataclass
class EpisodeFeatureTable:
    instance_id: str
    well_id: str
    source: str
    event_class: int
    X: np.ndarray                 # shape (n_windows, n_features)
    y_base: np.ndarray            # int64 (-1 se sem rótulo)
    y_raw: np.ndarray             # int64 (-1 se sem rótulo)
    is_transient: np.ndarray      # bool
    window_ends_sec: np.ndarray   # float64 (elapsed seconds)


def extract_episode_features(
    instance: LoadedInstance,
    registry: EventsRegistry | None = None,
    window_seconds: int = 180,
    step_seconds: int = 30,
    max_windows: int | None = None,
) -> EpisodeFeatureTable:
    """Extrai todas as janelas causais sanitizando o DataFrame uma única vez por episódio (50x mais rápido)."""
    reg = registry or load_registry()
    n_rows = len(instance.telemetry)
    streamer = ReplayStreamer(window_seconds=window_seconds, step_seconds=step_seconds, speed_multiplier=None)
    positions = streamer._window_positions(n_rows)

    if not positions:
        empty_x = np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        return EpisodeFeatureTable(
            instance_id=instance.meta.instance_id,
            well_id=instance.meta.well_id,
            source=instance.meta.source,
            event_class=instance.meta.event_class,
            X=empty_x,
            y_base=np.empty(0, dtype=np.int64),
            y_raw=np.empty(0, dtype=np.int64),
            is_transient=np.empty(0, dtype=bool),
            window_ends_sec=np.empty(0, dtype=np.float64),
        )

    clean = sanitize_physical_bounds(instance.telemetry, registry=reg)
    full_channels = _build_channel_matrix(clean)
    dhsv_full = (
        clean["ESTADO-DHSV"].to_numpy(dtype=np.float64, copy=False)
        if "ESTADO-DHSV" in clean.columns
        else None
    )

    ts_ns = clean.index.asi8
    origin_ns = int(ts_ns[0])
    raw_np = instance.raw_class.to_numpy(dtype="float64", na_value=np.nan)
    base_np = instance.base_class.to_numpy(dtype="float64", na_value=np.nan)
    trans_np = instance.is_transient.to_numpy(dtype=bool)

    if max_windows is not None and len(positions) > max_windows:
        indices = np.linspace(0, len(positions) - 1, num=max_windows, dtype=int)
        selected_set = {int(i) for i in indices}
    else:
        selected_set = None

    extractor = CausalFeatureExtractor(registry=reg)
    rows_x: list[np.ndarray] = []
    rows_base: list[int] = []
    rows_raw: list[int] = []
    rows_trans: list[bool] = []
    rows_t: list[float] = []

    for idx, (s_pos, e_pos) in enumerate(positions):
        elapsed_s = float(ts_ns[e_pos - 1] - origin_ns) / 1e9
        ch_slices = {ch: arr[s_pos:e_pos] for ch, arr in full_channels.items()}
        dhsv_slice = dhsv_full[s_pos:e_pos] if dhsv_full is not None else None

        if selected_set is not None and idx not in selected_set:
            extractor.advance_history_only(ch_slices, dhsv_slice, elapsed_s)
            continue

        feat_vec = extractor.extract_from_arrays(ch_slices, dhsv_slice, elapsed_s)

        r_slice = raw_np[s_pos:e_pos]
        valid_r = np.where(~np.isnan(r_slice))[0]
        if len(valid_r) > 0:
            last_v = int(valid_r[-1])
            raw_lbl = int(r_slice[last_v])
            base_lbl = int(base_np[s_pos + last_v])
            tr_flag = bool(trans_np[s_pos + last_v])
        else:
            raw_lbl = -1
            base_lbl = -1
            tr_flag = False

        rows_x.append(feat_vec)
        rows_base.append(base_lbl)
        rows_raw.append(raw_lbl)
        rows_trans.append(tr_flag)
        rows_t.append(elapsed_s)

    return EpisodeFeatureTable(
        instance_id=instance.meta.instance_id,
        well_id=instance.meta.well_id,
        source=instance.meta.source,
        event_class=instance.meta.event_class,
        X=np.vstack(rows_x),
        y_base=np.asarray(rows_base, dtype=np.int64),
        y_raw=np.asarray(rows_raw, dtype=np.int64),
        is_transient=np.asarray(rows_trans, dtype=bool),
        window_ends_sec=np.asarray(rows_t, dtype=np.float64),
    )
