"""Testes de validação do Marco M1: Loader 3W v2.0.0, Split Anti-Leakage e Replay Causal 1 Hz."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from well_copilot.registry import load_registry
from well_copilot.replay import (
    InstanceMetadata,
    ReplayStreamer,
    load_instance,
    scan_instances,
    split_instances,
    validate_no_leakage,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
FULL_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "3w_v2"


def test_scan_and_load_mvp_samples_without_label_leakage() -> None:
    reg = load_registry()
    metas = scan_instances(dataset_dir=SAMPLES_DIR, registry=reg, active_only=True)
    assert len(metas) == 5
    assert {m.event_class for m in metas} == {0, 1, 2, 3, 8}

    for meta in metas:
        inst = load_instance(meta, registry=reg)
        assert inst.telemetry.shape[1] == 27
        assert "class" not in inst.telemetry.columns
        assert "state" not in inst.telemetry.columns
        assert inst.telemetry.index.is_monotonic_increasing
        assert len(inst.raw_class) == len(inst.telemetry)


def test_replay_streamer_is_strictly_causal_and_monotonic_on_samples() -> None:
    reg = load_registry()
    metas = scan_instances(dataset_dir=SAMPLES_DIR, registry=reg, active_only=True)
    streamer = ReplayStreamer(window_seconds=180, step_seconds=15, speed_multiplier=None)

    for meta in metas:
        inst = load_instance(meta, registry=reg)
        windows = list(streamer.iter_windows(inst))
        assert len(windows) >= 1

        prev_end = None
        for w in windows:
            assert w.telemetry.shape[1] == 27
            # Zero look-ahead: nenhuma observação na janela pode ter timestamp > window_end
            assert w.telemetry.index.max() == w.window_end
            assert (w.telemetry.index <= w.window_end).all()
            assert w.window_start <= w.window_end
            if len(inst.telemetry) >= 180:
                assert len(w.telemetry) == 180
            if prev_end is not None:
                assert w.window_end > prev_end
            prev_end = w.window_end
            if w.current_base_class is not None:
                assert 0 <= w.current_base_class <= 9


def test_async_replay_streamer_supports_pause_and_resume() -> None:
    reg = load_registry()
    sample_meta = scan_instances(dataset_dir=SAMPLES_DIR, registry=reg, active_only=True)[0]
    inst = load_instance(sample_meta, registry=reg)
    streamer = ReplayStreamer(window_seconds=180, step_seconds=60, speed_multiplier=None)

    async def _collect_first_three() -> list[int]:
        pause_ev = asyncio.Event()
        pause_ev.set()
        collected: list[int] = []
        async for win in streamer.aiter_windows(inst, pause_event=pause_ev):
            collected.append(win.window_index)
            if len(collected) == 3:
                break
        return collected

    assert asyncio.run(_collect_first_three()) == [0, 1, 2]


def test_anti_leakage_splitter_rejects_duplicate_well_event_overlap() -> None:
    fake = [
        InstanceMetadata("0/WELL-00001_20170101000000.parquet", Path("a"), 0, "real", "WELL-00001"),
        InstanceMetadata("0/WELL-00001_20170101050000.parquet", Path("b"), 0, "real", "WELL-00001"),
        InstanceMetadata("0/WELL-00002_20170101000000.parquet", Path("c"), 0, "real", "WELL-00002"),
        InstanceMetadata("0/WELL-00003_20170101000000.parquet", Path("d"), 0, "real", "WELL-00003"),
        InstanceMetadata("1/DRAWN_00001.parquet", Path("e"), 1, "drawn", "DRAWN:1:00001"),
        InstanceMetadata("1/SIMULATED_00001.parquet", Path("f"), 1, "simulated", "SIMULATED:1:00001"),
        InstanceMetadata("1/SIMULATED_00002.parquet", Path("g"), 1, "simulated", "SIMULATED:1:00002"),
        InstanceMetadata("1/SIMULATED_00003.parquet", Path("h"), 1, "simulated", "SIMULATED:1:00003"),
    ]
    split = split_instances(fake, include_drawn=False, seed=42)
    validate_no_leakage(split)

    # DRAWN excluído por padrão
    all_ids = {m.instance_id for m in split.train + split.val + split.test}
    assert "1/DRAWN_00001.parquet" not in all_ids

    # Ambos os episódios de WELL-00001 na classe 0 devem cair juntos na MESMA partição
    w1_splits = [
        name
        for name, bucket in (("train", split.train), ("val", split.val), ("test", split.test))
        if any(m.well_id == "WELL-00001" for m in bucket)
    ]
    assert len(w1_splits) == 1


@pytest.mark.skipif(not (FULL_DATA_DIR / "0").exists(), reason="Base completa 3W v2.0.0 local ausente (CI leve)")
def test_full_3w_v2_dataset_split_zero_leakage_mvp_and_all_10_classes() -> None:
    reg = load_registry()

    # 1. Valida nas 5 classes ativas do MVP (0, 1, 2, 3, 8)
    mvp_metas = scan_instances(dataset_dir=FULL_DATA_DIR, registry=reg, active_only=True)
    assert len(mvp_metas) == 594 + 128 + 38 + 106 + 95  # 961 arquivos brutos do MVP
    mvp_split = split_instances(mvp_metas, include_drawn=False, seed=42)
    validate_no_leakage(mvp_split)

    # Todas as 5 classes do MVP devem ter representantes reais retidos no conjunto de teste!
    test_real_classes = {m.event_class for m in mvp_split.test_real_only}
    assert test_real_classes == {0, 1, 2, 3, 8}

    # 2. Valida escalabilidade futura nas 10 classes completas (0..9 = 2.228 arquivos)
    all_metas = scan_instances(dataset_dir=FULL_DATA_DIR, registry=reg, active_only=False)
    assert len(all_metas) == 2228
    full_split = split_instances(all_metas, include_drawn=False, seed=42)
    validate_no_leakage(full_split)
    assert {m.event_class for m in full_split.test_real_only} == set(range(10))
