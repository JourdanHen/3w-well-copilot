"""Testes automatizados do Marco M2: Saúde Valve-Aware, Features Causais, Classificadores e TreeSHAP."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from well_copilot.detection import (
    FEATURE_NAMES,
    CausalFeatureExtractor,
    TreeSHAPExplainer,
    WellAnomalyClassifier,
    evaluate_sensor_health,
    extract_episode_features,
    sanitize_physical_bounds,
)
from well_copilot.registry import load_registry
from well_copilot.replay import load_instance, scan_instances

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
METRICS_REPORT_PATH = PROJECT_ROOT / "models" / "metrics_report.json"


def _make_synthetic_window(n_rows: int = 180) -> pd.DataFrame:
    reg = load_registry()
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01 00:00:00", periods=n_rows, freq="1s")
    cols = reg.continuous_sensors + reg.discrete_valve_states
    data: dict[str, np.ndarray] = {}

    for c in reg.continuous_sensors:
        base = 2.0e7 if c.startswith(("P-", "PT-")) else (80.0 if c.startswith("T-") else 10.0)
        data[c] = base + rng.normal(0.0, max(0.05, base * 1e-4), size=n_rows)

    # Todas as 9 válvulas discretas ESTADO-* permanecem legitimamente constantes em 1.0!
    for v in reg.discrete_valve_states:
        data[v] = np.ones(n_rows, dtype=np.float64)

    return pd.DataFrame(data, index=idx, columns=cols)


def test_valve_aware_health_never_flags_constant_discrete_valves_as_frozen() -> None:
    reg = load_registry()
    df = _make_synthetic_window(180)

    status = evaluate_sensor_health(df, registry=reg, frozen_window_seconds=60)
    assert status.frozen_continuous_sensors == []
    assert status.high_missing_sensors == []
    assert status.is_telemetry_reliable is True
    for valve_col in reg.discrete_valve_states:
        assert valve_col not in status.frozen_continuous_sensors


def test_valve_aware_health_detects_real_frozen_continuous_sensor_and_high_nan() -> None:
    reg = load_registry()
    df = _make_synthetic_window(180)

    # Simula travamento de P-TPT nos últimos 75 segundos e perda de 50% de P-MON-CKP
    df.iloc[-75:, df.columns.get_loc("P-TPT")] = 1.45e7
    df.iloc[:90, df.columns.get_loc("P-MON-CKP")] = np.nan

    status = evaluate_sensor_health(df, registry=reg, frozen_window_seconds=60, max_missing_ratio=0.30)
    assert "P-TPT" in status.frozen_continuous_sensors
    assert "P-MON-CKP" in status.high_missing_sensors
    assert "ESTADO-DHSV" not in status.frozen_continuous_sensors


def test_sanitize_physical_bounds_masks_impossible_spikes_preserving_valves() -> None:
    reg = load_registry()
    df = _make_synthetic_window(30)
    df.iloc[5, df.columns.get_loc("P-PDG")] = -9999.0
    df.iloc[6, df.columns.get_loc("T-TPT")] = -350.0

    clean = sanitize_physical_bounds(df, registry=reg)
    assert np.isnan(clean["P-PDG"].iloc[5])
    assert np.isnan(clean["T-TPT"].iloc[6])
    assert float(clean["ESTADO-DHSV"].iloc[5]) == 1.0


def test_causal_feature_extractor_and_all_three_classifiers_plus_treeshap_on_samples() -> None:
    reg = load_registry()
    metas = scan_instances(dataset_dir=SAMPLES_DIR, registry=reg, active_only=True)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    sample_inst = None

    for m in metas:
        inst = load_instance(m, registry=reg)
        if m.event_class == 8:
            sample_inst = inst
        ep = extract_episode_features(inst, registry=reg, window_seconds=180, step_seconds=60, max_windows=25)
        valid = ep.y_base >= 0
        xs.append(ep.X[valid])
        ys.append(ep.y_base[valid])

    X = np.vstack(xs)
    y = np.concatenate(ys)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert not np.isinf(X).any()
    assert np.isfinite(X).any()

    assert sample_inst is not None
    win_df = sample_inst.telemetry.iloc[-180:]
    extractor = CausalFeatureExtractor(registry=reg)
    fv = extractor.extract_window(win_df)

    for backend in ("lightgbm", "xgboost", "random_forest"):
        clf = WellAnomalyClassifier(
            model_type=backend,
            random_state=42,
            model_params={"n_estimators": 25},
        )
        clf.fit(X, y)
        pred = clf.predict_window(fv)
        assert pred.predicted_class in {0, 1, 2, 3, 8}
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.entropy >= 0.0

        explainer = TreeSHAPExplainer(clf)
        _ = explainer.explain_window(fv, win_df, pred.predicted_class, top_k=5)  # warm-up
        t0 = time.perf_counter()
        top5 = explainer.explain_window(fv, win_df, pred.predicted_class, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert len(top5) == 5
        max_ms = 15.0 if backend == "lightgbm" else 200.0
        assert elapsed_ms < max_ms
        for item in top5:
            assert item.sensor in set(reg.continuous_sensors + reg.discrete_valve_states)


@pytest.mark.skipif(not METRICS_REPORT_PATH.exists(), reason="Relatório M2 ainda não gerado")
def test_trained_m2_metrics_report_meets_exit_gates() -> None:
    import json

    report = json.loads(METRICS_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["milestone"] == "M2"
    assert report["online_latency_ms"]["predict_only_mean_ms"] < 15.0
    assert report["online_latency_ms"]["predict_plus_treeshap_mean_ms"] < 15.0
    assert set(report["models_comparison"].keys()) == {"lightgbm", "xgboost", "random_forest"}
    lgbm_real = report["models_comparison"]["lightgbm"]["test_real_only"]
    lgbm_mixed = report["models_comparison"]["lightgbm"]["test_mixed"]
    assert lgbm_real["macro_f1"] > 0.60
    assert lgbm_mixed["macro_f1"] > 0.75
