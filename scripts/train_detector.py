"""Pipeline de Treinamento, Benchmark Sim-to-Real e Auditoria TreeSHAP (Marco M2).

Executa de ponta a ponta sobre o 3W Dataset v2.0.0:
1. Extração paralela causal (`180 s`, passo `30 s`) sobre `train`, `val` e `test` (0 vazamento).
2. Treinamento comparativo de `LightGBM`, `XGBoost` e `RandomForest` (baseline Marins et al.).
3. Avaliação separada em **100% Poços Reais Inéditos (`test_real_only`)** e **Teste Misto (`test_mixed`)**,
   incluindo `Macro-F1`, `Lead Time` no período transiente (`+100`) e métricas `SoftED`.
4. Medição de latência online por janela (`< 15 ms`) e auditoria física `TreeSHAP` por classe.
5. Exportação de `models/lgbm_detector_mvp.joblib` e `models/metrics_report.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed

from well_copilot.detection import (
    FEATURE_NAMES,
    CausalFeatureExtractor,
    EpisodeFeatureTable,
    ModelBackend,
    TreeSHAPExplainer,
    WellAnomalyClassifier,
    evaluate_episodes,
    evaluate_sensor_health,
    extract_episode_features,
)
from well_copilot.detection.features import BASE_PHYSICAL_CHANNELS, PER_CHANNEL_METRICS
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.replay import InstanceMetadata, load_instance, scan_instances, split_instances

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _process_one_metadata(
    meta: InstanceMetadata,
    window_seconds: int,
    step_seconds: int,
    max_windows: int | None,
) -> EpisodeFeatureTable:
    reg = load_registry()
    inst = load_instance(meta, registry=reg)
    return extract_episode_features(
        inst,
        registry=reg,
        window_seconds=window_seconds,
        step_seconds=step_seconds,
        max_windows=max_windows,
    )


def build_or_load_feature_cache(
    dataset_dir: Path,
    cache_path: Path,
    reg: EventsRegistry,
    step_seconds: int = 30,
    force_rebuild: bool = False,
) -> dict[str, list[EpisodeFeatureTable]]:
    if cache_path.exists() and not force_rebuild:
        print(f"[Cache] Carregando features pré-extraídas de {cache_path}...")
        return joblib.load(cache_path)

    metas = scan_instances(dataset_dir=dataset_dir, registry=reg, active_only=True)
    split = split_instances(metas, include_drawn=False, seed=42)

    print(
        f"[Split] Train={len(split.train)} | Val={len(split.val)} | "
        f"Test={len(split.test)} (Real Test={len(split.test_real_only)})"
    )

    t0 = time.perf_counter()
    print("[Features] Extraindo train...", flush=True)
    train_eps = Parallel(n_jobs=8, prefer="threads")(
        delayed(_process_one_metadata)(
            m,
            reg.window_seconds,
            step_seconds,
            80 if m.event_class == 0 else 220,
        )
        for m in split.train
    )
    print(f"[Features] Train concluído ({time.perf_counter() - t0:.1f}s). Extraindo val...", flush=True)
    val_eps = Parallel(n_jobs=8, prefer="threads")(
        delayed(_process_one_metadata)(m, reg.window_seconds, step_seconds, 180)
        for m in split.val
    )
    print(f"[Features] Val concluído ({time.perf_counter() - t0:.1f}s). Extraindo test...", flush=True)
    # No conjunto de teste mantemos até 600 janelas causais (~5h a step=30s) cobrindo início, transiente e falha
    test_eps = Parallel(n_jobs=8, prefer="threads")(
        delayed(_process_one_metadata)(m, reg.window_seconds, step_seconds, 600)
        for m in split.test
    )
    elapsed = time.perf_counter() - t0
    print(f"[Features] Extração causal concluída em {elapsed:.1f}s.", flush=True)

    payload = {"train": list(train_eps), "val": list(val_eps), "test": list(test_eps)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, cache_path)
    return payload


def _mask_dead_channels_to_nan(X: np.ndarray) -> np.ndarray:
    """Converte blocos de canais ausentes/mortos (todos os atributos == 0) para NaN nativo de árvore."""
    X_out = X.copy()
    m_len = len(PER_CHANNEL_METRICS)
    for c_idx in range(len(BASE_PHYSICAL_CHANNELS)):
        s = c_idx * m_len
        e = s + m_len
        dead = np.all(X_out[:, s:e] == 0.0, axis=1)
        if np.any(dead):
            X_out[dead, s:e] = np.nan
    return X_out


def _normalize_episode_missingness(episodes: list[EpisodeFeatureTable]) -> list[EpisodeFeatureTable]:
    return [replace(ep, X=_mask_dead_channels_to_nan(ep.X)) for ep in episodes]


def assemble_training_matrix(
    episodes: list[EpisodeFeatureTable],
    active_classes: set[int],
    real_share: float = 0.35,
    sensor_dropout_weight: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monta matriz de treino balanceada por `(classe, fonte, poço)` + *sensor-dropout* anti-atalho."""
    rows: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    cls_src_cnt: Counter[tuple[int, str]] = Counter()
    cls_src_well_cnt: Counter[tuple[int, str, str]] = Counter()
    cls_src_wells: dict[tuple[int, str], set[str]] = {}

    for ep in episodes:
        if len(ep.X) == 0:
            continue
        mask = np.isin(ep.y_base, list(active_classes))
        if not np.any(mask):
            continue
        x_sub = ep.X[mask]
        y_sub = ep.y_base[mask]
        rows.append((ep.source, ep.well_id, x_sub, y_sub))
        for c in active_classes:
            n = int(np.sum(y_sub == c))
            if n:
                cls_src_cnt[(c, ep.source)] += n
                cls_src_well_cnt[(c, ep.source, ep.well_id)] += n
                cls_src_wells.setdefault((c, ep.source), set()).add(ep.well_id)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []

    for src, wid, x_sub, y_sub in rows:
        w = np.ones(len(y_sub), dtype=np.float64)
        for c in active_classes:
            cm = y_sub == c
            if not np.any(cm):
                continue
            has_real = cls_src_cnt[(c, "real")] > 0
            has_sim = cls_src_cnt[(c, "simulated")] > 0
            share = (real_share if src == "real" else 1.0 - real_share) if (has_real and has_sim) else 1.0
            if src == "real":
                n_wells = len(cls_src_wells[(c, "real")])
                w[cm] = share / (n_wells * cls_src_well_cnt[(c, "real", wid)])
            else:
                w[cm] = share / cls_src_cnt[(c, "simulated")]
        xs.append(x_sub)
        ys.append(y_sub)
        ws.append(w)

    X = np.vstack(xs)
    y = np.concatenate(ys)
    w_all = np.concatenate(ws)
    w_all = w_all * (len(w_all) / float(np.sum(w_all)))

    # Sensor-dropout augmentation: simula ausência de sensores auxiliares (como em WELL-00001/WELL-00002),
    # preservando os canais primários de cabeça de poço (P-TPT e T-TPT).
    rng = np.random.default_rng(seed)
    X_drop = X.copy()
    m_len = len(PER_CHANNEL_METRICS)
    n_ch = len(BASE_PHYSICAL_CHANNELS)
    aux_channels = [c for c in range(n_ch) if c not in (1, 2)]  # mantém P-TPT (1) e T-TPT (2)
    drop_flags = rng.random(len(X_drop)) < 0.5
    for idx in np.where(drop_flags)[0]:
        k = int(rng.integers(1, min(4, len(aux_channels))))
        for c_i in rng.choice(aux_channels, size=k, replace=False):
            X_drop[idx, c_i * m_len : (c_i + 1) * m_len] = np.nan

    return (
        np.vstack([X, X_drop]),
        np.concatenate([y, y]),
        np.concatenate([w_all, w_all * sensor_dropout_weight]),
    )


def benchmark_online_latency(
    classifier: WellAnomalyClassifier,
    explainer: TreeSHAPExplainer,
    sample_meta: InstanceMetadata,
    reg: EventsRegistry,
    n_runs: int = 40,
) -> dict[str, float]:
    inst = load_instance(sample_meta, registry=reg)
    win_df = inst.telemetry.iloc[: reg.window_seconds]
    extractor = CausalFeatureExtractor(registry=reg)

    # Warm-up
    fv = extractor.extract_window(win_df)
    pred = classifier.predict_window(fv)
    _ = explainer.explain_window(fv, win_df, pred.predicted_class, top_k=5)

    t_pred_list: list[float] = []
    t_full_list: list[float] = []

    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = evaluate_sensor_health(win_df, registry=reg)
        fv = extractor.extract_window(win_df)
        pred = classifier.predict_window(fv)
        t1 = time.perf_counter()
        _ = explainer.explain_window(fv, win_df, pred.predicted_class, top_k=5)
        t2 = time.perf_counter()

        t_pred_list.append((t1 - t0) * 1000.0)
        t_full_list.append((t2 - t0) * 1000.0)

    return {
        "predict_only_mean_ms": round(float(np.mean(t_pred_list)), 3),
        "predict_only_p95_ms": round(float(np.percentile(t_pred_list, 95)), 3),
        "predict_plus_treeshap_mean_ms": round(float(np.mean(t_full_list)), 3),
        "predict_plus_treeshap_p95_ms": round(float(np.percentile(t_full_list, 95)), 3),
    }


def audit_physical_shap_signatures(
    classifier: WellAnomalyClassifier,
    explainer: TreeSHAPExplainer,
    test_episodes: list[EpisodeFeatureTable],
    dataset_dir: Path,
    reg: EventsRegistry,
) -> dict[str, list[dict[str, Any]]]:
    """Extrai os sensores dominantes no TreeSHAP para janelas anômalas reais de cada classe."""
    signatures: dict[str, list[dict[str, Any]]] = {}
    anomaly_classes = [c for c in sorted(reg.active_events.keys()) if c != 0]

    for cls_code in anomaly_classes:
        real_eps = [ep for ep in test_episodes if ep.event_class == cls_code and ep.source == "real"]
        target_eps = real_eps if real_eps else [ep for ep in test_episodes if ep.event_class == cls_code]
        sensor_counter: Counter[str] = Counter()
        feature_counter: Counter[str] = Counter()

        for ep in target_eps[:4]:
            anom_rows = np.where(ep.y_base == cls_code)[0]
            if len(anom_rows) == 0:
                continue
            # Avalia até 5 janelas distribuídas ao longo da anomalia
            pick = np.linspace(anom_rows[0], anom_rows[-1], num=min(5, len(anom_rows)), dtype=int)
            pq_path = dataset_dir / ep.instance_id
            inst = load_instance(pq_path, registry=reg, dataset_root=dataset_dir)
            win_df = inst.telemetry.iloc[-reg.window_seconds :]

            for r_idx in pick:
                fv = ep.X[int(r_idx)]
                contribs = explainer.explain_window(fv, win_df, predicted_class=cls_code, top_k=5)
                for rank, c in enumerate(contribs):
                    weight = 5 - rank
                    sensor_counter[c.sensor] += weight
                    feature_counter[f"{c.sensor}:{c.feature_name}"] += weight

        signatures[str(cls_code)] = [
            {"sensor_or_feature": k, "weighted_rank_score": v}
            for k, v in feature_counter.most_common(6)
        ]
    return signatures


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina e avalia detectores M2 no 3W Dataset v2.0.0.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--step-seconds", type=int, default=30)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    reg = load_registry()
    default_raw = PROJECT_ROOT / reg.dataset_path
    dataset_dir = (args.data_dir or (default_raw if default_raw.exists() else PROJECT_ROOT / "data" / "samples")).resolve()
    cache_path = PROJECT_ROOT / "data" / "processed" / f"mvp_episodes_step{args.step_seconds}s.joblib"

    episodes_by_split = build_or_load_feature_cache(
        dataset_dir=dataset_dir,
        cache_path=cache_path,
        reg=reg,
        step_seconds=args.step_seconds,
        force_rebuild=args.rebuild_cache,
    )

    train_eps = _normalize_episode_missingness(episodes_by_split["train"])
    val_all = _normalize_episode_missingness(episodes_by_split["val"])
    test_all = _normalize_episode_missingness(episodes_by_split["test"])

    active_classes = set(reg.active_events.keys())
    X_train, y_train, w_train = assemble_training_matrix(train_eps, active_classes)
    print(f"[Train Matrix] X={X_train.shape} ({len(FEATURE_NAMES)} features) | Classes={sorted(active_classes)}")

    test_real = [ep for ep in test_all if ep.source == "real"]
    val_real = [ep for ep in val_all if ep.source == "real"]

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    backends: list[tuple[ModelBackend, str]] = [
        ("lightgbm", "lgbm_detector_mvp.joblib"),
        ("xgboost", "xgb_detector_mvp.joblib"),
        ("random_forest", "rf_detector_mvp.joblib"),
    ]

    comparison: dict[str, Any] = {}
    primary_clf: WellAnomalyClassifier | None = None

    for backend, artifact_name in backends:
        print(f"\n==> Treinando `{backend}`...")
        t_fit0 = time.perf_counter()
        clf = WellAnomalyClassifier(model_type=backend, random_state=42)
        clf.fit(X_train, y_train, sample_weight=w_train)
        fit_sec = round(time.perf_counter() - t_fit0, 2)

        eval_val_real = evaluate_episodes(clf, val_real, sorted(active_classes))
        eval_test_real = evaluate_episodes(clf, test_real, sorted(active_classes))
        eval_test_mixed = evaluate_episodes(clf, test_all, sorted(active_classes))

        clf.save(
            models_dir / artifact_name,
            extra_metadata={"fit_seconds": fit_sec, "test_real_macro_f1": eval_test_real.get("macro_f1")},
        )

        comparison[backend] = {
            "artifact": f"models/{artifact_name}",
            "fit_seconds": fit_sec,
            "val_real_only": eval_val_real,
            "test_real_only": eval_test_real,
            "test_mixed": eval_test_mixed,
        }
        print(
            f"    [{backend}] fit={fit_sec}s | "
            f"Test REAL Macro-F1={eval_test_real.get('macro_f1')} (SoftED-F1={eval_test_real.get('soft_ed', {}).get('soft_f1')}) | "
            f"Test MIXED Macro-F1={eval_test_mixed.get('macro_f1')} | "
            f"LeadTime={eval_test_mixed.get('early_detection', {}).get('mean_lead_time_before_steady_sec')}s"
        )
        if backend == "lightgbm":
            primary_clf = clf

    assert primary_clf is not None
    explainer = TreeSHAPExplainer(primary_clf)

    sample_metas = scan_instances(dataset_dir=dataset_dir, registry=reg, active_only=True)
    latency = benchmark_online_latency(primary_clf, explainer, sample_metas[0], reg)
    shap_audit = audit_physical_shap_signatures(primary_clf, explainer, test_all, dataset_dir, reg)

    print(
        f"\n[Latency LightGBM] Predict={latency['predict_only_mean_ms']} ms | "
        f"Predict+TreeSHAP={latency['predict_plus_treeshap_mean_ms']} ms"
    )

    report = {
        "project": "3W Well Copilot",
        "milestone": "M2",
        "dataset_version": reg.dataset_version,
        "active_classes": sorted(active_classes),
        "window_seconds": reg.window_seconds,
        "eval_step_seconds": args.step_seconds,
        "n_features": len(FEATURE_NAMES),
        "primary_model": "lightgbm",
        "online_latency_ms": latency,
        "models_comparison": comparison,
        "treeshap_physical_audit_top_features_by_class": shap_audit,
    }

    report_path = models_dir / "metrics_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Report] Salvo em {report_path}")


if __name__ == "__main__":
    main()
