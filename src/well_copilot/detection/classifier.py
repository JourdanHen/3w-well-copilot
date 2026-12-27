"""Camada 2A (Classificação & Avaliação Temporal) — Wrapper Unificado e Métricas 3W.

Suporta `LightGBM`, `XGBoost` e `RandomForest` parametrizados dinamicamente pelas classes
ativas em `configs/events_registry.yaml` (mapeando códigos não-contíguos como `[0, 1, 2, 3, 8]`
para índices `0..K-1` internamente e restaurando os códigos originais na saída).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from well_copilot.detection.features import FEATURE_NAMES, EpisodeFeatureTable

ModelBackend = Literal["lightgbm", "xgboost", "random_forest"]


@dataclass(frozen=True)
class WindowPrediction:
    predicted_class: int
    confidence: float
    entropy: float
    probabilities: dict[int, float]


class WellAnomalyClassifier:
    """Classificador supervisionado multiclasse extensível para qualquer subconjunto `0..9`."""

    def __init__(
        self,
        model_type: ModelBackend = "lightgbm",
        random_state: int = 42,
        n_jobs: int = -1,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_type: ModelBackend = model_type
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model_params = dict(model_params or {})
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.class_codes: list[int] = []
        self._code_to_idx: dict[int, int] = {}
        self._idx_to_code: dict[int, int] = {}
        self.estimator: Any = None

    def _build_estimator(self, n_classes: int) -> Any:
        if self.model_type == "lightgbm":
            params: dict[str, Any] = {
                "n_estimators": 350,
                "learning_rate": 0.045,
                "num_leaves": 31,
                "max_depth": 7,
                "min_child_samples": 25,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.2,
                "reg_lambda": 1.0,
                "objective": "multiclass" if n_classes > 2 else "binary",
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "verbose": -1,
            }
            params.update(self.model_params)
            return LGBMClassifier(**params)

        if self.model_type == "xgboost":
            params = {
                "n_estimators": 320,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.2,
                "reg_lambda": 1.2,
                "objective": "multi:softprob" if n_classes > 2 else "binary:logistic",
                "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
                "tree_method": "hist",
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
            }
            params.update(self.model_params)
            return XGBClassifier(**params)

        if self.model_type == "random_forest":
            params = {
                "n_estimators": 300,
                "max_depth": 18,
                "min_samples_leaf": 4,
                "class_weight": "balanced_subsample",
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
            }
            params.update(self.model_params)
            return RandomForestClassifier(**params)

        raise ValueError(f"model_type não suportado: {self.model_type}")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> WellAnomalyClassifier:
        unique_codes = sorted(int(c) for c in np.unique(y) if int(c) >= 0)
        if len(unique_codes) < 2:
            raise ValueError(f"Treinamento exige ao menos 2 classes válidas; recebido: {unique_codes}")

        self.class_codes = unique_codes
        self._code_to_idx = {code: idx for idx, code in enumerate(unique_codes)}
        self._idx_to_code = {idx: code for idx, code in enumerate(unique_codes)}

        y_encoded = np.asarray([self._code_to_idx[int(c)] for c in y], dtype=np.int64)
        weights = (
            sample_weight
            if sample_weight is not None
            else compute_sample_weight(class_weight="balanced", y=y_encoded)
        )

        self.estimator = self._build_estimator(n_classes=len(unique_codes))
        if self.model_type == "random_forest" and sample_weight is None:
            self.estimator.fit(X, y_encoded)
        else:
            self.estimator.fit(X, y_encoded, sample_weight=weights)
        return self

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Classificador ainda não foi treinado (`fit`).")
        X_2d = np.atleast_2d(X)
        if self.model_type == "lightgbm" and hasattr(self.estimator, "booster_"):
            n_threads = 1 if len(X_2d) == 1 else 0
            probs = np.asarray(self.estimator.booster_.predict(X_2d, num_threads=n_threads), dtype=np.float64)
            if probs.ndim == 1:
                if len(self.class_codes) == 2:
                    probs = np.column_stack([1.0 - probs, probs])
                else:
                    probs = probs.reshape(1, -1)
            return probs
        probs = np.asarray(self.estimator.predict_proba(X_2d), dtype=np.float64)
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba_matrix(X)
        best_idx = np.argmax(probs, axis=1)
        return np.asarray([self._idx_to_code[int(i)] for i in best_idx], dtype=np.int64)

    def predict_window(self, feature_vector: np.ndarray) -> WindowPrediction:
        probs = self.predict_proba_matrix(feature_vector.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        pred_code = self._idx_to_code[best_idx]
        conf = float(probs[best_idx])
        clipped = np.clip(probs, 1e-12, 1.0)
        entropy = float(-np.sum(clipped * np.log(clipped)))
        prob_map = {self._idx_to_code[i]: float(probs[i]) for i in range(len(self.class_codes))}
        return WindowPrediction(
            predicted_class=pred_code,
            confidence=conf,
            entropy=entropy,
            probabilities=prob_map,
        )

    def code_to_internal_index(self, class_code: int) -> int:
        return self._code_to_idx[class_code]

    def save(self, path: Path | str, extra_metadata: dict[str, Any] | None = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "class_codes": self.class_codes,
            "estimator": self.estimator,
            "metadata": extra_metadata or {},
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> WellAnomalyClassifier:
        payload = joblib.load(Path(path))
        obj = cls(model_type=payload["model_type"], random_state=payload.get("random_state", 42))
        obj.feature_names = tuple(payload["feature_names"])
        obj.class_codes = list(payload["class_codes"])
        obj._code_to_idx = {code: idx for idx, code in enumerate(obj.class_codes)}
        obj._idx_to_code = {idx: code for idx, code in enumerate(obj.class_codes)}
        obj.estimator = payload["estimator"]
        return obj


def evaluate_episodes(
    classifier: WellAnomalyClassifier,
    episodes: Sequence[EpisodeFeatureTable],
    active_classes: Sequence[int],
    soft_ed_tolerance_sec: float = 600.0,
) -> dict[str, Any]:
    """Avalia métricas por janela, Lead Time no transiente (`+100`) e SoftED (Salles et al., 2024)."""
    valid_X: list[np.ndarray] = []
    valid_y: list[np.ndarray] = []

    lead_times_sec: list[float] = []
    onset_delays_sec: list[float] = []
    transient_episodes_total = 0
    transient_detected_before_steady = 0
    anomaly_episodes_total = 0
    anomaly_episodes_detected = 0

    # SoftED (Salles et al., 2024): crédito suave temporal [0..1] para detecção de início do evento
    soft_tp_scores: list[float] = []
    false_alarm_normal_episodes = 0
    normal_episodes_total = 0

    allowed = {int(c) for c in active_classes}

    for ep in episodes:
        if len(ep.X) == 0:
            continue
        preds = classifier.predict(ep.X)

        mask = np.isin(ep.y_base, list(allowed))
        if np.any(mask):
            valid_X.append(preds[mask])
            valid_y.append(ep.y_base[mask])

        if ep.event_class == 0:
            normal_episodes_total += 1
            # Alarme falso sustentado (>= 3 janelas seguidas fora de 0 em episódio 100% normal)
            non_zero = (preds != 0).astype(int)
            sustained_fa = any(
                int(np.sum(non_zero[k : k + 3])) == 3 for k in range(max(0, len(non_zero) - 2))
            )
            if sustained_fa:
                false_alarm_normal_episodes += 1
            continue

        if ep.event_class not in allowed:
            continue

        # Episódio de falha (classes 1..9)
        anom_idx = np.where(ep.y_base == ep.event_class)[0]
        if len(anom_idx) == 0:
            continue
        anomaly_episodes_total += 1
        onset_pos = int(anom_idx[0])
        t_onset = float(ep.window_ends_sec[onset_pos])

        steady_idx = np.where((ep.y_base == ep.event_class) & (~ep.is_transient))[0]
        t_steady = float(ep.window_ends_sec[int(steady_idx[0])]) if len(steady_idx) > 0 else float(ep.window_ends_sec[-1])
        has_transient = bool(np.any(ep.is_transient))
        if has_transient:
            transient_episodes_total += 1

        # Primeira detecção da anomalia (qualquer classe != 0 a partir do onset ou correta)
        correct_after_onset = np.where((np.arange(len(preds)) >= onset_pos) & (preds == ep.event_class))[0]
        if len(correct_after_onset) > 0:
            anomaly_episodes_detected += 1
            first_det_pos = int(correct_after_onset[0])
            t_det = float(ep.window_ends_sec[first_det_pos])
            delay = max(0.0, t_det - t_onset)
            onset_delays_sec.append(delay)

            if has_transient:
                lead = t_steady - t_det
                lead_times_sec.append(float(lead))
                if lead > 0.0 or bool(ep.is_transient[first_det_pos]):
                    transient_detected_before_steady += 1

            # Crédito SoftED: 1.0 se detectado dentro do transiente ou dentro de `soft_ed_tolerance_sec`
            if has_transient and t_det <= t_steady:
                soft_score = 1.0
            else:
                ref_t = t_steady if has_transient else t_onset
                soft_score = max(0.0, 1.0 - max(0.0, t_det - ref_t) / max(1.0, soft_ed_tolerance_sec))
            soft_tp_scores.append(float(soft_score))
        else:
            soft_tp_scores.append(0.0)

    if not valid_y:
        return {"n_windows": 0}

    y_true_all = np.concatenate(valid_y)
    y_pred_all = np.concatenate(valid_X)
    labels_sorted = sorted(allowed)

    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true_all, y_pred_all, labels=labels_sorted, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_sorted)
    present_mask = sup > 0
    bal_acc = float(np.mean(rec[present_mask])) if np.any(present_mask) else 0.0

    soft_tp_sum = float(np.sum(soft_tp_scores))
    soft_recall = soft_tp_sum / max(1, anomaly_episodes_total)
    soft_precision = soft_tp_sum / max(1e-9, soft_tp_sum + false_alarm_normal_episodes)
    soft_f1 = (
        float(2.0 * soft_precision * soft_recall / (soft_precision + soft_recall))
        if (soft_precision + soft_recall) > 0
        else 0.0
    )

    return {
        "n_episodes": len(episodes),
        "n_windows": len(y_true_all),
        "macro_f1": round(float(f1_score(y_true_all, y_pred_all, labels=labels_sorted, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_all, y_pred_all, labels=labels_sorted, average="weighted", zero_division=0)), 4),
        "balanced_accuracy": round(bal_acc, 4),
        "per_class": {
            str(lbl): {
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1": round(float(f1s[idx]), 4),
                "support_windows": int(sup[idx]),
            }
            for idx, lbl in enumerate(labels_sorted)
        },
        "confusion_matrix": {
            "labels": labels_sorted,
            "matrix": cm.tolist(),
        },
        "early_detection": {
            "anomaly_episodes_total": anomaly_episodes_total,
            "anomaly_episodes_detected": anomaly_episodes_detected,
            "episode_recall": round(anomaly_episodes_detected / max(1, anomaly_episodes_total), 4),
            "transient_episodes_total": transient_episodes_total,
            "detected_during_transient": transient_detected_before_steady,
            "transient_early_detection_rate": round(
                transient_detected_before_steady / max(1, transient_episodes_total), 4
            ),
            "mean_lead_time_before_steady_sec": round(float(np.mean(lead_times_sec)), 2) if lead_times_sec else 0.0,
            "median_lead_time_before_steady_sec": round(float(np.median(lead_times_sec)), 2) if lead_times_sec else 0.0,
            "mean_delay_from_onset_sec": round(float(np.mean(onset_delays_sec)), 2) if onset_delays_sec else 0.0,
        },
        "soft_ed": {
            "tolerance_sec": soft_ed_tolerance_sec,
            "soft_precision": round(float(soft_precision), 4),
            "soft_recall": round(float(soft_recall), 4),
            "soft_f1": round(float(soft_f1), 4),
            "normal_episodes_false_alarm_rate": round(
                false_alarm_normal_episodes / max(1, normal_episodes_total), 4
            ),
        },
    }
