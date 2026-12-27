r"""Camada 2A (Explicabilidade Física Determinística) — TreeSHAP Local por Janela.

Calcula atribuições exatas de árvores (`LightGBM`, `XGBoost`, `RandomForest`) para a classe
detectada e devolve os *top-k* objetos `FeatureContribution` (`schemas.py`) enriquecidos
com a leitura física atual e o $\Delta$ observado na janela deslizante.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from well_copilot.detection.classifier import WellAnomalyClassifier
from well_copilot.detection.features import FEATURE_NAMES, resolve_sensor_tag_for_channel
from well_copilot.schemas import FeatureContribution


class TreeSHAPExplainer:
    """Wrapper leve e determinístico do TreeSHAP para streaming em tempo real (< 2 ms em LightGBM)."""

    def __init__(self, classifier: WellAnomalyClassifier) -> None:
        if classifier.estimator is None:
            raise ValueError("O classificador precisa estar treinado antes de inicializar o TreeSHAPExplainer.")
        self.classifier = classifier
        self._use_native_lgbm = classifier.model_type == "lightgbm" and hasattr(classifier.estimator, "booster_")
        self.explainer = None if self._use_native_lgbm else shap.TreeExplainer(classifier.estimator)

    def _extract_class_shap_vector(self, feature_vector: np.ndarray, target_class_code: int) -> np.ndarray:
        x_2d = feature_vector.reshape(1, -1)
        cls_idx = self.classifier.code_to_internal_index(target_class_code)

        if self._use_native_lgbm:
            n_cls = len(self.classifier.class_codes)
            n_feat = x_2d.shape[1]
            contrib = np.asarray(
                self.classifier.estimator.booster_.predict(x_2d, pred_contrib=True, num_threads=1),
                dtype=np.float64,
            )
            if n_cls > 2:
                contrib_mat = contrib.reshape(n_cls, n_feat + 1)
                return contrib_mat[cls_idx, :n_feat]
            vec = contrib.reshape(-1)[:n_feat]
            return vec if cls_idx == 1 else -vec

        assert self.explainer is not None
        raw_shap = self.explainer.shap_values(x_2d)

        # Compatível com formatos de saída do SHAP (lista por classe ou array 3D `(n_samples, n_features, n_classes)`)
        if isinstance(raw_shap, list):
            return np.asarray(raw_shap[cls_idx][0], dtype=np.float64)

        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            return arr[0, :, cls_idx]
        if arr.ndim == 2:
            return arr[0] if cls_idx == 1 else -arr[0]
        raise RuntimeError(f"Formato inesperado de shap_values: shape={arr.shape}")

    def explain_window(
        self,
        feature_vector: np.ndarray,
        telemetry_window: pd.DataFrame,
        predicted_class: int,
        top_k: int = 5,
    ) -> list[FeatureContribution]:
        """Retorna os `top_k` atributos que mais impulsionaram `predicted_class` nesta janela."""
        shap_vec = self._extract_class_shap_vector(feature_vector, predicted_class)
        feat_names = self.classifier.feature_names or FEATURE_NAMES

        # Prioriza contribuições positivas que empurraram a decisão para a classe predita;
        # se houver menos de `top_k` positivas, completa por magnitude absoluta.
        pos_indices = [i for i in np.argsort(-shap_vec) if shap_vec[int(i)] > 0]
        if len(pos_indices) >= top_k:
            ranked_indices = pos_indices[:top_k]
        else:
            seen = {int(i) for i in pos_indices}
            abs_rest = [int(i) for i in np.argsort(-np.abs(shap_vec)) if int(i) not in seen]
            ranked_indices = ( [int(i) for i in pos_indices] + abs_rest )[:top_k]

        contributions: list[FeatureContribution] = []
        for idx in ranked_indices:
            full_name = feat_names[idx]
            raw_channel, metric_name = full_name.split("__", maxsplit=1)
            sensor_tag = resolve_sensor_tag_for_channel(raw_channel, telemetry_window)
            readable_feat = (
                f"{raw_channel.lower()}__{metric_name}"
                if raw_channel != sensor_tag
                else metric_name
            )

            curr_val: float | None = None
            delta_val: float | None = None
            if sensor_tag in telemetry_window.columns:
                valid_s = telemetry_window[sensor_tag].dropna()
                if len(valid_s) >= 1:
                    curr_val = float(valid_s.iloc[-1])
                if len(valid_s) >= 2:
                    delta_val = float(valid_s.iloc[-1] - valid_s.iloc[0])

            contributions.append(
                FeatureContribution(
                    sensor=sensor_tag,
                    feature_name=readable_feat,
                    shap_value=round(float(shap_vec[idx]), 6),
                    current_value=round(curr_val, 4) if curr_val is not None else None,
                    delta_in_window=round(delta_val, 4) if delta_val is not None else None,
                )
            )

        return contributions
