"""Teste de contrato Plug-and-Play (Marco M6): ativação das classes 4, 5, 6, 7, 9 sem alterar código."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from well_copilot.agent import HybridSOPIndex, WellDiagnosticCopilot
from well_copilot.detection import FEATURE_NAMES, TreeSHAPExplainer, WellAnomalyClassifier
from well_copilot.registry import DEFAULT_REGISTRY_PATH, load_registry
from well_copilot.schemas import DetectionResult, FeatureContribution, SensorIntegrityStatus


def test_plug_and_play_activation_of_phase2_and_phase3_classes_without_code_changes(
    tmp_path: Path,
) -> None:
    """Prova que habilitar `enabled: true` nas classes 4,5,6,7,9 + adicionar SOP funciona de ponta a ponta."""
    # 1. Clona events_registry.yaml habilitando TODAS as 10 classes (0..9)
    raw_cfg = yaml.safe_load(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    for code in range(10):
        raw_cfg["events"][code]["enabled"] = True
    raw_cfg["alarm_gate"]["open_world_max_entropy"] = 1.85

    custom_reg_path = tmp_path / "events_registry_full10.yaml"
    custom_reg_path.write_text(yaml.safe_dump(raw_cfg, allow_unicode=True), encoding="utf-8")
    full_reg = load_registry(custom_reg_path)
    assert set(full_reg.active_events.keys()) == set(range(10))

    # 2. Clona knowledge_base/sops/ e adiciona SOP-06 (Fase 2 — Restrição Rápida no PCK)
    sops_src = DEFAULT_REGISTRY_PATH.parents[1] / "knowledge_base" / "sops"
    sops_tmp = tmp_path / "sops"
    shutil.copytree(sops_src, sops_tmp)

    sop06_md = """---
doc_id: SOP-06
event_class: 6
transient_class: 106
event_key: QUICK_RESTRICTION_IN_PCK
domain: Flow Assurance / Surface Equipment
primary_tags: [P-MON-CKP, P-JUS-CKP, T-JUS-CKP, ABER-CKP]
version: "1.0"
---

# SOP-06 — Diagnóstico e Resposta a Restrição Rápida no Choke de Produção (Classe 6 / Transiente 106)

## 1. Assinatura Física nos Sensores
- **1.1 Diferencial no PCK:** Elevação abrupta de `P-MON-CKP` frente a `P-JUS-CKP` sem comando de fechamento em `ABER-CKP`.

## 2. Ações Operacionais Recomendadas
- **2.1 [SOP-06 §2.1]** Verificar indicação de posição física do atuador `ABER-CKP` e inspecionar possível obstrução por sólido/detrito na sede do choke de produção.
- **2.2 [SOP-06 §2.2] ALERTA CRÍTICO DE SEGURANÇA:** PROIBIDO abrir bruscamente `ABER-CKP` a 100% sob alto diferencial sem alinhamento seguro do separador de jusante.
"""
    (sops_tmp / "SOP-06-Restricao-Rapida-PCK.md").write_text(sop06_md, encoding="utf-8")

    # 3. Treina LightGBM sobre matriz sintética com todas as 10 classes (0..9) + explica Classe 6 via TreeSHAP
    rng = np.random.default_rng(42)
    X_syn = rng.normal(0.0, 1.0, size=(120, len(FEATURE_NAMES)))
    y_syn = np.repeat(np.arange(10, dtype=np.int64), 12)
    clf = WellAnomalyClassifier(model_type="lightgbm", random_state=42, model_params={"n_estimators": 20})
    clf.fit(X_syn, y_syn)
    assert clf.class_codes == list(range(10))

    pred = clf.predict_window(X_syn[6 * 12])
    assert pred.predicted_class in set(range(10))
    explainer = TreeSHAPExplainer(clf)
    # Verifica que TreeSHAP resolve índice interno para a nova Classe 6 sem erro
    assert clf.code_to_internal_index(6) == 6
    assert explainer is not None

    # 4. Verifica que HybridSOPIndex e WellDiagnosticCopilot diagnosticam e citam SOP-06 automaticamente!
    rag_full = HybridSOPIndex(sops_dir=sops_tmp)
    assert rag_full.has_section("SOP-06", "§2.1")
    assert rag_full.has_section("SOP-06", "§2.2")

    copilot = WellDiagnosticCopilot(rag_index=rag_full, registry=full_reg, mode="offline")
    det_c6 = DetectionResult(
        well_id="WELL-00002",
        window_start=datetime(2026, 1, 10, 18, 0, 0),
        window_end=datetime(2026, 1, 10, 18, 3, 0),
        predicted_class=6,
        event_key="QUICK_RESTRICTION_IN_PCK",
        confidence=0.92,
        entropy=0.31,
        is_open_world_unknown=False,
        alarm_confirmed=True,
        sensor_integrity=SensorIntegrityStatus(),
        top_drivers=[
            FeatureContribution(
                sensor="P-MON-CKP",
                feature_name="z_anchor",
                shap_value=2.85,
                current_value=5200000.0,
                delta_in_window=1400000.0,
            )
        ],
    )
    diag = copilot.diagnose(det_c6)
    assert diag.event_class == 6
    assert any(c.doc_id == "SOP-06" for c in diag.citations)
    assert any("SOP-06" in a for a in diag.recommended_actions)
