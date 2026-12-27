"""Testes automatizados do Marco M4: Hybrid RAG (BM25 + Dense RRF), Tools, Agente Offline e Compliance Guard."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from well_copilot.agent import (
    HybridSOPIndex,
    WellDiagnosticCopilot,
    emit_diagnostic_report,
    verify_diagnosis_compliance,
)
from well_copilot.detection import DetectionPipeline, WellAnomalyClassifier
from well_copilot.registry import load_registry
from well_copilot.replay import ReplayStreamer, load_instance, scan_instances
from well_copilot.schemas import CopilotDiagnosis, DetectionResult, SOPCitation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_scenarios.json"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
TRAINED_LGBM_PATH = PROJECT_ROOT / "models" / "lgbm_detector_mvp.joblib"


def test_hybrid_rag_structure_aware_chunking_and_rrf_retrieval() -> None:
    """Valida chunking por cláusula §X.Y e recuperação híbrida BM25 + Dense sobre tags SCADA e conceitos."""
    index = HybridSOPIndex()
    assert len(index.chunks) >= 18
    assert index.has_section("SOP-00", "§2.2")
    assert index.has_section("SOP-02", "§3.2")
    assert index.has_section("SOP-08", "§3.2")

    # Query exata por tags SCADA + ΔP da DHSV -> SOP-02 §3.2 no top-3
    hits_dhsv = index.search("PROIBIDO reabrir ESTADO-DHSV diferencial P-PDG slamming", event_class=2, top_k=3)
    assert any(h.chunk.doc_id == "SOP-02" and h.chunk.section == "§3.2" for h in hits_dhsv)

    # Query conceitual de segurança em hidrato -> SOP-08 §3.2 no top-3
    hits_hyd = index.search("despressurizar plugue sólido projétil ruptura tubulação", event_class=8, top_k=3)
    assert any(h.chunk.doc_id == "SOP-08" and h.chunk.section == "§3.2" for h in hits_hyd)


def test_compliance_guard_rejects_hallucinated_citations_and_uncited_actions() -> None:
    """Valida que o Compliance Guard bloqueia citações inventadas e ações sem citação."""
    index = HybridSOPIndex()

    # 1. Ação operacional sem nenhuma citação -> ValueError
    uncited = CopilotDiagnosis(
        well_id="WELL-00001",
        timestamp=datetime(2026, 1, 10, 12, 0, 0),
        event_class=1,
        event_name_pt="Aumento Súbito de BSW",
        severity="MEDIUM",
        instrumentation_valid=True,
        summary="Teste sem citação.",
        supporting_variables=["P-TPT"],
        recommended_actions=["Ajustar vazão de gas lift imediatamente."],
        safety_warnings=[],
        citations=[],
    )
    with pytest.raises(ValueError, match="sem `SOPCitation`"):
        verify_diagnosis_compliance(uncited, rag_index=index)

    # 2. Citação alucinada (seção §9.9 inexistente no SOP-08) -> ValueError
    hallucinated = uncited.model_copy(
        update={
            "citations": [
                SOPCitation(doc_id="SOP-08", section="§9.9", excerpt="Seção inventada pelo modelo.")
            ]
        }
    )
    with pytest.raises(ValueError, match="citação inexistente"):
        verify_diagnosis_compliance(hallucinated, rag_index=index)

    # 3. Se um LLM omitir o alerta crítico de Classe 8, o Compliance Guard injeta SOP-08 §3.2 obrigatoriamente
    missing_safety_payload = {
        "well_id": "WELL-00029",
        "timestamp": "2026-01-10T15:03:00",
        "event_class": 8,
        "event_name_pt": "Hidrato na Linha de Produção",
        "severity": "CRITICAL",
        "instrumentation_valid": True,
        "summary": "Restrição por hidrato detectada.",
        "supporting_variables": ["P-MON-CKP", "T-MON-CKP"],
        "recommended_actions": ["Iniciar injeção de MEG."],
        "safety_warnings": [],
        "citations": [{"doc_id": "SOP-08", "section": "§3.1", "excerpt": ""}],
    }
    checked = emit_diagnostic_report(missing_safety_payload, rag_index=index)
    assert any(c.doc_id == "SOP-08" and c.section == "§3.2" for c in checked.citations)
    assert any("projétil" in w.lower() for w in checked.safety_warnings)


def test_golden_scenarios_100_percent_compliance_in_offline_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exit Gate M4 completo: 100% dos golden scenarios válidos, citados, seguros e 100% offline."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    index = HybridSOPIndex()
    copilot = WellDiagnosticCopilot(rag_index=index, mode="auto")
    scenarios = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert len(scenarios) >= 7

    for sc in scenarios:
        det = DetectionResult.model_validate(sc["detection"])
        diag = copilot.diagnose(det)
        assert isinstance(diag, CopilotDiagnosis)

        exp = sc["expected"]
        assert diag.event_class == exp["event_class"], f"Falha em {sc['scenario_id']}: event_class"
        assert diag.severity == exp["severity"], f"Falha em {sc['scenario_id']}: severity"
        assert diag.instrumentation_valid is exp["instrumentation_valid"], f"Falha em {sc['scenario_id']}: inst"
        assert len(diag.recommended_actions) >= 1
        assert len(diag.citations) >= 1

        # 100% das citações devem existir fisicamente em knowledge_base/sops/
        for cit in diag.citations:
            assert index.has_section(cit.doc_id, cit.section), (
                f"Citação inválida em {sc['scenario_id']}: {cit.doc_id} {cit.section}"
            )
            assert len(cit.excerpt.strip()) > 10

        cited_set = {(c.doc_id, c.section) for c in diag.citations}
        for req_doc, req_sec in exp["required_citations"]:
            assert (req_doc, req_sec) in cited_set, (
                f"Citação obrigatória ({req_doc}, {req_sec}) ausente em {sc['scenario_id']}"
            )

        joined_warnings = " ".join(diag.safety_warnings).lower()
        for sub in exp["required_warning_substrings"]:
            assert sub.lower() in joined_warnings, (
                f"Alerta obrigatório {sub!r} ausente em {sc['scenario_id']}: {diag.safety_warnings}"
            )


@pytest.mark.skipif(not TRAINED_LGBM_PATH.exists(), reason="Artefato LightGBM M2 indisponível")
def test_end_to_end_replay_to_detection_to_copilot_on_real_hydrate_and_dhsv_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida a cadeia completa Camada 1 -> Camada 2A -> Camada 2B (ISA-18.2) -> Camada 3 (RAG + Agente)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    reg = load_registry()
    clf = WellAnomalyClassifier.load(TRAINED_LGBM_PATH)
    pipeline = DetectionPipeline(classifier=clf, registry=reg)
    copilot = WellDiagnosticCopilot(registry=reg, mode="offline")

    hydrate_meta = next(
        m for m in scan_instances(SAMPLES_DIR, registry=reg, active_only=True) if m.event_class == 8
    )
    inst = load_instance(hydrate_meta, registry=reg)
    streamer = ReplayStreamer(window_seconds=reg.window_seconds, step_seconds=600, speed_multiplier=None)

    diagnoses: list[CopilotDiagnosis] = []
    for win in streamer.iter_windows(inst):
        det = pipeline.process_window(win)
        if copilot.should_invoke(det):
            diagnoses.append(copilot.diagnose(det))
            break

    assert len(diagnoses) == 1
    laudo = diagnoses[0]
    assert laudo.event_class == 8
    assert laudo.severity == "CRITICAL"
    assert any(c.doc_id == "SOP-08" and c.section == "§3.2" for c in laudo.citations)
    assert any("projétil" in w.lower() for w in laudo.safety_warnings)
