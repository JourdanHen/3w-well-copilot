"""Camada 3B — Ferramentas Determinísticas (*Tool Calling*) do Agente de Diagnóstico.

Expõe as 4 ferramentas tipadas utilizadas tanto pelo loop de *Function Calling* do LLM
quanto pelo motor determinístico *offline*:
1. `inspect_sensor_health`: audita sensores travados/ausentes contra os drivers SHAP (`SOP-00`).
2. `explain_shap_signature`: traduz contribuições `TreeSHAP` em evidências físicas legíveis.
3. `retrieve_operational_sop`: executa busca híbrida `BM25 + Dense` (`RRF`) nos SOPs.
4. `emit_diagnostic_report`: valida o contrato `CopilotDiagnosis` e aplica o *Compliance Guard*
   anti-alucinação (100% das citações existentes em disco + travas críticas obrigatórias).
"""

from __future__ import annotations

from typing import Any

from well_copilot.agent.rag import HybridSOPIndex
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.schemas import CopilotDiagnosis, DetectionResult, SOPCitation


def inspect_sensor_health(
    detection: DetectionResult,
    rag_index: HybridSOPIndex,
) -> dict[str, Any]:
    """Audita integridade *valve-aware* cruzando canais degradados com os top drivers SHAP (`SOP-00`)."""
    integrity = detection.sensor_integrity
    frozen = list(integrity.frozen_continuous_sensors)
    missing = list(integrity.high_missing_sensors)
    degraded_set = set(frozen) | set(missing)

    top_sensor = detection.top_drivers[0].sensor if detection.top_drivers else None
    affected_drivers = [d.sensor for d in detection.top_drivers if d.sensor in degraded_set]
    primary_driver_compromised = top_sensor in degraded_set if top_sensor else False

    instrumentation_valid = bool(integrity.is_telemetry_reliable and not primary_driver_compromised)

    sop00_citations: list[dict[str, str]] = []
    if frozen:
        ch = rag_index.get_chunk("SOP-00", "§2.1")
        if ch:
            sop00_citations.append({"doc_id": ch.doc_id, "section": ch.section, "excerpt": ch.excerpt})
    if missing or primary_driver_compromised:
        ch = rag_index.get_chunk("SOP-00", "§3.1")
        if ch:
            sop00_citations.append({"doc_id": ch.doc_id, "section": ch.section, "excerpt": ch.excerpt})
    if not sop00_citations:
        ch = rag_index.get_chunk("SOP-00", "§2.2")
        if ch:
            sop00_citations.append({"doc_id": ch.doc_id, "section": ch.section, "excerpt": ch.excerpt})

    return {
        "instrumentation_valid": instrumentation_valid,
        "is_telemetry_reliable": integrity.is_telemetry_reliable,
        "frozen_continuous_sensors": frozen,
        "high_missing_sensors": missing,
        "affected_shap_drivers": affected_drivers,
        "primary_driver_compromised": primary_driver_compromised,
        "notes": integrity.notes,
        "sop00_references": sop00_citations,
    }


def explain_shap_signature(
    detection: DetectionResult,
    registry: EventsRegistry | None = None,
) -> dict[str, Any]:
    """Formata a assinatura física local (`TreeSHAP` + deltas na janela) para raciocínio do Agente."""
    reg = registry or load_registry()
    spec = reg.events.get(detection.predicted_class)

    formatted_drivers: list[str] = []
    unique_sensors: list[str] = []

    for drv in detection.top_drivers:
        if drv.sensor not in unique_sensors:
            unique_sensors.append(drv.sensor)
        val_str = f"atual={drv.current_value:.4g}" if drv.current_value is not None else "atual=NaN"
        dlt_str = f"Δ={drv.delta_in_window:+.4g}" if drv.delta_in_window is not None else "Δ=0"
        formatted_drivers.append(
            f"{drv.sensor} ({drv.feature_name}, SHAP={drv.shap_value:+.3f}, {val_str}, {dlt_str})"
        )

    return {
        "predicted_class": detection.predicted_class,
        "event_key": detection.event_key,
        "event_name_pt": (
            "Anomalia Não Catalogada (Open-World)"
            if detection.is_open_world_unknown
            else (spec.name_pt if spec else detection.event_key)
        ),
        "default_severity": "HIGH" if detection.is_open_world_unknown else (spec.default_severity if spec else "MEDIUM"),
        "expected_physical_signature": (
            "Desvio multivariado fora do catálogo MVP (alta entropia probabilística)."
            if detection.is_open_world_unknown
            else (spec.physical_signature if spec else "")
        ),
        "supporting_variables": unique_sensors or (list(spec.primary_sensors) if spec else []),
        "formatted_drivers": formatted_drivers,
    }


def retrieve_operational_sop(
    rag_index: HybridSOPIndex,
    query: str,
    event_class: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Executa busca híbrida `BM25 + Dense` (`RRF`) sobre `knowledge_base/sops/`."""
    hits = rag_index.search(query=query, event_class=event_class, top_k=top_k)
    return [
        {
            "doc_id": h.chunk.doc_id,
            "section": h.chunk.section,
            "section_title": h.chunk.section_title,
            "event_class": h.chunk.event_class,
            "excerpt": h.chunk.excerpt,
            "primary_tags": list(h.chunk.primary_tags),
            "rrf_score": h.rrf_score,
        }
        for h in hits
    ]


def verify_diagnosis_compliance(
    diagnosis: CopilotDiagnosis,
    rag_index: HybridSOPIndex,
) -> CopilotDiagnosis:
    """Guarda determinística zero-alucinação sobre `CopilotDiagnosis`.

    Regras inegociáveis (Exit Gate M4):
    1. Recomendações operacionais exigem ao menos 1 `SOPCitation`.
    2. 100% das `SOPCitation` devem existir fisicamente em `knowledge_base/sops/`.
    3. Travas críticas de segurança são obrigatórias para Classe 2 (`SOP-02 §3.2` — equalizar ΔP da DHSV)
       e Classe 8 (`SOP-08 §3.2` — risco de efeito projétil em despressurização unilateral de hidrato).
    """
    if diagnosis.recommended_actions and not diagnosis.citations:
        raise ValueError("Compliance Guard: `recommended_actions` não pode ser emitido sem `SOPCitation`.")

    normalized_citations: list[SOPCitation] = []
    cited_pairs: set[tuple[str, str]] = set()

    for cit in diagnosis.citations:
        norm_sec = cit.section.strip() if cit.section.strip().startswith("§") else f"§{cit.section.strip()}"
        chunk = rag_index.get_chunk(cit.doc_id, norm_sec)
        if chunk is None:
            raise ValueError(
                f"Compliance Guard: citação inexistente nos SOPs oficiais: ({cit.doc_id!r}, {norm_sec!r})."
            )
        cited_pairs.add((chunk.doc_id, chunk.section))
        # Garante que o trecho citado nunca diverge do documento-fonte se vier vazio
        normalized_citations.append(
            SOPCitation(
                doc_id=chunk.doc_id,
                section=chunk.section,
                excerpt=cit.excerpt.strip() or chunk.excerpt,
            )
        )

    warnings_list = list(diagnosis.safety_warnings)

    if diagnosis.event_class == 2:
        dhsv_chunk = rag_index.get_chunk("SOP-02", "§3.2")
        if dhsv_chunk is None:
            raise RuntimeError("SOP-02 §3.2 ausente na base de conhecimento.")
        if ("SOP-02", "§3.2") not in cited_pairs:
            normalized_citations.append(
                SOPCitation(doc_id="SOP-02", section="§3.2", excerpt=dhsv_chunk.excerpt)
            )
        has_dp_warn = any(
            any(tok in w.lower() for tok in ("diferencial", "equalizar", "reabrir", "Δp", "dp"))
            for w in warnings_list
        )
        if not has_dp_warn:
            warnings_list.insert(0, f"[SOP-02 §3.2] {dhsv_chunk.excerpt}")

    if diagnosis.event_class == 8:
        hyd_chunk = rag_index.get_chunk("SOP-08", "§3.2")
        if hyd_chunk is None:
            raise RuntimeError("SOP-08 §3.2 ausente na base de conhecimento.")
        if ("SOP-08", "§3.2") not in cited_pairs:
            normalized_citations.append(
                SOPCitation(doc_id="SOP-08", section="§3.2", excerpt=hyd_chunk.excerpt)
            )
        has_proj_warn = any(
            any(tok in w.lower() for tok in ("projétil", "projetil", "unilateral", "apenas um lado"))
            for w in warnings_list
        )
        if not has_proj_warn:
            warnings_list.insert(0, f"[SOP-08 §3.2] {hyd_chunk.excerpt}")

    return diagnosis.model_copy(
        update={
            "citations": normalized_citations,
            "safety_warnings": warnings_list,
        }
    )


def emit_diagnostic_report(
    payload: dict[str, Any],
    rag_index: HybridSOPIndex,
) -> CopilotDiagnosis:
    """Valida `payload` contra `CopilotDiagnosis` (Pydantic v2) e executa `verify_diagnosis_compliance`."""
    diagnosis = CopilotDiagnosis.model_validate(payload)
    return verify_diagnosis_compliance(diagnosis, rag_index=rag_index)
