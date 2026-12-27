"""Camada 3 — Agente de Triagem e Diagnóstico Operacional (Tool Calling + Hybrid RAG)."""

from well_copilot.agent.copilot import AgentMode, WellDiagnosticCopilot
from well_copilot.agent.rag import (
    DEFAULT_SOPS_DIR,
    HybridSOPIndex,
    RetrievedChunk,
    SOPChunk,
    parse_sop_markdown,
)
from well_copilot.agent.tools import (
    emit_diagnostic_report,
    explain_shap_signature,
    inspect_sensor_health,
    retrieve_operational_sop,
    verify_diagnosis_compliance,
)

__all__ = [
    "DEFAULT_SOPS_DIR",
    "AgentMode",
    "HybridSOPIndex",
    "RetrievedChunk",
    "SOPChunk",
    "WellDiagnosticCopilot",
    "emit_diagnostic_report",
    "explain_shap_signature",
    "inspect_sensor_health",
    "parse_sop_markdown",
    "retrieve_operational_sop",
    "verify_diagnosis_compliance",
]
