"""Camada 3C — Copiloto Agêntico (*Single Agent + Tool Calling*) com Fallback Determinístico Offline.

Arquitetura alinhada a `Agentes AI com Ferramentas` e `AI para Documentos Técnicos`:
- Topologia *Single Agent + Tools* acionada apenas em transições confirmadas pelo Gate `ISA-18.2`
  (ou sob demanda explícita do operador na UI).
- Suporta provedores LLM com *Function Calling* estruturado (`Gemini` via `GEMINI_API_KEY` ou
  `OpenAI` via `OPENAI_API_KEY`) quando configurados, fazendo *fallback* transparente para o
  motor determinístico *offline* baseado nas mesmas 4 ferramentas e validado pelo mesmo
  `verify_diagnosis_compliance` (100% de citações reais e travas obrigatórias de segurança).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Literal

logger = logging.getLogger(__name__)

from well_copilot.agent.rag import DEFAULT_SOPS_DIR, HybridSOPIndex
from well_copilot.agent.tools import (
    emit_diagnostic_report,
    explain_shap_signature,
    inspect_sensor_health,
    retrieve_operational_sop,
)
from well_copilot.registry import EventsRegistry, load_registry
from well_copilot.schemas import CopilotDiagnosis, DetectionResult, SeverityLevel

AgentMode = Literal["auto", "offline", "gemini", "openai"]

SYSTEM_PROMPT_PT = """Você é o Copiloto de Diagnóstico Operacional Offshore (3W Well Copilot).
Regras estritas de segurança operacional:
1. NUNCA invente procedimentos, seções de SOP ou leituras de sensores.
2. Toda ação recomendada DEVE estar ancorada em uma citação real retornada por `retrieve_operational_sop` ou `inspect_sensor_health` (ex.: `doc_id="SOP-08"`, `section="§3.2"`).
3. Se `instrumentation_valid` for `false` (canal crítico travado ou com >30% NaN conforme `SOP-00 §3.1`), priorize a verificação da instrumentação antes de qualquer manobra de válvula.
4. Para Classe 2 (`SOP-02 §3.2`), inclua SEMPRE a proibição de reabrir a DHSV sob alto diferencial de pressão (equalizar ΔP antes).
5. Para Classe 8 (`SOP-08 §3.2`), inclua SEMPRE o alerta crítico contra despressurização unilateral do plugue de hidrato (risco de efeito projétil).
Responda exclusivamente em JSON compatível com o schema `CopilotDiagnosis`.
"""


def _coerce_severity(raw_sev: str, instrumentation_valid: bool, is_open_world: bool) -> SeverityLevel:
    if is_open_world:
        return "HIGH"
    valid: dict[str, SeverityLevel] = {
        "NORMAL": "NORMAL",
        "LOW": "LOW",
        "MEDIUM": "MEDIUM",
        "HIGH": "HIGH",
        "CRITICAL": "CRITICAL",
    }
    sev = valid.get(raw_sev.upper(), "MEDIUM")
    if not instrumentation_valid and sev == "NORMAL":
        return "LOW"
    return sev


class WellDiagnosticCopilot:
    """Agente único de diagnóstico operacional com Hybrid RAG e guarda zero-alucinação."""

    def __init__(
        self,
        rag_index: HybridSOPIndex | None = None,
        registry: EventsRegistry | None = None,
        mode: AgentMode = "auto",
        model_name: str | None = None,
    ) -> None:
        self.registry = registry or load_registry()
        self.rag_index = rag_index or HybridSOPIndex(sops_dir=DEFAULT_SOPS_DIR)
        self.mode: AgentMode = mode
        self.model_name = model_name

    def should_invoke(self, detection: DetectionResult, force: bool = False) -> bool:
        """Garante que o Agente só roda em alarmes confirmados pelo Gate ISA-18.2 (ou `force=True`)."""
        return bool(force or detection.alarm_confirmed)

    def _resolve_backend(self) -> Literal["offline", "gemini", "openai"]:
        if self.mode == "offline":
            return "offline"
        if self.mode == "gemini":
            return "gemini" if os.getenv("GEMINI_API_KEY") else "offline"
        if self.mode == "openai":
            return "openai" if os.getenv("OPENAI_API_KEY") else "offline"
        # mode == "auto"
        if os.getenv("GEMINI_API_KEY"):
            try:
                import google.genai  # noqa: F401
                return "gemini"
            except ImportError:
                pass
        if os.getenv("OPENAI_API_KEY"):
            try:
                import openai  # noqa: F401
                return "openai"
            except ImportError:
                pass
        return "offline"

    def diagnose(self, detection: DetectionResult) -> CopilotDiagnosis:
        """Executa as ferramentas determinísticas + síntese (LLM ou fallback offline) + Compliance Guard."""
        health_info = inspect_sensor_health(detection, rag_index=self.rag_index)
        shap_info = explain_shap_signature(detection, registry=self.registry)

        target_cls = (
            None
            if (detection.is_open_world_unknown or detection.predicted_class <= 0)
            else detection.predicted_class
        )
        query_terms = " ".join(
            [
                str(shap_info["event_name_pt"]),
                str(detection.event_key),
                " ".join(shap_info["supporting_variables"]),
                "ações operacionais segurança restrições",
            ]
        )
        sop_hits = retrieve_operational_sop(
            rag_index=self.rag_index,
            query=query_terms,
            event_class=target_cls,
            top_k=6,
        )

        backend = self._resolve_backend()
        if backend in ("gemini", "openai"):
            try:
                llm_payload = self._synthesize_with_llm(
                    backend=backend,
                    detection=detection,
                    health_info=health_info,
                    shap_info=shap_info,
                    sop_hits=sop_hits,
                )
                return emit_diagnostic_report(llm_payload, rag_index=self.rag_index)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Síntese LLM falhou (%s); acionando fallback determinístico offline.",
                    exc,
                )

        offline_payload = self._synthesize_deterministic_offline(
            detection=detection,
            health_info=health_info,
            shap_info=shap_info,
            sop_hits=sop_hits,
        )
        return emit_diagnostic_report(offline_payload, rag_index=self.rag_index)

    def _synthesize_deterministic_offline(
        self,
        detection: DetectionResult,
        health_info: dict[str, Any],
        shap_info: dict[str, Any],
        sop_hits: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Síntese determinística estruturada baseada 100% nas saídas das ferramentas e SOPs."""
        inst_valid = bool(health_info["instrumentation_valid"])
        is_ow = bool(detection.is_open_world_unknown or detection.predicted_class < 0)
        ev_class: int | None = None if is_ow else int(detection.predicted_class)
        ev_name = str(shap_info["event_name_pt"])
        severity = _coerce_severity(str(shap_info["default_severity"]), inst_valid, is_ow)

        drivers_txt = "; ".join(shap_info["formatted_drivers"][:3]) or "sem desvios relevantes nos transdutores"
        actions: list[str] = []
        warnings: list[str] = []
        citations: list[dict[str, str]] = []
        seen_cits: set[tuple[str, str]] = set()

        def _add_cit(doc_id: str, section: str, excerpt: str) -> None:
            key = (doc_id, section)
            if key not in seen_cits:
                seen_cits.add(key)
                citations.append({"doc_id": doc_id, "section": section, "excerpt": excerpt})

        # 1. Triagem de instrumentação degradada (SOP-00)
        if not inst_valid:
            for ref in health_info["sop00_references"]:
                _add_cit(ref["doc_id"], ref["section"], ref["excerpt"])
            bad_tags = sorted(
                set(health_info["frozen_continuous_sensors"]) | set(health_info["high_missing_sensors"])
            )
            warnings.append(
                f"[SOP-00 §3.1] Instrumentação degradada detectada nos canais {bad_tags}; "
                "validar transdutores/comunicação SCADA antes de manobrar válvulas."
            )
            actions.append(
                f"[SOP-00 §3.1] Verificar integridade física e link SCADA dos sensores {bad_tags} "
                "antes de executar intervenção de bloqueio ou ajuste de choke."
            )

        # 2. Caso Open-World (anomalia fora das classes habilitadas no MVP)
        if is_ow:
            ch_32 = self.rag_index.get_chunk("SOP-00", "§3.2")
            ch_21 = self.rag_index.get_chunk("SOP-00", "§2.1")
            for ch in (ch_32, ch_21):
                if ch is not None:
                    _add_cit(ch.doc_id, ch.section, ch.excerpt)
            summary = (
                f"Desvio operacional não catalogado no escopo ativo detectado no poço {detection.well_id} "
                f"(entropia={detection.entropy:.2f}, confiança máxima={detection.confidence:.1%}). "
                f"Principais variáveis em excursão: {drivers_txt}."
            )
            actions.append(
                "[SOP-00 §3.2] Realizar verificação cruzada redundante entre transdutores de fundo, ANM e "
                "superfície e escalar imediatamente para a Engenharia de Garantia de Escoamento / Elevação."
            )
            warnings.append(
                "[SOP-00 §3.2] Assinatura fora das classes ativas do catálogo atual (Open-World): "
                "não aplicar manobra automática padronizada sem inspeção humana das curvas."
            )
            return {
                "well_id": detection.well_id,
                "timestamp": detection.window_end,
                "event_class": None,
                "event_name_pt": ev_name,
                "severity": severity,
                "instrumentation_valid": inst_valid,
                "summary": summary,
                "supporting_variables": list(shap_info["supporting_variables"]),
                "recommended_actions": actions,
                "safety_warnings": warnings,
                "citations": citations,
            }

        # 3. Operação Normal (Classe 0)
        if ev_class == 0:
            for ref in health_info["sop00_references"]:
                _add_cit(ref["doc_id"], ref["section"], ref["excerpt"])
            summary = (
                f"Poço {detection.well_id} em Operação Normal estacionária "
                f"(confiança={detection.confidence:.1%}, entropia={detection.entropy:.2f})."
            )
            if not actions:
                actions.append(
                    "[SOP-00 §2.2] Manter monitoramento contínuo a 1 Hz respeitando a distinção "
                    "valve-aware para estados discretos ESTADO-*."
                )
            return {
                "well_id": detection.well_id,
                "timestamp": detection.window_end,
                "event_class": 0,
                "event_name_pt": ev_name,
                "severity": severity,
                "instrumentation_valid": inst_valid,
                "summary": summary,
                "supporting_variables": list(shap_info["supporting_variables"]),
                "recommended_actions": actions,
                "safety_warnings": warnings,
                "citations": citations,
            }

        # 4. Falha Catalogada Confirmada (Classes 1..9 — extensível automaticamente a novos SOPs!)
        class_chunks = [
            ch for ch in self.rag_index.chunks if ch.event_class == ev_class
        ]
        # Usa os chunks recuperados pelo Hybrid RAG priorizando seções de ação/restrição, complementando com o SOP da classe
        ordered_candidates = [
            self.rag_index.get_chunk(h["doc_id"], h["section"]) for h in sop_hits
        ] + class_chunks
        seen_clauses: set[tuple[str, str]] = set()

        for ch in ordered_candidates:
            if ch is None or ch.event_class != ev_class:
                continue
            clause_key = (ch.doc_id, ch.section)
            if clause_key in seen_clauses:
                continue
            seen_clauses.add(clause_key)

            clean_excerpt = (
                ch.excerpt.replace("$\\Delta P$", "ΔP")
                .replace("$\\sigma^2 = 0$", "σ² = 0")
                .replace("*", "")
                .replace("`", "")
            )
            title_low = ch.section_title.lower()
            is_action_sec = any(k in title_low for k in ("ações", "acoes", "resposta", "mitigação", "recomendadas", "imediatas"))
            is_safety_clause = any(
                k in clean_excerpt.lower()
                for k in ("proibido", "alerta crítico", "nunca despressurizar", "projétil", "slamming")
            )
            if is_safety_clause:
                warnings.append(f"[{ch.doc_id} {ch.section}] {clean_excerpt}")
                _add_cit(ch.doc_id, ch.section, clean_excerpt)
            elif is_action_sec:
                actions.append(f"[{ch.doc_id} {ch.section}] {clean_excerpt}")
                _add_cit(ch.doc_id, ch.section, clean_excerpt)
            elif len(citations) < 2:
                # Inclui também 1 citação da assinatura física (§1.x) que sustenta o diagnóstico
                _add_cit(ch.doc_id, ch.section, clean_excerpt)

        if not actions and sop_hits:
            top_hit = sop_hits[0]
            actions.append(f"[{top_hit['doc_id']} {top_hit['section']}] {top_hit['excerpt']}")
            _add_cit(top_hit["doc_id"], top_hit["section"], top_hit["excerpt"])

        summary = (
            f"Diagnóstico confirmado para {detection.well_id}: {ev_name} (Classe {ev_class}, "
            f"confiança={detection.confidence:.1%}, entropia={detection.entropy:.2f}). "
            f"Evidências físicas TreeSHAP: {drivers_txt}."
        )

        return {
            "well_id": detection.well_id,
            "timestamp": detection.window_end,
            "event_class": ev_class,
            "event_name_pt": ev_name,
            "severity": severity,
            "instrumentation_valid": inst_valid,
            "summary": summary,
            "supporting_variables": list(shap_info["supporting_variables"]),
            "recommended_actions": actions,
            "safety_warnings": warnings,
            "citations": citations,
        }

    def _synthesize_with_llm(
        self,
        backend: Literal["gemini", "openai"],
        detection: DetectionResult,
        health_info: dict[str, Any],
        shap_info: dict[str, Any],
        sop_hits: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Síntese estruturada via Gemini ou OpenAI ancorada no contexto recuperado pelas ferramentas."""
        context_bundle = {
            "well_id": detection.well_id,
            "timestamp": detection.window_end.isoformat(),
            "predicted_class": None if detection.is_open_world_unknown else detection.predicted_class,
            "confidence": detection.confidence,
            "entropy": detection.entropy,
            "is_open_world_unknown": detection.is_open_world_unknown,
            "tool_inspect_sensor_health": health_info,
            "tool_explain_shap_signature": shap_info,
            "tool_retrieve_operational_sop": sop_hits,
        }
        user_prompt = (
            "Gere o objeto JSON `CopilotDiagnosis` estritamente ancorado nas saídas das ferramentas abaixo:\n"
            + json.dumps(context_bundle, ensure_ascii=False, indent=2)
        )

        if backend == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            resp = client.models.generate_content(
                model=self.model_name or "gemini-2.5-flash",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT_PT,
                    response_mime_type="application/json",
                    response_schema=CopilotDiagnosis,
                    temperature=0.0,
                ),
            )
            return json.loads(resp.text or "{}")

        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        completion = client.beta.chat.completions.parse(
            model=self.model_name or "gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_PT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=CopilotDiagnosis,
            temperature=0.0,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError("OpenAI retornou resposta vazia.")
        return parsed.model_dump(mode="json")
