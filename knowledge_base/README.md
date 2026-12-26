# Base de Conhecimento Técnico (RAG) — Procedimentos Operacionais Padrão (SOPs)

Esta pasta armazena os documentos normativos e procedimentos operacionais utilizados pelo **Agente de Diagnóstico (Camada 3)** via **Hybrid Retrieval (BM25 + Busca Semântica)**.

## Convenções para Chunking Structure-Aware e Expansão de Classes

Cada documento `.md` em `sops/` possui:
1. **Frontmatter YAML estruturado** (`doc_id`, `event_class`, `event_key`, `domain`, `primary_tags`, `version`) para filtragem determinística de metadados (*metadata filtering*) antes/durante o retrieval.
2. **Seções padronizadas (`## 1. Assinatura Física`, `## 2. Verificação de Integridade de Instrumentação`, `## 3. Critérios de Severidade`, `## 4. Ações Operacionais Imediatas`, `## 5. Escalonamento e Restrições de Segurança`)** para que cada *chunk* preserve o cabeçalho hierárquico e permita citações rastreáveis (`[SOP-08 §4.1]`).

### Como adicionar uma nova classe do 3W (ex.: Classes 4, 5, 6, 7 ou 9)
1. Copie `sops/_TEMPLATE-SOP-Nova-Classe.md` para `sops/SOP-0X-<Nome>.md`.
2. Preencha as assinaturas nos sensores correspondentes do `dataset.ini` e as manobras recomendadas.
3. Ative `enabled: true` e referencie `sop_file` em [`configs/events_registry.yaml`](../configs/events_registry.yaml).
