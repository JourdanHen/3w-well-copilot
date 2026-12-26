# Definição Consolidada do Projeto — Copiloto de Diagnóstico Offshore (3W v2.0.0)

> Documento de arquitetura e engenharia evoluído a partir da [proposta original](references/proposta_original.md), alinhado ao **3W Dataset v2.0.0** (*Nature Scientific Data*, 2026) e ao **3W Toolkit v3.4.1** (Petrobras + UFRJ).

---

## 1. Tese de Engenharia: Por que separar ML Clássico de IA Agêntica?

Em salas de controle de produção offshore, variáveis de processo a `1 Hz` (`P-PDG`, `T-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, estados de válvulas `ESTADO-*`) são ruidosas, incompletas (`NaN`) e sujeitas a travamentos de instrumentação.

* **O que LLMs fazem mal:** inferência numérica contínua a `1 Hz` em séries multivariadas (alta latência, custo proibitivo de tokens e risco de alucinação numérica).
* **O que ML clássico isolado faz mal:** um simples código `Classe 8 (p = 0.89)` não diz ao operador se o sinal está íntegro, quais variáveis físicas sustentam o alarme nem qual manobra do Procedimento Operacional Padrão (SOP) deve ser executada primeiro.

**A solução deste projeto separa estritamente cálculo determinístico de raciocínio contextual:**
1. **Caminho crítico matemático (Camadas 1 e 2):** limpeza *valve-aware*, extração de features em janela deslizante, classificação supervisionada (`LightGBM` / `XGBoost`), atribuição local exata via **TreeSHAP** e máquina de estados de alarme (**ISA-18.2**).
2. **Caminho cognitivo sob demanda (Camada 3):** **Single Agent + Tools + Hybrid RAG (BM25 + Vetorial)** acionado *apenas* na confirmação ou escalonamento de um alarme, gerando diagnóstico auditável com citação literal dos SOPs.

---

## 2. Arquitetura Aprimorada (4 Camadas + Gate ISA-18.2)

```
[Parquet 3W v2.0.0 @ 1 Hz]
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ CAMADA 1 — Simulador de Telemetria (Replay Engine)           │
│ • Streaming causal em janelas deslizantes (ex.: 180s / 15s)  │
│ • Suporte a instâncias WELL-*, SIMULATED_* e DRAWN_*         │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ CAMADA 2 — Motor de Detecção & Qualidade de Sinal            │
│ • Valve-Aware Sanity Check (separa 18 sensores contínuos de  │
│   9 estados discretos ESTADO-* para não acusar falso freeze) │
│ • Features estatísticas, derivadas (inclinação) e wavelets   │
│ • Classificador LightGBM/XGBoost + TreeSHAP (top-k drivers)  │
│ • Gate de Alarme ISA-18.2 (confirmação k-de-n, histerese,    │
│   cooldown e detecção Open-World para anomalias inéditas)    │
└──────────────────────────────┬───────────────────────────────┘
                               │ Dispara SOMENTE em alarme confirmado
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ CAMADA 3 — Agente de Diagnóstico + Hybrid RAG                │
│ • Tool Calling tipado (Pydantic v2):                         │
│   1. inspect_sensor_health()   3. retrieve_operational_sop() │
│   2. explain_shap_signature()  4. emit_diagnostic_report()   │
│ • Hybrid Retrieval (BM25 exato p/ tags + busca semântica)    │
│ • Compliance Guard: proibição de recomendações sem citação   │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ CAMADA 4 — Painel de Sala de Controle (FastAPI + React/Vite) │
│ • Curvas multivariadas sincronizadas + onset transiente      │
│ • Painel de atribuição física (SHAP) e integridade de sensor │
│ • Card estruturado do Copiloto (Severidade + Ações + Fonte)  │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Sete Diferenciais Técnicos Incorporados desde a Fundação

1. **Catálogo Declarativo Extensível (`configs/events_registry.yaml`):**
   Nenhuma classe é *hardcoded*. O MVP inicia com **Operação Normal (0)** + **4 eventos críticos (1, 2, 3 e 8)**, mas as demais classes do 3W v2.0.0 (**4, 5, 6, 7 e 9**) já estão mapeadas no registro para ativação incremental (*plug-and-play*).
2. **Limpeza *Valve-Aware* (Integração com `ThreeWToolkit` v3.4.1):**
   Válvulas discretas (`ESTADO-DHSV`, `ESTADO-M1`, `ESTADO-W1`, etc.) permanecem legitimamente em `1.0` ou `0.0` por horas. A checagem de *frozen sensor* aplica variância zero apenas às **18 variáveis físicas contínuas**, eliminando falsos alertas de falha de instrumentação.
3. **Tratamento Explícito do Período Transiente (`TRANSIENT_OFFSET = 100`):**
   No 3W v2.0.0, os eventos `1, 2, 5, 6, 7, 8 e 9` possuem fase transiente rotulada como `classe + 100` (`101`, `102`, `108`...). O benchmark mede não apenas `Macro-F1`, mas o **Lead Time de Detecção Precoce** (quantos segundos antes do regime estacionário da falha o detector alerta o operador) e métricas suaves temporais (**SoftED**).
4. **Split Anti-Leakage por Poço/Instância e Estratégia *Sim-to-Real*:**
   Janelas de um mesmo arquivo `.parquet` ou mesmo poço no mesmo evento nunca são divididas entre treino e teste. Para classes com poucas ocorrências reais (como **Classe 1 — BSW**, que possui apenas **4 instâncias reais** e **114 simuladas** no 3W v2.0.0), o pipeline suporta treino híbrido (`SIMULATED_*` + `WELL-*` de treino) com validação estrita em poços reais retidos (*held-out real wells*).
5. **Gate de Alarme Racionalizado (Norma `ISA-18.2`):**
   Filtro *k-de-n* janelas consecutivas com histerese e *cooldown* entre a Camada 2 e a Camada 3, evitando *alarm chattering* na tela do operador e chamadas redundantes à API de LLM.
6. **Explicabilidade Determinística (`TreeSHAP`) como Evidência do Agente:**
   O Agente de IA recebe os *top-k* sensores mais influentes calculados matematicamente pelo `TreeSHAP` junto às taxas reais de variação ($\Delta P/\Delta t$, $\Delta T/\Delta t$), impedindo que o LLM "adivinhe" a causa física.
7. **Guarda de Mundo Aberto (*Open-World Guard*):**
   Quando o poço desvia da Classe 0 (Normal), mas a distribuição de probabilidades apresenta alta entropia (nenhuma classe conhecida domina), o sistema emite **"Anomalia Não Catalogada — Verificar Engenharia"**, preparando a transição suave do MVP (4 falhas) para todas as 9 falhas e eventos inéditos.

---

## 4. Plano de Evolução de Escopo (MVP → Cobertura Completa 3W)

| Fase | Classes Ativas | Foco de Engenharia |
| :--- | :--- | :--- |
| **Fase 1 (MVP)** | `0` (Normal), `1` (BSW), `2` (DHSV), `3` (Golfada Severa), `8` (Hidrato Linha Produção) | Pipeline ponta a ponta (4 camadas), split anti-leakage, TreeSHAP, Gate ISA-18.2, 5 SOPs no RAG e UI demonstrável. |
| **Fase 2 (Expansão Flow Assurance)** | `+ 4` (Instabilidade), `+ 6` (Restrição PCK), `+ 7` (Incrustação PCK), `+ 9` (Hidrato Linha Serviço) | Diferenciação fina entre hidrato produção vs. serviço e restrição rápida vs. incrustação lenta no choke (`PCK`). |
| **Fase 3 (Cobertura Total + Open-World)** | `+ 5` (Perda Rápida de Produtividade) + Detector *Open-World* calibrado | Cobertura integral das 10 classes (`0..9`) do 3W v2.0.0 + benchmark comparativo completo contra a literatura. |
