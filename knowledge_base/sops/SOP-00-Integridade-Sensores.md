---
doc_id: SOP-00
event_class: null
event_key: SENSOR_INTEGRITY_TRIAGE
domain: Instrumentation & SCADA
primary_tags: [P-PDG, T-PDG, P-TPT, T-TPT, P-MON-CKP, ESTADO-DHSV]
version: "1.0"
---

# SOP-00 — Triagem de Integridade de Sensores e Validação de Alarmes

## 1. Objetivo
Estabelecer a verificação obrigatória de qualidade de telemetria antes de confirmar qualquer alarme operacional em poços produtores offshore monitorados a `1 Hz`.

## 2. Regra de Distinção: Sensores Contínuos vs. Estados de Válvulas (Valve-Aware)
- **2.1 Sensores Físicos Contínuos (`P-*`, `PT-P`, `T-*`, `Q*`, `ABER-*`):** Devem apresentar microvariação natural de processo. Variância exatamente zero ($\sigma^2 = 0$) por mais de `60 s` consecutivos em canal ativo caracteriza **Sensor Travado (*Frozen Sensor*)** ou congelamento de comunicação no gateway SCADA/SDCD.
- **2.2 Estados Discretos de Válvulas (`ESTADO-DHSV`, `ESTADO-M1`, `ESTADO-M2`, `ESTADO-W1`, `ESTADO-W2`, `ESTADO-SDV-P`, `ESTADO-SDV-GL`, `ESTADO-XO`, `ESTADO-PXO`):** Assumem valores discretos `{0.0, 0.5, 1.0}` e **permanecem constantes legitimamente** durante operação normal. Variância zero nestes canais **não** indica falha de sensor.

## 3. Critérios de Descarte ou Rebaixamento de Alarme
- **3.1 Perda de Canal (`Missing Values` > 30% na janela de 180s):** Marcar canal afetado como `DEGRADED`. Se o canal ausente for o principal driver SHAP da anomalia, rebaixar status para `VERIFICAR INSTRUMENTAÇÃO` antes de manobrar válvulas.
- **3.2 Degrau Não-Físico Isolado:** Variação instantânea em `1 s` em apenas um transdutor (`P-TPT`) sem resposta termodinâmica correlacionada nos sensores adjacentes (`T-TPT`, `P-PDG`, `P-MON-CKP`) indica falha elétrica/transdutor e exige confirmação cruzada redundante.
