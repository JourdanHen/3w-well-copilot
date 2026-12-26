---
doc_id: SOP-03
event_class: 3
transient_class: null
event_key: SEVERE_SLUGGING
domain: Flow Assurance
primary_tags: [P-TPT, P-MON-CKP, P-JUS-CKP, T-JUS-CKP, P-PDG, ABER-CKP]
version: "1.0"
---

# SOP-03 — Diagnóstico e Mitigação de Golfada Severa / Severe Slugging (Classe 3)

## 1. Assinatura Física nos Sensores
A Golfada Severa é um regime cíclico hidrodinâmico no conjunto *flowline-riser* submarino composto por 4 estágios repetitivos (bloqueio líquido na base do riser, compressão de gás a montante, produção de golfada líquida e *gas blowdown* violento):
- **1.1 Oscilação Periódica de Alta Amplitude:** Ciclos regulares e pronunciados (dente-de-serra / senoidais assimétricos) em `P-TPT`, `P-MON-CKP` e `T-JUS-CKP` (e reflexo amortecido em `P-PDG`).
- **1.2 Ausência de Rótulo Transiente Separado:** Diferente de falhas progressivas de obstrução, a classe 3 no protocolo 3W manifesta-se diretamente pelo padrão oscilatório sustentado.

## 2. Riscos Operacionais
Sobrecarga de nível e pressão nos separadores primários de superfície (*high-level trip* da planta de processo), fadiga mecânica em risers/suportes e perda severa de produção média.

## 3. Critérios de Severidade
- **Médio:** Oscilação cíclica incipiente com amplitude de `P-MON-CKP` < 15% da pressão média operacional.
- **Alto / Crítico:** Amplitude pico-a-pico elevada em `P-MON-CKP` e `P-TPT` com picos rápidos de vazão/temperatura em `T-JUS-CKP` ameaçando desarme (*trip*) do separador de produção na UEP.

## 4. Ações Operacionais Recomendadas
- **4.1 [SOP-03 §4.1]** Aplicar *choking* controlado na superfície: reduzir gradualmente a abertura do choke de produção (`ABER-CKP`) em pequenos incrementos para adicionar contrapressão estabilizadora no topo do riser, monitorando a atenuação da amplitude de `P-MON-CKP` e `P-TPT`.
- **4.2 [SOP-03 §4.2]** Caso a UEP disponha de controle ativo anti-golfada (*Active Slug Control* em malha fechada sobre `P-TPT` ou `P-PDG`), verificar se a malha foi passada para manual e restabelecer o modo automático com *setpoint* validado.
- **4.3 [SOP-03 §4.3]** Em poços equipados com *Gas Lift* (`QGL`), consultar a Engenharia de Garantia de Escoamento antes de elevar indiscriminadamente `QGL`, avaliando o mapa de estabilidade do riser para deslocar o ponto de operação para fora do envelope de golfada severa.
