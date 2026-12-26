---
doc_id: SOP-01
event_class: 1
transient_class: 101
event_key: ABRUPT_INCREASE_OF_BSW
domain: Reservoir & Flow Assurance
primary_tags: [P-PDG, P-TPT, T-TPT, P-MON-CKP]
version: "1.0"
---

# SOP-01 — Diagnóstico e Resposta a Aumento Súbito de BSW (Classe 1 / Transiente 101)

## 1. Assinatura Física nos Sensores
O aumento abrupto do *Basic Sediment and Water* (BSW — fração de água produzida) eleva a massa específica média da mistura multifásica na coluna de produção:
- **1.1 Gradiente Hidrostático:** Elevação progressiva do diferencial hidrostático entre o fundo do poço (`P-PDG`) e a árvore de natal molhada (`P-TPT`), reduzindo a pressão disponível na chegada (`P-TPT` e `P-MON-CKP`).
- **1.2 Perfil Térmico:** Possível alteração gradual em `T-TPT` devido à maior capacidade térmica específica da água em relação ao óleo/gás.

## 2. Verificação Cruzada (Diagnóstico Diferencial)
- **2.1 Contra Hidrato (SOP-08):** No aumento de BSW, não há resfriamento abrupto por expansão Joule-Thomson localizada na linha submarina nem bloqueio súbito de escoamento com descolamento severo entre `P-TPT` e `P-MON-CKP`.
- **2.2 Contra Fechamento de DHSV (SOP-02):** Confirmar que `ESTADO-DHSV = 1.0` e que não houve queda vertical instantânea de `P-TPT`.

## 3. Critérios de Severidade
- **Médio:** Incremento sustentado no gradiente `P-PDG - P-TPT` sem perda de surgência.
- **Alto/Crítico:** Queda acentuada de `P-MON-CKP` indicando risco de *loading* líquido (afogamento do poço) ou formação de emulsão severa / risco aumentado de hidrato a jusante pela maior fração de água livre.

## 4. Ações Operacionais Recomendadas
- **4.1 [SOP-01 §4.1]** Alinhar o poço para o separador de teste na UEP (Unidade Estacionária de Produção) ou coletar amostra física para confirmação laboratorial do teor de água (BSW).
- **4.2 [SOP-01 §4.2]** Em poços operados por *Gas Lift*, avaliar com a Engenharia de Elevação ajuste de injeção (`QGL` / `ABER-CKGL`) para compensar o peso hidrostático adicional da coluna e evitar afogamento.
- **4.3 [SOP-01 §4.3]** Monitorar envelope termodinâmico de hidrato na linha de produção (`P-TPT`, `T-TPT`), pois o aumento de água livre eleva o risco de obstrução (ver `SOP-08`) e incrustação inorgânica no choke (`PCK`).
