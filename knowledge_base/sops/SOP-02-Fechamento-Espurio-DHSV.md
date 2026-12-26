---
doc_id: SOP-02
event_class: 2
transient_class: 102
event_key: SPURIOUS_CLOSURE_OF_DHSV
domain: Well Integrity
primary_tags: [ESTADO-DHSV, P-PDG, P-TPT, T-TPT, P-MON-CKP]
version: "1.0"
---

# SOP-02 — Diagnóstico e Resposta a Fechamento Espúrio de DHSV (Classe 2 / Transiente 102)

## 1. Assinatura Física nos Sensores
A *Downhole Safety Valve* (DHSV) é uma barreira crítica de segurança de subsuperfície do tipo *fail-safe close* (mantida aberta por pressão hidráulica de linha de controle):
- **1.1 Sinal de Estado (`ESTADO-DHSV`):** Transição de `1.0` (aberta) para `0.5` (em trânsito) ou `0.0` (fechada) sem comando de *shutdown* operacional. *(Atenção: em falhas mecânicas ou perda parcial de leitura, a assinatura hidráulica nos transdutores prevalece).*
- **1.2 Pressurização de Fundo (`P-PDG`):** Subida rápida (*pressure build-up*) a montante da DHSV devido ao bloqueio súbito do fluxo vindo do reservatório.
- **1.3 Despressurização e Resfriamento a Jusante (`P-TPT`, `P-MON-CKP`, `T-TPT`):** Queda acentuada de pressão na ANM e a montante do choke de superfície, acompanhada de queda gradual de temperatura `T-TPT` pela interrupção do aporte térmico do reservatório.

## 2. Critérios de Severidade
- **Crítico (Imediato):** Todo fechamento não comandado de DHSV impacta diretamente a produção e a integridade da barreira de segurança de subsuperfície, além de expor a linha submarina estagnada e em resfriamento ao envelope de formação de hidrato.

## 3. Ações Operacionais Imediatas
- **3.1 [SOP-02 §3.1]** Verificar imediatamente no painel da Unidade Hidráulica de Controle (HPU / UCH) a pressão da linha de controle hidráulico da DHSV para identificar vazamento, desarme espúrio de piloto ou perda de suprimento hidráulico.
- **3.2 [SOP-02 §3.2]** **PROIBIDO** tentar reabrir a DHSV sob alto diferencial de pressão ($\Delta P$ excessivo entre `P-PDG` e a coluna acima da válvula), sob risco de dano mecânico severo à sede/flapper da válvula (*slamming/erosão*). Equalizar pressões conforme procedimento específico do poço antes de qualquer tentativa autorizada de reabertura.
- **3.3 [SOP-02 §3.3]** Avaliar imediatamente o tempo de resfriamento (*cooldown time / no-touch time*) da linha de produção a partir de `T-TPT` e `P-TPT` para iniciar proteção contra hidrato (injeção de inibidor termodinâmico MEG/etanol ou despressurização planejada) caso a parada se prolongue.
- **3.4 [SOP-02 §3.4]** Acionar a equipe de Integridade de Poço (*Well Integrity*) para registro da ocorrência (ISO 14224) e investigação da causa raiz antes do retorno à operação.
