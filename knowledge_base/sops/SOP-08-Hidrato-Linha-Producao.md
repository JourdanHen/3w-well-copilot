---
doc_id: SOP-08
event_class: 8
transient_class: 108
event_key: HYDRATE_IN_PRODUCTION_LINE
domain: Flow Assurance
primary_tags: [P-TPT, T-TPT, P-MON-CKP, T-MON-CKP, P-PDG]
version: "1.0"
---

# SOP-08 — Diagnóstico e Resposta a Hidrato na Linha de Produção (Classe 8 / Transiente 108)

## 1. Assinatura Física nos Sensores
Hidratos de gás são sólidos cristalinos (semelhantes a gelo) formados por água livre e hidrocarbonetos leves sob **alta pressão e baixa temperatura** submarina (`4 °C` no leito marinho):
- **1.1 Divergência de Pressão Montante vs. Jusante:** A restrição progressiva na linha submarina eleva a pressão a montante do bloqueio (`P-PDG` e/ou `P-TPT`, dependendo da localização axial do plugue) enquanto a pressão de chegada na plataforma (`P-MON-CKP`) cai continuamente.
- **1.2 Assinatura Termodinâmica (Joule-Thomson):** Queda de temperatura a jusante da restrição (`T-MON-CKP` / `T-TPT`) provocada pela expansão do gás através do estrangulamento parcial e pela redução da vazão mássica quente vinda do reservatório.

## 2. Critérios de Severidade
- **Alto (Fase Transiente 108 — Restrição Parcial):** Divergência crescente entre `P-TPT` e `P-MON-CKP` ainda com escoamento residual (janela crítica de ouro para intervenção química antes do bloqueio total!).
- **Crítico (Classe 8 — Bloqueio Consolidado):** Queda severa de `P-MON-CKP` e estagnação de fluxo com `P-TPT` / `P-PDG` elevados.

## 3. Ações Operacionais Imediatas e Restrições Críticas de Segurança
- **3.1 [SOP-08 §3.1]** Na fase transiente (restrição parcial com fluxo presente), iniciar ou maximizar imediatamente a injeção de inibidor termodinâmico de hidrato (etanol ou MEG — monoetilenoglicol) no ponto de injeção submarino (ANM/manifold) a montante da restrição.
- **3.2 [SOP-08 §3.2] ALERTA CRÍTICO DE SEGURANÇA:** Caso o bloqueio total da linha já esteja estabelecido, **NUNCA despressurizar bruscamente apenas um lado do plugue de hidrato** mantendo alta pressão do outro lado! O diferencial de pressão desprende o plugue sólido em alta velocidade como um **projétil** dentro da tubulação/riser, podendo causar ruptura catastrófica e perda de contenção.
- **3.3 [SOP-08 §3.3]** Para remediação de bloqueio consolidado, acionar obrigatoriamente a Engenharia de Garantia de Escoamento (*Flow Assurance*) para plano formal de **despressurização bilateral simétrica** ou aquecimento/circulação controlada via linha de serviço (`PXO`/`XO`).
