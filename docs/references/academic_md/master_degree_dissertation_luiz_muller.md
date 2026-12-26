---
title: "Proposição de metodologia baseada em confiabilidade para gerenciamento da integridade de poços em produção"
author: "Luiz Müller"
advisor: "Prof. Dr. Marcelo Ramos Martins"
year: 2021
institution: "Universidade de São Paulo (USP) — Escola Politécnica, Departamento de Engenharia Naval e Oceânica"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 94
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_luiz_muller.pdf"
classes_3w_covered: []
variables_3w_used: []
models_evaluated: ["Reliability Block Diagram (RBD)", "Abraham Disjoint Path-Sets", "Bayesian Reliability Updating", "Exponential & Weibull Failure Models", "Test Coverage & Test-Induced Damage Sensitivity"]
relevant_project_layers: ["detection", "agent_rag", "ui"]
---

# Proposição de metodologia baseada em confiabilidade para gerenciamento da integridade de poços em produção

**Ficha Técnica Resumida**
- **Autor:** Luiz Müller (Dissertação de Mestrado — Versão Corrigida, 2021).
- **Orientador:** Prof. Dr. Marcelo Ramos Martins (LabRisco/USP).
- **Instituição:** Escola Politécnica da Universidade de São Paulo (EPUSP), Departamento de Engenharia Naval e Oceânica.
- **Relação com o Projeto 3W:** **Não utiliza as séries temporais do dataset 3W** — o autor cita explicitamente Vargas et al. (2019) na p. 34 para delimitar o escopo: enquanto o 3W trata de eventos operacionais ligados a *perda de produção / flow assurance*, esta dissertação modela quantitativamente a **integridade de poço (perda de contenção para o meio externo)** dos elementos de barreira mecânica presentes nos poços submarinos do Pré-Sal brasileiro (incluindo DHSV/SSSV, VGL/GLV, M1, M2, W1, W2, XO, AI, S1, S2, Packer, Coluna e Casing).
- **Diferencial Técnico:** Fornece código completo em Python 3 (Apêndice, p. 84–94) implementando o algoritmo de Abraham (1979) para transformar os 29 *path-sets* mínimos do poço em produtos disjuntos e calcular prazos máximos de intervenção (em meses) via atualização Bayesiana após detecção de falhas.

---

## 1. Problema, Escopo e Contribuição Central

Após a publicação da **Resolução ANP nº 46/2016 (SGIP)**, que exige no mínimo **02 Conjuntos Solidários de Barreiras (CSB) independentes** (Primário e Secundário) durante todo o ciclo de vida de poços surgentes, operadores enfrentam um dilema prático quando uma falha ou atraso de teste ocorre em produção: *quanta redução de confiabilidade é aceitável, por quanto tempo o poço pode continuar operando em estado degradado (ALARP) e qual o ganho real de antecipar testes em outras barreiras?*

A dissertação resolve esse problema propondo uma **metodologia quantitativa estruturada em 9 etapas** baseada em **análise relativa de confiabilidade**:
1. Modela a arquitetura física do poço submarino do Pré-Sal (vida de projeto de **27 anos**) via Diagrama de Barreiras e **Diagrama de Blocos de Confiabilidade (RBD)** com **30 blocos / 33 modos de falha perigosos**.
2. Resolve exatamente a confiabilidade do sistema sem aproximação de eventos raros, convertendo **29 *path-sets* mínimos** em união de **produtos disjuntos** pelo algoritmo de Abraham (1979).
3. Atualiza a confiabilidade instantânea ao longo do tempo usando o **Teorema de Bayes** a cada evidência de sucesso ou falha em testes periódicos.
4. Estabelece um **Caso Base de referência** (todos os testes periódicos do plano de projeto aprovados com sucesso; probabilidade máxima aceita ao final de 27 anos = **0,59%**) e calcula objetivamente o **prazo máximo para intervenção com sonda (*workover*)** quando uma barreira falha (ex.: falha na DHSV ou comunicação coluna–anular na VGL) e o impacto mitigador de reduzir intervalos de teste (ex.: anual $\to$ trimestral).

*Nota sobre instâncias:* Não utiliza instâncias `WELL`, `SIMULATED` ou `DRAWN` do 3W; utiliza dados genéricos consolidados de taxas de falha da indústria (**OREDA 2015**, **WellMaster RMS Phase VI / Molnes & Strand 2009** e **Colombo et al. 2020**).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

Embora não processe séries temporais de sensores, o trabalho define com rigor normativo (NORSOK D-010, ISO 16530-1, ISO 14224, SGIP/ANP) a **topologia física de contenção e os caminhos de vazamento** de um poço submarino equipado com Árvore de Natal Molhada (ANM) e elevação por *gas lift* (que é exatamente o tipo de poço refletido nas variáveis do 3W v2.0.0):

### 2.1 Caminhos de Vazamento e Envelopes de Barreiras (CSBs)
* Dos 4 caminhos clássicos (Coluna, Anular-A, Anulares Externos, Rocha), a metodologia modela **Coluna**, **Anular-A** e suas **interligações** (por serem os únicos passíveis de teste/inspeção durante a produção).
* **CSB Primário** (mais próximo ao reservatório): Obturador de Produção (`PKR`), Coluna abaixo da DHSV (`TubBelow`), Válvula de Segurança de Subsuperfície (`SSSV` / `DHSV`) e Válvula de Gas Lift (`GLV`/`VGL`).
* **CSB Secundário**: Revestimento de Produção (`Casing`), Conjunto de Vedação Universal (`Packoff/CVU`), Interface Cabeça de Poço/BAP (`WH`), Suspensor de Coluna (`TH`, `TH_Anu`, `TH_Tub`), Interface ANM/BAP (`XMT`), e válvulas da ANM (`M1`, `W1`, `M2`, `AI`, `W2`, `XO`).
* **Redundâncias:** Válvulas adicionais da ANM (`W1`/`S1`, `W2`/`S2`, `XO`) fornecem caminhos paralelos além dos 2 CSBs mínimos. Para haver perda de contenção externa, são necessárias no mínimo **duas falhas simultâneas** (ex.: `SCSSV_FTC` + `M1_EL`, ou `PKR_LAP` + `Packoff_EL`).

### 2.2 Modos de Falha Perigosos vs. Seguros (Ponte Direta com Eventos do 3W)
* **Modos Seguros (*Safe Failures* — fora do escopo de contenção, mas centrais no 3W):** Modos do OREDA como `FTO` (*Fail to Open*), `PLU` (*Plugged/Choked*) e **`SPO` (*Spurious Operation* — fechamento espúrio, como a Classe 2 do 3W!)** mantêm a válvula fechada (posição segura de contenção), impactando a **produção**, não a contenção ambiental.
* **Modos Perigosos (*Dangerous Failures* — foco da dissertação):**
  - `FTC` (*Fail to Close*): válvula falha em fechar sob demanda (`SSSV`, `M1`, `W1`, `M2`, `AI`, `W2`, `XO`).
  - `LCP` (*Leakage in Closed Position*): passagem de fluido mesmo fechada (`GLV`, `SSSV`, válvulas da ANM).
  - `TAC` (*Tubing-Annulus Leak*): comunicação coluna–anular (`TubBelow`, `TubAbove`).
  - `LAP` (*Leakage Across Packer*): passagem pelo packer (`PKR`).
  - `EL` (*External Leakage*) e `IL` (*Internal Leakage*).
* **Premissa de Detectabilidade:** Todos os 33 modos de falha perigosos são modelados como **falhas não detectáveis continuamente (*undetected failures*)** em poços submarinos profundos — ou seja, grandes faixas de vazamentos internos/externos só são reveladas em **testes periódicos de pressão/estanqueidade/funcionais ou inspeção visual por ROV**, não pelos sensores operacionais padrão.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

*Por ser um trabalho de engenharia de confiabilidade analítica/probabilística (e não de séries temporais), não há limpeza de `NaN` nem janelamento deslizante de sensores. O equivalente metodológico são as 9 etapas de modelagem e atualização temporal:*

1. **Discretização Temporal:** Simulação diária ao longo de $T = 27 \text{ anos} \times 365 = 9.855 \text{ dias}$ (`t = np.arange(0, Dias_Projeto, 1)`).
2. **Parâmetros de Entrada (Planilha `Confiabilidade.xlsx` + Código Python):** Recebe datas de conclusão da completação, fim de projeto, data de cálculo, data da perda de 2 CSBs, escalas $\alpha_i = 1/\lambda_i$ (dias/falha) e fator de forma $\beta_i$ (Weibull; $\beta=1$ para exponencial), além do histórico de resultados de testes (`sucesso`, `falho`, `novo`).
3. **Atualização Bayesiana Condicionada (Seção 3.8, Eq. 4):**
   Dado que um componente passou por teste bem-sucedido no instante $T_0$ (atingindo os critérios de aceitação da NORSOK D-010 / ISO 16530-1), sua confiabilidade condicionada para $t + T_0$ é atualizada por:
   $$R(t + T_0 \mid T_0) = \frac{R(t + T_0)}{R(T_0)}$$
   No caso exponencial sem memória ($\beta = 1$), isso zera a probabilidade acumulada de falha oculta nos componentes testados no instante do teste (efeito "dente de serra" na curva do sistema).
4. **Modelagem de Testes Não Perfeitos e Dano Induzido (Seção 5.3):**
   - **Test Coverage ($TC < 100\%$):** Separa a taxa de falha perigosa $\lambda$ em parcela detectável ($TC \cdot \lambda$, testada a cada $\tau$) e não detectável ($(1 - TC)\cdot \lambda$, acumulada por todo o tempo de missão $T$). Na simulação de sensibilidade: $TC = 95\%$ para testes de pressão/estanqueidade/funcionais e $TC = 80\%$ para inspeção visual com ROV.
   - **Degradação Induzida por Teste:** Sensibilidade assumindo aumento de **+5% na taxa de falha** a cada teste executado.
5. **Base Comparativa (Etapa 9):** Compara sempre a curva `CasoReal` contra o mínimo aceito do `CasoBase` (todos os testes executados no prazo e bem-sucedidos ao longo de 27 anos) e contra `CasoBase_CSBs` (apenas os 2 CSBs mínimos).

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Modelagem por Diagrama de Blocos (RBD) e Algoritmo de Abraham
* **RBD de 30 Blocos (Fig. 17):** Acopla modos de vazamento externo em bloco de produção `[W1_EL + S1_EL + 0.5*XO_EL]` e bloco anular `[W2_EL + S2_EL + 0.5*XO_EL]`. As válvulas `AI1` e `AI2` são agregadas no elemento único `AIs` porque são testadas simultaneamente.
* **Solução Exata via *Path-Sets* Disjuntos:**
  - Cálculo combinatório direto exigiria $2^{30}$ combinações; inclusão-exclusão direta nos **29 *path-sets* mínimos** exigiria $2^{28}$ termos.
  - O código Python (`compare(p, s)` + laço principal, p. 84–87) aplica o algoritmo de Abraham (1979) para transformar a matriz $S$ ($29 \times 31$) na matriz disjunta $D$, permitindo cálculo exato de:
    $$R_s(t) = \sum_{i=1}^{|D|} \left( \prod_{j : D_{ij}=1} R_j(t) \cdot \prod_{j : D_{ij}=-2} (1 - R_j(t)) \right)$$
  - Aproximação por eventos raros em *cut-sets* é explicitamente rejeitada porque a VGL (`GLV_LCP`) tem $\lambda = 10{,}152 \times 10^{-6}\text{ h}^{-1}$, resultando em confiabilidade de apenas ~77% em 3 anos (evento não raro!).

### 4.2 Taxas de Falha Utilizadas (Tabela 4, p. 62)
| Elemento | Modo de Falha | Taxa ($\text{falhas} / 10^6\text{ h}$) | Periodicidade Padrão (Tab. 5) | Fonte |
| :--- | :--- | :---: | :--- | :--- |
| `GLV` (VGL) | `LCP` | **10.152** | Anual (pressão) | Molnes & Strand (2009) |
| `TubBelow` (2 km) | `TAC` | 0.598 | Anual (pressão) | Molnes & Strand (2009) |
| `PKR` (Packer) | `LAP` | 0.077 | Anual (pressão) | Molnes & Strand (2009) |
| `SSSV` (DHSV) | `FTC` / `LCP` | **0.965 / 1.434** | Anual (funcional / estanqueidade) | Molnes & Strand (2009) |
| `TubAbove` (30 m) | `TAC` | 0.009 | Anual (pressão) | Molnes & Strand (2009) |
| `Casing` | `EL` | 0.082 | Somente workover (ou exposto) | Colombo et al. (2020) |
| `Packoff (CVU)` | `EL` | 0.060 | Somente workover | SINTEF / OREDA (2015) |
| `WH` / `XMT` | `EL` | 0.140 / 0.140 | Somente workover (WH exposto se TAC) | SINTEF (2015) |
| `TH` / `TH_Anu` / `TH_Tub` | `IL` | 0.050 cada | Somente workover | SINTEF (2015) |
| `M1`, `M2`, `AI` | `EL` / `FTC` / `LCP` | 0.01 / 0.11 / 0.19 | `EL` e `LCP` trienal; `FTC` anual | SINTEF (2015) |
| `W1`, `W2`, `XO` | `FTC` / `LCP` | 0.11 / 0.19 | `FTC` anual; `LCP` trienal | SINTEF (2015) |
| `EL1` / `EL2` (ANM) | `EL` | 0.025 / 0.025 | Trienal (inspeção visual ROV) | SINTEF (2015) |

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

*Métricas principais:* Probabilidade acumulada de perda de contenção $F_s(t) = 1 - R_s(t)$, Prazo máximo de intervenção (meses) e Prazo máximo para antecipação de testes (meses).

| Cenário Avaliado (Poço Exemplo Pré-Sal — 27 anos) | Prob. Perda de Contenção ($F_s$) | Prazo Máx. Intervenção / Ação | Observação Chave |
| :--- | :---: | :---: | :--- |
| **Projeto sem testes nem reparo** | **6.73%** (em 27 anos) | — | Alinhado com Colombo (2018), Fonseca (2012) e Mendes et al. (2016) |
| **Caso Base (testes anuais/trienais sempre OK)** | **0.59%** (máx. ao final de 27 anos) | Referência ALARP | Sobe lentamente por componentes não testados (Casing, CVU, WH, XMT, TH) |
| **Falha na DHSV (identificada no ano 3)** | Excede referência se não testar | Antecipar testes de M1/W1 em até **10.9 meses** | Antes previstos para 12 meses; modelo omite arrancamento externo da ANM |
| **Falha na VGL (`GLV_LCP` — ano 3)** | Abaixo de 0.59% no instante | **9.9 meses** até intervenção | Comunicação coluna–anular permite inspeção visual por ROV no `WH` |
| **Falha na VGL + testes trimestrais (3 em 3 meses OK)** | Mantida $\le 0.59\%$ | **17.8 meses** até intervenção (+79.8%) | Evidências positivas frequentes em outras barreiras estendem janela |
| **Sensibilidade: Testes imperfeitos ($TC = 95\% / 80\%$)** | **1.30%** (Caso Base em 27 anos) | Prazo estendido frente ao novo teto (1.3%) | Parcela $(1 - TC)\lambda$ não zera nos testes |
| **Sensibilidade: Dano induzido por teste (+5% em $\lambda$/teste)** | **1.80%** (Caso Base em 27 anos) | Prazo estendido frente ao novo teto (1.8%) | Mostra trade-off entre testar demais e degradar atuadores |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Para a Camada `detection` (Motor LightGBM / TreeSHAP / ISA-18.2)
* **Separação clara entre "Anomalia de Produção (3W)" e "Perda de Contenção (SGIP)":** A Classe 2 do 3W (fechamento espúrio de DHSV) corresponde ao modo `SPO` (*Spurious Operation*), que em termos de barreira de segurança coloca o poço em estado seguro, mas em termos operacionais exige intervenção de ciclagem. Já a falha `FTC` ou `LCP` da DHSV/VGL é uma falha **perigosa oculta** que frequentemente não gera assinatura óbvia em sensores de superfície até que outro componente seja testado. O copiloto nunca deve afirmar "integridade 100% garantida" apenas porque os sensores do 3W estão normais.
* **Prioridade de risco de componentes:** A taxa de falha de `GLV_LCP` ($10{,}152 \times 10^{-6}\text{ h}^{-1}$) é **~7× maior** que `SSSV_LCP` ($1{,}434$) e **~53× maior** que `LCP` das válvulas da ANM ($0{,}19$). Sistemas de detecção devem dar atenção especial a assinaturas de anular (`P-ANULAR`, `QGL`, `ABER-CKGL`) em poços com *gas lift*.
* **Limitação do modelo (sem causas comuns e sem eventos externos):** O modelo ignora *Common Cause Failures* (ex.: falha hidráulica comum afetando múltiplas válvulas da ANM) e choques externos (arraste de âncora, queda de objeto), subestimando a criticidade absoluta da DHSV.

### Para a Camada `agent_rag` (Agente RAG de SOPs e Gestão de Falhas)
* **Base normativa e lógica de decisão para o item 9.2.2.2 do SGIP:** Quando o motor de detecção aponta falha em uma válvula ou comunicação coluna–anular, o RAG deve poder consultar e explicar o conceito de **CSB Primário vs. Secundário**, **caminhos de vazamento**, **critérios de aceitação de testes** (NORSOK D-010 / ISO 16530-1 / NOG 117) e medidas mitigadoras como **redução do intervalo de testes das barreiras remanescentes** (ex.: passar de anual para trimestral, que estendeu o prazo de 9,9 para 17,8 meses no caso VGL) e verificação de corrosão no `Casing` caso haja fluido produzido no Anular-A.

### Para a Camada `ui` (UI de Sala de Controle)
* **Contexto de Barreiras & CSB ao lado do alarme:** Exibir na UI um esquemático simplificado indicando a qual CSB pertence o componente em alarme (ex.: `DHSV` = CSB Primário; `M1/W1` = CSB Secundário; `Choke/CKP` = controle operacional fora do CSB) ajuda o operador a distinguir imediatamente um evento de **produção/flow assurance** de um evento que **degrada uma barreira de segurança SGIP** e exige Gestão de Mudança / análise de prazo ALARP.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*Nota: A numeração impressa nas páginas coincide exatamente com as páginas do PDF (1 a 94).*

- **Páginas 1–13:** Pré-textuais (Capa, Ficha Catalográfica, Resumo/Abstract, Listas de Ilustrações/Tabelas/Siglas, Sumário).
- **Páginas 14–20:** **Capítulo 1 — Introdução** (Contexto histórico pós-Macondo/Frade, SGIP Resolução ANP 46/2016, Tabela 1 de incidentes no Brasil p. 16, Tabela 2 categorização NOG 117 p. 17, Objetivos e Justificativa).
- **Páginas 21–33:** **Capítulo 2 — Fundamentação Teórica** (Integridade de Poço p. 21; CSBs e barreiras passivas/ativas Fig. 1–4 p. 25–27; Engenharia de Confiabilidade, Curva da Banheira, Weibull e Teorema de Bayes p. 28–31; Validação de Modelos e Força do Conhecimento p. 32–33).
- **Páginas 34–51:** **Capítulo 3 — Metodologia** (Visão geral das 9 etapas Fig. 6 p. 35; Caminhos de vazamento p. 36; Esquemático p. 37; Modos de falha seguros vs. perigosos Fig. 9–10 p. 39–41; Diagrama de barreiras Fig. 11 p. 43; Seleção de técnica ISO TR 12489 Fig. 12 p. 44; Cut-sets/Path-sets disjuntos p. 46–48; Atualização Bayesiana, TC e Dano induzido p. 48–49; Base Comparativa p. 50–51).
- **Páginas 52–66:** **Capítulo 4 — Aplicação da Metodologia** (Poço exemplo Pré-Sal: caminhos Fig. 14 p. 52; Esquemático Fig. 15 p. 53; Tabela 3 com 33 modos de falha p. 55; Diagrama de Barreiras Fig. 16 p. 57; RBD de 30 blocos Fig. 17 p. 60; Taxas de falha OREDA/WellMaster Tab. 4 p. 62; Periodicidade de testes Tab. 5 p. 66).
- **Páginas 67–74:** **Capítulo 5 — Resultados Obtidos** (Caso Base 6,73% vs. 0,59% Fig. 18 p. 68; Falha DHSV Fig. 19 p. 69; Falha VGL 9,9 meses vs. trimestral 17,8 meses Fig. 20–21 p. 70–72; Flexibilização TC e dano induzido +5% Fig. 22–24 p. 72–74).
- **Páginas 75–76:** **Capítulo 6 — Conclusões e Recomendações para Trabalhos Futuros**.
- **Páginas 77–82:** **Referências**.
- **Páginas 83–94:** **Apêndice — Código Python 3** (Algoritmo de Abraham para *path-sets* disjuntos p. 84–87; Simulador de confiabilidade Weibull/Bayesiano + prazos de intervenção p. 88–94).
