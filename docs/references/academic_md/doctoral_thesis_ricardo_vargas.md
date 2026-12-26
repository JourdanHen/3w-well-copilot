---
title: "Base de Dados e Benchmarks para Prognóstico de Anomalias em Sistemas de Elevação de Petróleo"
author: "Ricardo Emanuel Vaz Vargas"
advisor: "Prof. Dr. Evandro Ottoni Teatini Salles"
year: 2019
institution: "Universidade Federal do Espírito Santo (UFES) — Programa de Pós-Graduação em Engenharia Elétrica (PPGEE)"
degree_type: "doctoral_thesis"
original_language: "pt"
page_count: 75
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_ricardo_vargas.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["Decision Tree", "AdaBoost", "Random Forest", "Gradient Boosting", "Isolation Forest", "One-Class SVM (RBF, POLY, SIGMOID, LINEAR)", "Dummy"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Base de Dados e Benchmarks para Prognóstico de Anomalias em Sistemas de Elevação de Petróleo

**Ficha Técnica Resumida**
- **Autor:** Ricardo Emanuel Vaz Vargas (Engenheiro na Petrobras — UO-ES / Projeto MAE)
- **Orientador:** Prof. Dr. Evandro Ottoni Teatini Salles (UFES); apoio técnico de Prof. Dr. Celso José Munaro, Prof. Dr. Patrick Marques Ciarelli e Mario Campos (Petrobras)
- **Instituição / Programa:** UFES — PPGEE (Vitória, ES)
- **Tipo / Ano:** Tese de Doutorado em Engenharia Elétrica (Automação), 2019 (75 páginas no PDF; 73 numeradas no corpo)
- **Artefato Principal:** Criação e publicação do **3W Dataset** (v1.0.0) e proposição de dois *benchmarks* oficiais para detecção online

---

## 1. Problema, Escopo e Contribuição Central

A tese aborda o **Gerenciamento de Eventos Anormais (GEA / AEM)** — especificamente a **detecção e o prognóstico** (classificação antecipada antes da estabilização da falha) de anomalias críticas em **poços produtores marítimos operados por Elevação Natural (poços surgentes)**, restringindo-se a eventos que se iniciam durante a operação normal e se manifestam nas etapas de **recuperação, elevação e/ou coleta**.

Na prática operacional da Petrobras (Unidade Operacional do Espírito Santo — UO-ES, Centro de Operações Integradas — COI), o monitoramento tradicional baseava-se em alarmes paramétricos univariáveis (exigindo constantes reparametrizações ao longo da vida produtiva do poço) e classificação manual por cognição de especialistas. Um levantamento interno de 2016 na UO-ES estimou em **1.514.000 bbl** a perda anual de produção causada por anomalias em poços surgentes (~**US$ 75,7 milhões/ano** a US$ 50/bbl), além de custos de sonda marítima (> US$ 500 mil/dia) e riscos ambientais/humanos.

**Hipóteses testadas:**
1. Anomalias em poços de petróleo podem ser detectadas com Aprendizado de Máquina (superando abordagem ingênua/*Dummy*).
2. Treinar algoritmos de Aprendizado de Máquina com exemplos de anomalias **gerados por simulador computacional (OLGA)** ou **desenhados à mão por especialistas** é uma solução viável para detectar ocorrências reais **raras** (limiar de raridade $< 1\%$ do total de instâncias reais).

**Versão e composição do 3W Dataset criado na tese (1.984 instâncias totais, 50.913.215 observações, taxa fixa de 1 Hz):**

| Código e Tipo de Instância | Reais (`WELL`) | Simuladas (`SIMULATED`) | Desenhadas (`DRAWN`) | Total |
|---|---:|---:|---:|---:|
| `0` – Normal | 597 | 0 | 0 | 597 |
| `1` – Aumento Abrupto de BSW | 5 | 114 | 10 | 129 |
| `2` – Fechamento Espúrio de DHSV | 22 | 16 | 0 | 38 |
| `3` – Intermitência Severa (*Severe Slugging*) | 32 | 74 | 0 | 106 |
| `4` – Instabilidade de Fluxo | 344 | 0 | 0 | 344 |
| `5` – Perda Rápida de Produtividade | 12 | 439 | 0 | 451 |
| `6` – Restrição Rápida em CKP | 6 | 215 | 0 | 221 |
| `7` – Incrustação em CKP | 4 | 0 | 10 | 14 |
| `8` – Hidrato em Linha de Produção | 3 | 81 | 0 | 84 |
| **Total** | **1.025** | **939** | **20** | **1.984** |

> **Nota sobre a Classe 9:** Na Seção 4.1 (Figura 14, p. 51/53 do PDF), o autor ilustra a ferramenta de desenho à mão com um formulário preenchido para a "anomalia 9", mas a versão publicada do 3W Dataset descrita na Tabela 2 consolidou apenas as classes `0` a `8`.
> **Distribuição temporal e de poços:** As 1.025 instâncias reais históricas abrangem **21 poços reais** da UO-ES entre meados de **2012** e meados de **2018**. Com o limiar de raridade $< 1\%$, quatro classes reais são raras (`1`, `6`, `7` e `8`); após inclusão das simuladas, apenas a classe `7` permanece $< 1\%$.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### 2.1 Arquitetura e Sensores do Poço Surgente
O escoamento segue o trajeto: **Reservatório $\rightarrow$ Coluna de Produção (com PDG e DHSV) $\rightarrow$ Árvore de Natal Molhada (ANM, com TPT) $\rightarrow$ Linha de Produção (*flowline* + *riser*) $\rightarrow$ Válvula Choke de Produção (CKP) $\rightarrow$ Plataforma (UEP)**.

- **5 variáveis primárias de poços surgentes:**
  - `P-PDG` ($\text{Pa}$): pressão no fundo do poço (*Permanent Downhole Gauge*), mais próxima ao reservatório e mais crítica para análise; porém sofre maior taxa de falha por ambiente hostil e alto custo de substituição (exige troca da coluna).
  - `P-TPT` ($\text{Pa}$) e `T-TPT` ($^\circ\text{C}$): pressão e temperatura na ANM, consideradas de boa confiabilidade.
  - `P-MON-CKP` ($\text{Pa}$): pressão a montante da válvula Choke de Produção na UEP (boa confiabilidade quando presente).
  - `T-JUS-CKP` ($^\circ\text{C}$): temperatura a jusante da CKP (pode refletir mistura de múltiplos poços no *manifold*/chegada, usada pela ausência frequente de medição a montante).
- **3 variáveis adicionais da linha de serviço (*Gas Lift*):** `P-JUS-CKGL` ($\text{Pa}$), `T-JUS-CKGL` ($^\circ\text{C}$) e `QGL` ($\text{sm}^3/\text{s}$), incluídas porque não havia histórico discriminando em quais momentos cada poço alternava entre elevação natural e *gas lift*.

### 2.2 Estados Operacionais e Rotulagem em Três Regimes
Um poço em elevação natural alterna entre 4 estados mutuamente excludentes: **Fechado**, **Operação Normal**, **Partindo** e **Fechando**.

Para viabilizar **prognóstico online**, as observações de cada instância foram rotuladas por especialistas em até **3 períodos contíguos**:
1. **Normal (`0`):** operação em regime sem evidência de anomalia.
2. **Transiente de Anomalia (`100 + c`, i.e., `101..108`):** dinâmica da falha ainda em curso ("pré-anomalia"); detectá-lo antecipa a falha estabilizada.
3. **Estado Estável de Anomalia (`1..8`):** dinâmica cessou e o evento consolidou-se.
*(Obs.: `5.130` observações — `0,01%` do total — permaneceram sem rótulo por limitações da ferramenta de marcação).*

### 2.3 Assinaturas Físicas e Janelas de Confirmação por Classe
A Tabela 1 da tese define as janelas temporais usadas por especialistas da Petrobras para confirmar cada evento, bem como os tempos de transiente observados nos casos reais ilustrados:

| Classe | Assinatura Física / Sensores | Duração de Transiente Exemplificada | Janela de Confirmação (Tabela 1) |
|---|---|---|---|
| **1 – Aumento Abrupto de BSW** | Razão água+sedimentos/líquido sobe abruptamente. Regra geral: pressões mais profundas sobem, pressões próximas à superfície caem e temperaturas tendem a subir (mas há exceções dependendo da produtividade). | ~8 h 30 min (Fig. 3, `P-PDG` congelado) | **12 h** |
| **2 – Fechamento Espúrio de DHSV** | Válvula hidráulica falha-fecha fecha inesperadamente sem indicação em superfície; causa parada total de produção se não reaberta. | ~35 min (Fig. 4) | **5 min – 20 min** |
| **3 – Intermitência Severa** | Instabilidade de alta amplitude com **periodicidade bem definida**, visível em sensores ao longo de todo o circuito (ex.: ~67 min/ciclo em 18.000 s / 4,5 ciclos). Risco de dano mecânico e *trip* de separador. | Periódica (~67 min/ciclo na Fig. 5) | **5 h** |
| **4 – Instabilidade no Fluxo** | Alterações relevantes de amplitude nas pressões/temperaturas, porém toleráveis e **sem periodicidade definida**; pode evoluir para intermitência severa. | Contínua/aperiódica (Fig. 6, `P-PDG` congelado) | **15 min** |
| **5 – Perda Rápida de Produtividade** | Mudança nas propriedades do reservatório/escoamento faz a energia do sistema não vencer as perdas, levando à perda de surgência. | ~8 h 40 min até atuação operacional (Fig. 7) | **12 h** |
| **6 – Restrição Rápida em CKP** | Fechamento/restrição manual indesejada (> ~5% em até ~10 s) na CKP na superfície; reversível rapidamente se detectada. | ~11 min (Fig. 8) | **15 min** |
| **7 – Incrustação em CKP** | Depósitos inorgânicos na CKP reduzem a área de passagem gradualmente; mitigável com injeção de inibidor de incrustação. | ~10 h 35 min (Fig. 9) | **72 h** |
| **8 – Hidrato em Linha de Produção** | Cristalização água+gás em alta pressão e baixa temperatura; obstrução severa evidenciada por queda acentuada de `T-TPT` (parada de fluxo) e alteração de pressão. Risco de semanas de perda e sonda > US$ 500 mil/dia. | ~4 h (Fig. 10) | **30 min – 5 h** |

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Preservação de Defeitos Reais na Extração (PI System $\rightarrow$ CSV)
As instâncias reais foram extraídas do **PI System (OSIsoft)** usando interpolação linear periódica para **1 Hz**, convertendo apenas valores não numéricos para ausentes (`NaN`) e preservando integralmente os desafios de campo:
- **Variáveis ausentes:** `4.947` de `15.872` variáveis-instância (`31,17%` — todas as observações da variável são `NaN`).
- **Variáveis congeladas (*frozen*):** `1.535` de `15.872` variáveis-instância (`9,67%` — valor único constante em toda a série, por falha de sensor ou configuração de exceção/compressão no PI/supervisório).
- **Tamanhos variáveis:** cada instância $i$ possui um comprimento $T_i$ próprio, além de *outliers* e filtros distintos de exceção/compressão.
- Instâncias **simuladas (OLGA)** e **desenhadas (digitalização de curvas)** são livres de `NaN` e congelamentos.

### 3.2 Pré-processamento e Janelamento nos Experimentos dos Benchmarks
Para os dois *benchmarks* (ambos de **detecção binária online**, remapeando `0` $\rightarrow$ negativo e `{transiente, falha}` $\rightarrow$ positivo, mantendo não rotuladas intactas):

- **Benchmark 1 (Impacto de Simuladas e Desenhadas — Classe 1, BSW):**
  - *Nota de errata da tese (rodapé 6, p. 53):* embora a Regra 1 cite as classes 1 ou 7, o Benchmark 1 só se aplica à **classe 1**, pois a classe 7 não possui instâncias simuladas na v1.0.
  - **Reamostragem:** 1 a cada **60 observações** (taxa efetiva de **1/60 Hz = 1 amostra/min**) devido à dinâmica lenta do BSW.
  - **Janelamento no Treino (por período):**
    - Normal: até 15 amostras de **5 observações** (= 5 min), privilegiando as últimas observações próximas ao transiente.
    - Transiente: até 15 amostras de **60 observações** (= 60 min) ao longo de todo o período.
    - Estado estável: até 15 amostras de **60 observações** (= 60 min), privilegiando as primeiras observações próximas ao transiente.
    - Sobreposição mínima permitida apenas quando o período era curto demais.
  - **Janelamento na Validação:** sem usar fronteiras de período, até 45 amostras de **60 observações** ao longo de toda a instância.
  - **Seleção de variáveis e normalização por rodada:** padronização $z$-score ($\mu = 0, \sigma^2 = 1$); descarte total (no treino e validação) de variáveis com $> 10\%$ de `NaN` ou $\sigma < 1\%$ nas instâncias reais de treino; preenchimento dos `NaN` remanescentes com `0`.
  - **Prevenção de *Data Leakage*:** esquema **"Leave-One-Real-Instance-Out"** (*deixe uma instância real de fora*) — 5 rodadas para a classe 1, garantindo que *nenhuma janela* da instância real de validação entre no treino.

- **Benchmark 2 (Detecção de Anomalia — Classe Única):**
  - **Escopo:** apenas instâncias reais das classes `{1, 2, 5, 6, 7, 8}` cujo período normal tivesse duração $\ge 20\text{ min}$ (total de **36 instâncias** $\rightarrow$ 36 rodadas). *(Excluiu classes 3 e 4 por não possuírem período normal longo suficiente na mesma instância)*.
  - **Split intra-instância:** em cada instância isolada, os primeiros **60%** do período normal são usados para treino (apenas classe normal) e os últimos **40%** do normal + períodos transiente e estável formam a validação (balanceada entre positivo e negativo quando possível).
  - **Janelamento (1 Hz original, sem subamostragem citada):** até 15 amostras de **180 observações** (3 min) por período (normal treino, normal validação, transiente, estável), com sobreposição mínima se necessário.
  - **Pré-processamento por rodada:** normalização das observações utilizadas ($\mu = 0, \sigma^2 = 1$); descarte de variáveis com $> 10\%$ de `NaN` ou $\sigma < 1\%$ nas amostras de treino; `NaN` remanescentes $\rightarrow$ `0`.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Formulação Matemática da Série Temporal Multivariável (MTS)
Um *dataset* $D = \{X_1, X_2, \dots, X_N\}$ contém $N$ instâncias MTS. Cada instância $i$ é uma matriz com $M$ variáveis univariáveis ($V_j \mid j=1,\dots,M$, com $M=8$ no 3W) e $T_i$ observações temporais ($x_{j,t}^i \mid t=1,\dots,T_i$). Uma amostra de janela deslizante também é tratada como uma sub-MTS.

### 4.2 Features Extraídas
Para manter o tempo de execução reduzido nos experimentos de linha de base (*baseline*), utilizou-se um conjunto mínimo de **6 estatísticas descritivas por variável** dentro de cada janela:
- **Mediana**, **Média**, **Desvio Padrão**, **Variância**, **Máximo** e **Mínimo**.

*(O texto também aponta como possibilidades futuras não executadas nos benchmarks: derivadas, coeficientes de Transformada Wavelet e Fourier, autocorrelação, contagem de cruzamentos de zero/transições e número de observações).*

### 4.3 Modelos Avaliados e Hiperparâmetros
Todos os modelos foram implementados em **Python** usando **scikit-learn (2019)** com **hiperparâmetros padrão (sem otimização)** para servir de *baseline*:
- **Benchmark 1 (Supervisionado — 7 cenários de composição de origem $\times$ 4 algoritmos $\times$ 5 rodadas = 140 avaliações):**
  - *Decision Tree*, *Random Forest*, *AdaBoost*, *Gradient Boosting*.
  - **7 Cenários de Treino:**
    - C1: apenas Reais
    - C2: apenas Simuladas
    - C3: apenas Desenhadas à mão
    - C4: Reais + Simuladas
    - C5: Reais + Desenhadas à mão
    - C6: Simuladas + Desenhadas à mão
    - C7: Reais + Simuladas + Desenhadas à mão
- **Benchmark 2 (Aprendizagem de Classe Única / Não Supervisionado — 6 modelos $\times$ 36 rodadas = 216 avaliações):**
  - *Isolation Forest*, *One-Class SVM* (kernels `RBF`, `POLY`, `SIGMOID`, `LINEAR`) e *Dummy* (baseline ingênuo que prediz sempre a classe majoritária/normalidade).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

As métricas utilizadas foram **Precisão ($P$)**, **Sensibilidade/Recall ($S$)** e **Medida $F_1$** ($F_1 = \frac{2 P S}{P+S}$), calculadas com `average='micro'` no `scikit-learn` (motivo pelo qual $F_1$, Precisão e Sensibilidade assumem valores idênticos nas tabelas da tese). A validação estatística empregou o **Teste de Friedman** seguido do **Teste de Holm** com correção de Bonferroni ($\alpha = 5\%$).

### 5.1 Benchmark 1: Impacto de Instâncias Simuladas e Desenhadas (Classe 1 — BSW)

**Desempenho médio (desvio padrão) por Cenário (agregado sobre os 4 algoritmos e 5 rodadas = 20 avaliações/cenário):**

| Cenário (Composição do Treino) | $F_1$ (`micro`) | Precisão (`micro`) | Sensibilidade (`micro`) | Teste de Holm vs. C1 ($\alpha = 5\%$) |
|---|---:|---:|---:|---|
| **Cenário 5** (Reais + Desenhadas) | **0,904 (0,131)** | 0,904 (0,131) | 0,904 (0,131) | **Significativamente superior** ($p < 0,05$) |
| **Cenário 4** (Reais + Simuladas) | **0,883 (0,222)** | 0,883 (0,222) | 0,883 (0,222) | **Significativamente superior** ($p < 0,05$) |
| **Cenário 2** (Apenas Simuladas) | 0,849 (0,138) | 0,849 (0,138) | 0,849 (0,138) | Não significativo ($p > 0,05$) |
| **Cenário 6** (Simuladas + Desenhadas) | 0,799 (0,230) | 0,799 (0,230) | 0,799 (0,230) | Não significativo ($p > 0,05$) |
| **Cenário 7** (Reais + Simuladas + Desenhadas) | 0,760 (0,300) | 0,760 (0,300) | 0,760 (0,300) | Não significativo ($p > 0,05$) |
| **Cenário 3** (Apenas Desenhadas) | 0,607 (0,368) | 0,607 (0,368) | 0,607 (0,368) | Não significativo ($p > 0,05$) |
| **Cenário 1** (Apenas Reais — Controle) | 0,499 (0,406) | 0,499 (0,406) | 0,499 (0,406) | Controle |

*(Nota de extração PDF: na Tabela 5 original, os expoentes da notação científica sofreram corrupção de fonte no PDF — ex.: `10MN`, `10MP`, `10M3`, `10M4` — porém o texto explícito na p. 62 confirma que o teste de Friedman rejeitou igualdade entre cenários e apenas os cenários 4 e 5 diferem estatisticamente do cenário 1 ao nível de 5%).*

**Desempenho médio (desvio padrão) por Algoritmo (agregado sobre os 7 cenários = 35 avaliações/algoritmo):**

| Algoritmo | $F_1$ (`micro`) | Precisão (`micro`) | Sensibilidade (`micro`) |
|---|---:|---:|---:|
| **Random Forest** | **0,825 (0,249)** | 0,825 (0,249) | 0,825 (0,249) |
| **Gradient Boosting** | 0,787 (0,267) | 0,787 (0,267) | 0,787 (0,267) |
| **AdaBoost** | 0,785 (0,269) | 0,785 (0,269) | 0,785 (0,269) |
| **Decision Tree** | 0,632 (0,384) | 0,632 (0,384) | 0,632 (0,384) |

*(Teste de Friedman entre os 4 algoritmos não permitiu rejeitar a hipótese de médias iguais a 5% de significância).*

### 5.2 Benchmark 2: Detecção de Anomalia (Classe Única — 36 instâncias reais)

| Algoritmo | $F_1$ (`micro`) | Precisão (`micro`) | Sensibilidade (`micro`) | Teste de Holm vs. Dummy ($\alpha = 5\%$) |
|---|---:|---:|---:|---|
| **Isolation Forest** | **0,727 (0,182)** | 0,727 (0,182) | 0,727 (0,182) | **Único significativamente superior** ($p < 0,05$) |
| **One Class SVM - RBF** | 0,532 (0,075) | 0,532 (0,075) | 0,532 (0,075) | Não significativo |
| **Dummy (controle)** | 0,500 (0,000) | 0,500 (0,000) | 0,500 (0,000) | Controle |
| **One Class SVM - POLY** | 0,472 (0,188) | 0,472 (0,188) | 0,472 (0,188) | Não significativo |
| **One Class SVM - SIGMOID** | 0,470 (0,201) | 0,470 (0,201) | 0,470 (0,201) | Não significativo |
| **One Class SVM - LINEAR** | 0,414 (0,195) | 0,414 (0,195) | 0,414 (0,195) | Não significativo |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Para o Replay 1 Hz (`replay`):**
   - As séries reais vêm originalmente do PI System interpoladas a **1 Hz**, mas contêm `31,17%` de variáveis totalmente ausentes e `9,67%` de variáveis **congeladas** (muitas vezes em valor diferente de zero por falha de sensor ou configuração de exceção/compressão). O motor de replay deve preservar/sinalizar explicitamente sensores congelados e ausentes sem mascará-los silenciosamente como operação normal.
   - O `T-JUS-CKP` é medido *a jusante* da CKP e pode refletir mistura de outros poços no *manifold*/topside.

2. **Para o Motor de Detecção LightGBM + TreeSHAP + ISA-18.2 (`detection`):**
   - **Prevenção estrita de *Data Leakage*:** o esquema *Leave-One-Real-Instance-Out* (deixar toda a instância real fora do treino, nunca apenas janelas aleatórias) é obrigatório para avaliação realista de generalização entre poços/eventos.
   - **Descarte de sensores congelados/ausentes:** verificar $\sigma$ mínimo (ex.: $< 1\%$ após padronização ou variância nula em janela) e taxa de `NaN` ($> 10\%$) antes de inferência/treino; caso contrário, o `TreeSHAP` pode atribuir importância espúria a artefatos de imputação zero.
   - **Multiescala temporal:** anomalias têm dinâmicas de **5 min a 72 h** (Tabela 1). Uma única janela fixa de 3 min (180 s) ou 60 min não captura simultaneamente fechamento de DHSV (5–20 min) e incrustação em CKP (72 h) ou BSW (12 h). Nosso extrator de features deve suportar **múltiplas escalas temporais** (janelas curtas, médias e longas).
   - **Cuidado ao misturar `SIMULATED` + `DRAWN`:** no Benchmark 1, combinar todas as origens (C7: 0,760) foi inferior a combinar Reais + Desenhadas (C5: 0,904) ou Reais + Simuladas (C4: 0,883), indicando conflito de distribuição entre curvas sintéticas do OLGA e desenhos manuais quando combinados sem calibração/ponderação.
   - **Detecção de novidade/classe única:** *Isolation Forest* ($F_1 = 0,727$) superou amplamente *One-Class SVM*, sendo excelente candidato complementar para anomalias desconhecidas ou classe 7 (apenas 4 ocorrências reais).
   - **Prognóstico vs. Diagnóstico:** a tese trata o período `100 + c` (transiente) como **pré-anomalia**; no ISA-18.2, disparar pré-alarme no transiente permite ação corretiva antes da parada do poço (ex.: reabrir DHSV, desfazer fechamento de CKP, injetar inibidor).

3. **Para o Agente RAG de SOPs (`agent_rag`):**
   - A tese mapeia diretamente **reversibilidade operacional** por classe:
     - Classe 2 (DHSV): reabertura via procedimento corretivo se detectada antes da perda total;
     - Classe 5 (Perda rápida de produtividade): ajuste de ponto de operação para evitar perda de surgência;
     - Classe 6 (Restrição rápida em CKP): reversão manual imediata da choke;
     - Classe 7 (Incrustação em CKP): injeção de inibidor de incrustação;
     - Classe 8 (Hidrato): evitar bloqueio total que exige sonda (> US$ 500 mil/dia).
   - Nota de escopo: diagnóstico de causa raiz para classes 4 e 5 exige conhecimento adicional além da classificação de MTS.

4. **Para a UI de Sala de Controle (`ui`):**
   - Inspirada no contexto real do **COI da UO-ES (Petrobras)**, a interface deve destacar claramente o **estado operacional do poço** (Fechado, Partindo, Normal, Fechando) e diferenciar **pré-alarme em transiente (`100+c`)** de **anomalia estabilizada (`c`)**, exibindo o status de saúde da instrumentação (`P-PDG` ausente/congelado) e os horizontes de janela recomendados por tipo de evento.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: numeração do PDF difere em +2 páginas da numeração interna do documento a partir da Introdução).*

- **Pré-textuais** (PDF pp. 1–13): Capa, Folha de Rosto, Ficha Catalográfica, Agradecimentos, Resumo, Abstract, Lista de Figuras/Tabelas/Siglas, Sumário.
- **Capítulo 1 – Introdução** (PDF pp. 14–29 / doc pp. 12–27): Contextualização AEM/GEA, etapas de transporte (Fig. 1), sistemas de elevação, estados do poço surgente, motivação, hipóteses, justificativa financeira (1,514 milhão bbl / US$ 75,7M na UO-ES) e contribuições.
- **Capítulo 2 – Descrição do Problema** (PDF pp. 30–41 / doc pp. 28–39): Esquema do poço marítimo surgente (Fig. 2), sensores disponíveis, detalhamento físico e séries reais das 8 anomalias (Figs. 3–10) e janelas temporais de confirmação (Tabela 1, p. 41 PDF).
- **Capítulo 3 – Fundamentação Teórica** (PDF pp. 42–49 / doc pp. 40–47): Paradigmas de ML, formulação formal de MTS (Seção 3.2), algoritmos (*Decision Tree, AdaBoost, Random Forest, Isolation Forest, Gradient Boosting, SVM, One-Class SVM*) e métricas ($P, S, F_1$).
- **Capítulo 4 – Metodologia** (PDF pp. 50–56 / doc pp. 48–54): Preparação do 3W Dataset (PI System, OLGA, ferramenta de desenho à mão — Figs. 12–14), regras dos 2 benchmarks.
- **Capítulo 5 – Resultados** (PDF pp. 57–67 / doc pp. 55–65): Estatísticas do 3W v1.0 (Tabela 2, mapa de dispersão 2012–2018 dos 21 poços na Fig. 15, contagens de ausentes/congeladas/não-rotuladas) e resultados/testes estatísticos (Friedman/Holm) dos Benchmarks 1 e 2 (Tabelas 3–9, Figs. 16–24).
- **Capítulo 6 – Conclusões e Referências** (PDF pp. 68–75 / doc pp. 66–73): Síntese de validação das hipóteses, trabalhos futuros e referências bibliográficas.
