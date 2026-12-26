---
title: "Advances in Optimisation and Machine Learning for Process Systems Engineering"
author: "Evren Mert Turan"
advisor: "Johannes Jäschke"
year: 2024
institution: "Norwegian University of Science and Technology (NTNU), Faculty of Natural Sciences, Department of Chemical Engineering"
degree_type: "doctoral_thesis"
original_language: "en"
page_count: 240
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_evren_turan.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7]
variables_3w_used: ["8 process measurements at 1 Hz (not individually named in Appendix D summary; per Vargas et al., 2019)"]
models_evaluated: ["Linear Discriminant Analysis (LDA)", "Quadratic Discriminant Analysis (QDA)", "Linear SVC", "Logistic Regression", "Decision Tree", "Random Forest", "AdaBoost", "Dickey-Fuller AR(1) Steady-State Detector (Appendix B)", "MAy / GP-MAy / GP-RTO (Appendix C)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Advances in Optimisation and Machine Learning for Process Systems Engineering

## Ficha Técnica Resumida
- **Título:** *Advances in Optimisation and Machine Learning for Process Systems Engineering*
- **Autor:** Evren Mert Turan
- **Orientador:** Prof. Johannes Jäschke (NTNU); colaborações acadêmicas com Prof. Argimiro Secchi (UFRJ/INTPART), Prof. Sigurd Skogestad (NTNU), Prof. Rohit Kannan (Virginia Tech/LANL) e Dr. José Matias (NTNU).
- **Instituição:** Norwegian University of Science and Technology (NTNU), Faculty of Natural Sciences, Department of Chemical Engineering — Trondheim, Noruega (*Doctoral theses at NTNU*, 2024:85; ISBN 978-82-326-7764-1 / 978-82-326-7763-4).
- **Tipo e Ano:** Tese de Doutorado (*Philosophiae Doctor*), Março de 2024 (240 páginas no PDF).
- **Formato da Tese:** Coletânea de artigos organizada em Introdução/Fundamentação (Caps. 1–2), **Parte I — Aplicações** (Caps. 3–5), **Parte II — Contribuições Algorítmicas e Teóricas** (Caps. 6–9), Conclusões (Cap. 10) e **Parte III — Apêndices A–D**.
- **Nota de Escopo sobre o 3W Dataset:** O estudo específico sobre o **Petrobras 3W Dataset** encontra-se no **Appendix D** (*"Classification of undesirable events in oil well operation"*, págs. 221–223 do texto / págs. 237–239 do PDF), que consiste em um **resumo estendido de 3 páginas** do artigo publicado em conferência (Turan & Jäschke, *23rd International Conference on Process Control — PC 2021*, IEEE, pp. 157–162, DOI: `10.1109/PC52310.2021.9447527`). Adicionalmente, o **Appendix B** (detecção de estado estacionário via teste de Dickey-Fuller) e o **Appendix C** (otimização em tempo real em bancada experimental de poço com *gas-lift*) fornecem métodos e achados diretamente complementares para operação de poços e séries temporais industriais.

---

## 1. Problema, Escopo e Contribuição Central

### 1.1 Escopo Geral da Tese vs. Foco no Petrobras 3W (Appendix D)
A tese investiga a integração entre **otimização matemática** e **aprendizado de máquina (ML)** em Engenharia de Sistemas de Processos (PSE), cobrindo controle preditivo (MPC) com redes neurais treinadas em malha fechada, surrogates convexos (*Input-Convex Neural Networks*), otimização de *Neural ODEs* via *multiple shooting*, programação semi-infinita (SIP) e monitoramento/classificação de processos.

No **Appendix D** (*Classification of undesirable events in oil well operation*), o problema abordado é a **detecção e diagnóstico precoce de eventos anormais (indesejáveis) em poços de petróleo offshore** durante a **fase transiente** do evento, antes que o distúrbio degrade severamente o processo ou crie risco operacional. O fluxo de gestão de anormalidades é definido em três etapas:
1. **Detectar** a ocorrência do evento;
2. **Diagnosticar** a causa (classificar entre os tipos de falha ou operação normal);
3. **Retornar** o processo à condição normal.

### 1.2 Versão e Composição do 3W Dataset Utilizada
O trabalho utiliza a versão original do **3W Dataset** publicada por Vargas et al. (2019), descrita como contendo mais de 2.000 eventos (séries temporais de várias horas amostradas a **1 Hz**, com **8 medições**). Na decomposição apresentada na **Tabela D.1**, são avaliadas **8 classes (0 a 7)** — 1 classe normal e 7 classes de eventos indesejáveis — totalizando **1.960 instâncias** entre dados reais (`Real`) e simulados (`Simulated`), conforme abaixo:

| Classe | Descrição do Evento | Reais (`WELL`) | Simulados (`SIMULATED`) | Total | % Reais |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | *Normal* | 597 | 0 | 597 | 100,0% |
| **1** | *Abrupt Increase of BSW* | 5 | 114 | 119 | 4,2% |
| **2** | *Spurious Closure of DHSV* | 22 | 16 | 38 | 57,9% |
| **3** | *Severe Slugging* | 32 | 74 | 106 | 30,2% |
| **4** | *Flow Instability* | 344 | 0 | 344 | 100,0% |
| **5** | *Rapid Productivity Loss* | 12 | 439 | 451 | 2,7% |
| **6** | *Quick Restriction in PCK* | 6 | 215 | 221 | 2,7% |
| **7** | *Hydrate in Production Line* | 3 | 81 | 84 | 3,6% |
| **Total (0–7)** | — | **1.021** | **939** | **1.960** | **52,1%** |

> [!IMPORTANT]
> **Observações sobre cobertura do 3W no texto:**
> - Instâncias desenhadas à mão (`DRAWN` / Classe 8 — *Hydrate in Service Line*, e posteriores extensões como Classe 9) **não constam** na Tabela D.1.
> - Há forte desbalanceamento tanto no total de instâncias por classe (de **38** eventos na Classe 2 até **597** na Classe 0) quanto na proporção real/simulado (Classes 1, 5, 6 e 7 são $>95\%$ simuladas).

### 1.3 Contribuição Central do Estudo no 3W (e Conexões com Apêndices B e C)
- **Appendix D:** Demonstra que **classificadores relativamente simples baseados em árvores** (*Decision Tree*, *Random Forest*, *AdaBoost*) sobre atributos estatísticos e polinomiais extraídos em janelas temporais da fase transiente alcançam desempenho elevado (F1 até **0,91** e Acurácia **0,94** na validação cruzada), com a **Árvore de Decisão única** atingindo desempenho quase equivalente ao de *ensembles* (F1 **0,89** vs. **0,91**), sugerindo que regras interpretáveis simples são suficientes dado um bom conjunto de atributos.
- **Appendix B (complementar):** Propõe um algoritmo simples de **2 parâmetros** (tamanho da janela e nível de confiança) baseado no **teste de Dickey-Fuller** para distinguir **estado estacionário** (processo *mean-reverting*) de **regime transiente** em séries ruidosas, superando métodos clássicos da literatura (Kelly & Hedengren; Cao & Rhinehart; Slope) com F1 = **0,87**.
- **Appendix C (complementar):** Valida experimentalmente *Modifier Adaptation* (`MAy`), `GP-RTO` e `GP-MAy` em uma **bancada experimental de poço com *gas-lift*** (descrita em Matias et al., 2022), evidenciando desafios práticos de ruído de medição, necessidade de médias temporais e sensibilidade de hiperparâmetros em poços reais.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

Como o Appendix D é um resumo conciso do artigo do IEEE PC 2021, a tese **não detalha individualmente** as curvas físicas de cada uma das 8 variáveis do 3W (`P-PDG`, `T-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`, `QGL` — estas não são listadas nominalmente no texto do apêndice). Contudo, três aspectos físico-operacionais fundamentais são estabelecidos no texto da tese:

1. **Classificação na Fase Transiente (`+100` vs. Estacionário):**
   - O Appendix D especifica explicitamente que *"a classificação é realizada durante a fase transiente do evento"* com o objetivo de auxiliar operadores a identificar rapidamente qual das 7 anomalias está ocorrendo antes da degradação completa do processo.
2. **Caracterização Matemática de Transiente vs. Estado Estacionário (Appendix B):**
   - Em operação controlada sob distúrbios estocásticos, uma variável de processo em estado estacionário comporta-se como um processo reversor à média (*mean-reverting*), modelado em janela como um processo autorregressivo de primeira ordem AR(1) na forma de desvio $\bar{y}_k = y_k - \mu$:
     $$\bar{y}_{k+1} = \rho \bar{y}_k + \eta_k$$
     onde $\eta_k$ tem média zero e variância finita. O sistema está em estado estacionário se $|\rho| < 1$ (redução determinística do desvio) e em **regime transiente** sob a hipótese nula $|\rho| = 1$ (raiz unitária testada pelo teste unilateral de Dickey-Fuller).
3. **Dinâmica Real de Poço *Gas-Lift* sob Ruído (Appendix C):**
   - Na bancada experimental de poço *gas-lift* (Matias et al., 2022), observou-se que o ruído real dos sensores inviabiliza o uso direto de leituras instantâneas para otimização sem filtragem/média temporal (janelas de 45 s na validação de RTO) e exige restrições de passo/filtros para evitar atuação agressiva induzida por ruído.
4. **Falhas de Sensores e Seleção Esparsa (Capítulo 3):**
   - Embora avaliado em coluna de destilação binária de 50 estados, o Capítulo 3 demonstra um alerta físico-estatístico crítico para sistemas de sensores: **seleção automática esparsa de sensores (via regularização *Elastic Net*) remove medições redundantes no modelo nominal, tornando o sistema frágil quando há *model mismatch* ou distúrbios não medidos**, ao passo que seleção orientada por conhecimento de engenharia (4 sensores estratégicos) mantém robustez muito superior.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

> [!WARNING]
> **Lacuna documental no PDF fonte:** Por ser um resumo de 3 páginas do artigo IEEE PC 2021, o Appendix D **não reporta** os valores exatos de tamanho de janela ($W$), passo de deslizamento (*stride*), estratégia explícita de imputação/descarte de `NaN` ou sensores congelados (*frozen*), nem se o *split* de validação cruzada e teste foi estratificado por poço/evento ou por janela. Abaixo estão exclusivamente os elementos explicitamente declarados no texto.

- **Taxa de Amostragem e Dimensão Bruta:** Séries temporais multivariadas de várias horas de duração com **8 medições a 1 Hz** (1 amostra/segundo), totalizando 1.960 eventos na Tabela D.1 (1.021 reais + 939 simulados).
- **Segmentação Temporal:** Cada evento no dataset é **subdividido em janelas** (*"subdivided into windows"*), restringindo o foco à **fase transiente** do evento para detecção precoce.
- **Avaliação de Seleção de Atributos:** O pipeline testa explicitamente dois regimes — **sem seleção de atributos** (*No feature selection*) vs. **com seleção de atributos** (*With feature selection*) — antes dos classificadores.
- **Estratégia de Treino, Validação e Teste:**
  1. Comparação inicial de 7 classificadores via **validação cruzada** (*cross validation*), com busca de hiperparâmetros por ***grid search***.
  2. Com base nos resultados de validação cruzada, o autor reajusta (*refit*) a **Árvore de Decisão** nos dados combinados *(o texto diz "combined test and validation data" [sic: trata-se claramente dos conjuntos de treino e validação])* e avalia o modelo final em um **conjunto de teste não visto anteriormente** (*"previously unseen test set"* — Tabela D.3).

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Atributos Extraídos por Janela (Appendix D)
Dentro de cada janela temporal dos 8 sinais de processo, o trabalho extrai atributos clássicos descritivos de séries temporais divididos em quatro grupos (sem listar o código/fórmula individual de cada atributo no resumo):
1. **Momentos estatísticos** da janela temporal (ex.: média, variância, assimetria, curtose — referidos genericamente como *"moments of the time window"*);
2. **Atributos de distribuição dos dados** (*"miscellaneous features describing the distribution of the data"*);
3. **Coeficientes de polinômios ajustados** aos dados dentro da janela (*"coefficients of polynomials fit to the data in the window"*);
4. **Outros atributos diversos** de séries temporais (*"various others"*).

### 4.2 Classificadores Avaliados (Appendix D)
Foram avaliados **7 algoritmos de classificação supervisionada** (com e sem etapa prévia de seleção de atributos), com hiperparâmetros ajustados via *grid search*:
1. **Linear Discriminant Analysis (LDA)**
2. **Quadratic Discriminant Analysis (QDA)**
3. **Linear SVC** (*Support Vector Classifier* linear)
4. **Logistic Regression** (*Logistic*)
5. **Decision Tree** (Árvore de Decisão)
6. **Random Forest**
7. **AdaBoost**

### 4.3 Outros Modelos/Algoritmos da Tese Relevantes para Séries Temporais
- **Detector de Estado Estacionário (Appendix B):** Modelo AR(1) em variável de desvio $\bar{y}_{k+1} = \rho \bar{y}_k + \eta_k$ com **teste de Dickey-Fuller** unilateral (2 hiperparâmetros: largura da janela temporal e nível de confiança), comparado a Kelly & Hedengren (2013), Cao & Rhinehart (1995) e método de inclinação (*Slope*).
- **Neural ODEs com *Multiple Shooting* (Capítulo 8):** Treinamento de equações diferenciais neurais $\frac{dx}{dt} = \text{NN}(x, u, t, \theta)$ particionando $[t_0, t_f]$ em $N_s$ subintervalos com restrições de continuidade $x_f^{(i)} - x_0^{(i+1)} = 0$ resolvidas via *Augmented Lagrangian* (superando o *spectral bias* e mínimos locais do *single shooting* em séries temporais oscilatórias).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Comparação de Classificadores no 3W — Validação Cruzada (Tabela D.2)

| Classificador | F1 (Sem Seleção) | Acurácia (Sem Seleção) | F1 (Com Seleção) | Acurácia (Com Seleção) | $\Delta$ F1 (Seleção) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Discriminant Analysis (LDA)** | 0,83 | 0,86 | 0,81 | 0,83 | -0,02 |
| **Quadratic Discriminant Analysis (QDA)** | 0,69 | 0,70 | 0,75 | 0,83 | +0,06 |
| **Linear SVC** | 0,83 | 0,87 | 0,81 | 0,88 | -0,02 |
| **Logistic Regression** | 0,82 | 0,88 | 0,81 | 0,86 | -0,01 |
| **Decision Tree** | 0,89 | 0,93 | **0,90** | **0,93** | +0,01 |
| **Random Forest** | **0,91** | **0,94** | **0,90** | **0,93** | -0,01 |
| **AdaBoost** | 0,90 | 0,92 | 0,89 | 0,92 | -0,01 |

**Achados principais da Tabela D.2:**
- Os métodos baseados em árvores superam amplamente os modelos lineares/quadráticos (~0,89–0,91 F1 contra 0,69–0,83).
- A **Árvore de Decisão única** atinge F1 = **0,89** (0,90 com seleção) e Acurácia = **0,93**, ficando a apenas 0,01–0,02 de *ensembles* agregados (*Random Forest* com 0,91/0,94 e *AdaBoost* com 0,90/0,92).
- A seleção de atributos **não melhorou significativamente** o desempenho global (chegou a reduzir em 0,01 o F1 de RF, AdaBoost, LDA, SVC e Regressão Logística, beneficiando apenas o QDA de 0,69 para 0,75 e marginalmente a Árvore de Decisão de 0,89 para 0,90).

### 5.2 Desempenho por Classe da Árvore de Decisão no Conjunto de Teste (Tabela D.3)

| Classe | Evento | Precisão (*Precision*) | Revocação (*Recall*) | F1-Score | Suporte no Dataset (Tabela D.1) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | *Normal* | 0,95 | 0,85 | 0,90 | 597 (100% real) |
| **1** | *Abrupt Increase of BSW* | 0,83 | **0,98** | 0,90 | 119 (4,2% real) |
| **2** | *Spurious Closure of DHSV* | **0,42** | **0,60** | **0,49** | **38** (57,9% real) |
| **3** | *Severe Slugging* | **0,97** | 0,91 | 0,94 | 106 (30,2% real) |
| **4** | *Flow Instability* | 0,94 | 0,96 | **0,95** | 344 (100% real) |
| **5** | *Rapid Productivity Loss* | 0,91 | 0,94 | 0,92 | 451 (2,7% real) |
| **6** | *Quick Restriction in PCK* | 0,76 | 0,86 | 0,81 | 221 (2,7% real) |
| **7** | *Hydrate in Production Line* | 0,84 | 0,90 | 0,87 | 84 (3,6% real) |

**Achados principais da Tabela D.3:**
- Excelente desempenho nas classes 3 (*Severe Slugging*, F1 = **0,94**), 4 (*Flow Instability*, F1 = **0,95**), 5 (*Rapid Productivity Loss*, F1 = **0,92**), 0 (*Normal*, F1 = **0,90**) e 1 (*Abrupt Increase of BSW*, F1 = **0,90**).
- Desempenho intermediário na Classe 6 (*Quick Restriction in PCK*, Precisão = 0,76, F1 = 0,81) e Classe 7 (*Hydrate in Production Line*, F1 = 0,87).
- **Gargalo crítico na Classe 2 (*Spurious Closure of DHSV*):** Precisão de apenas **0,42**, Recall **0,60** e F1 = **0,49**. O autor atribui diretamente esse resultado à **escassez de exemplos da Classe 2** no conjunto de dados (apenas 38 eventos totais na Tabela D.1, o menor suporte entre todas as classes).

### 5.3 Benchmark Complementar: Detecção de Estado Estacionário (Appendix B, Tabela B.1)
Aplicado a dados experimentais de laboratório, comparando o detector AR(1) via teste de Dickey-Fuller contra métodos clássicos:

| Métrica | Método Proposto (Dickey-Fuller) | Kelly & Hedengren [2] | Cao & Rhinehart [3] | Slope |
| :--- | :---: | :---: | :---: | :---: |
| *Precision* | 0,85 | 0,83 | 0,81 | **0,86** |
| *Recall* | **0,90** | 0,78 | 0,89 | 0,44 |
| *F1-score* | **0,87** | 0,81 | 0,85 | 0,58 |
| Coeficiente $\phi$ | **0,60** | 0,46 | 0,51 | 0,29 |

### 5.4 Benchmark Complementar: Otimização em Tempo Real em Bancada de *Gas-Lift* (Appendix C, Tabela C.1)
Lucro/função-objetivo média (em janelas de 45 s) em 3 regimes operacionais separados por distúrbios em degrau:

| Método | Seção 1 | Seção 2 | Seção 3 | Média Geral |
| :--- | :---: | :---: | :---: | :---: |
| *Base* (modelo quadrático fixo) | 432 | 393 | 313 | 379 |
| `MAy` (*Output Modifier Adaptation*) | 435 | **402** | 320 | 386 |
| `GP-MAy` (*GP gradient + MAy*) | **436** | **402** | 322 | **387** |
| `GP-RTO` (*GP global correction*) | 431 | 397 | **325** | 384 |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### 6.1 Limitações e Armadilhas Identificadas
1. **Resumo condensado sem detalhes reprodutíveis de janelamento/limpeza (Appendix D):** Como o Appendix D reproduz apenas um sumário de 3 páginas do artigo IEEE PC 2021, parâmetros críticos de reprodutibilidade (comprimento da janela, *overlap*, lista exata de features polinomiais/distribucionais, tratamento de `NaN`/congelamento e política de divisão por poço vs. por janela) estão omitidos nesta tese e devem ser consultados no artigo original se necessários.
2. **Desbalanceamento extremo e vulnerabilidade da Classe 2 (*DHSV*):** A Árvore de Decisão obteve F1 = **0,49** (Precisão = 0,42) para *Spurious Closure of DHSV* devido ao baixo suporte (38 eventos). Além disso, as classes 1, 5, 6 e 7 têm $>95\%$ de dados simulados, exigindo cautela contra viés de domínio (*sim-to-real*).
3. **Ausência da Classe 8 (`DRAWN`) e Classe 9:** O estudo cobre apenas 3W v1 (classes 0–7, 1.960 eventos); eventos mais recentes do 3W v2 (como hidrato em linha de serviço / slugging severo atualizado / Classe 9) não são avaliados.
4. **Risco de *Feature Selection* ingênua e remoção de sensores redundantes (Cap. 3 & Appendix D):** No 3W, a seleção de atributos não trouxe ganho consistente; no Capítulo 3, o autor prova que eliminar variáveis aparentemente redundantes torna o modelo frágil sob *model mismatch*.
5. **Ruído real em poços *gas-lift* (Appendix C):** Leituras brutas a alta frequência degradam estimação e otimização; médias/janelamentos temporais e filtros são indispensáveis em campo.

### 6.2 Lições Diretas para as 4 Camadas do 3W Well Copilot
- **Camada `replay` (Replay 1 Hz):**
  - Validar explicitamente transições de **estado estacionário $\rightarrow$ transiente** no fluxo 1 Hz. O detector de **Dickey-Fuller AR(1) de 2 parâmetros** (Appendix B, F1 = 0,87) é um candidato leve e estatisticamente fundamentado para segmentar/marcar automaticamente janelas estacionárias vs. início de transiente (`+100`) durante o *replay* sem depender de limiares arbitrários de inclinação (*Slope*, F1 = 0,58).
- **Camada `detection` (Motor LightGBM / TreeSHAP / ISA-18.2):**
  - **Validar escolha de árvores com features de janela:** O fato de uma única *Decision Tree* atingir F1 = 0,89–0,90 e *Random Forest* F1 = 0,91 confirma que **modelos baseados em árvores (como LightGBM) sobre momentos estatísticos e coeficientes polinomiais em janelas deslizantes** capturam eficientemente a assinatura transiente do 3W, sem necessidade de arquiteturas profundas pesadas.
  - **Atenção máxima à Classe 2 (DHSV) e à Precisão da Classe 6 (PCK):** Precisão baixa na Classe 2 (0,42) e Classe 6 (0,76) gera risco direto de **alarme falso (*nuisance alarms*)** se não houver **histerese / persistência temporal / *debouncing* ISA-18.2** e ponderação de classes (*class weights* / *focal loss* / *oversampling* controlado por grupo de poço).
  - **Manter redundância física de sensores:** Não podar sensores correlacionados agressivamente antes do treinamento; deixar o LightGBM + TreeSHAP capturar interações redundantes para manter robustez quando um transmissor degrada ou há *mismatch* entre poços.
- **Camada `agent_rag` (Agente RAG de SOPs):**
  - A conclusão do autor de que regras simples de árvores bastam para discriminar as classes do 3W reforça a sinergia entre **árvores interpretáveis / TreeSHAP** e o agente RAG: a explicação estruturada (qual variável teve aumento polinomial/variância na janela transiente) mapeia diretamente para os procedimentos operacionais (SOPs) de verificação de válvula DHSV, choke PCK ou injeção de inibidor de hidrato.
- **Camada `ui` (UI de Sala de Controle):**
  - Exibir na UI a **confiança por classe e histórico transiente recente** (especialmente para alertas de baixa precisão histórica como *DHSV* e *PCK*), acompanhado do indicador de regime (Estacionário vs. Transiente via AR(1)/Dickey-Fuller) e dos atributos locais que dispararam o alarme, evitando fadiga de alarme do operador.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Referência cruzada entre páginas físicas do PDF [1–240] e numeração impressa na tese.)*

| Seção / Capítulo | Páginas PDF | Páginas Impressas | Conteúdo Principal e Artefatos-Chave |
| :--- | :---: | :---: | :--- |
| **Pré-textuais** | 1–16 | i–xiii | Capa, Abstract (v), Sumário (vii–xi), Agradecimentos (xiii). |
| **Chapter 1 — Introduction** | 17–20 | 1–4 | Motivação da tese, visão geral e lista completa de artigos publicados. |
| **Chapter 2 — Background** | 21–47 | 5–31 | Otimização, AD e sensibilidade paramétrica (Teorema 1), *single/multiple shooting*, incerteza/chance constraints, MPC, Redes Neurais (*spectral bias*, *Augmented Lagrangian*). |
| **Chapter 3 — Distillation NN Control** | 49–80 | 33–64 | Treinamento em malha fechada de controlador neural *output-feedback* (coluna 25 estágios / 50 estados); seleção esparsa via *Elastic Net* e fragilidade sob *model mismatch*. |
| **Chapter 4 — Inventory Control (MPC)** | 81–99 | 65–83 | MPC para isolamento de gargalos e rearranjo automático de inventários; modelo de distúrbio *Youla-Kucera* (ADCHEM 2024). |
| **Chapter 5 — PID Tuning via SIP** | 101–107 | 85–91 | Sintonia robusta de PID no domínio da frequência ($H_\infty$: $HIE$, $ISE$, $M_S$, $M_T$, $M_Q$) como SIP em Julia (`EAGO.jl`, $<10\text{ s}$) (CACE 2022). |
| **Chapter 6 — Convex Terminal Costs** | 109–125 | 93–109 | Redução de MPC *multistage* para horizonte de 1 passo via funções convexas interpoladoras e *ICNNs* + limitante LQR (Teoremas 2–3), speedup de 2,5–3,5 ordens de grandeza. |
| **Chapter 7 — Closed-loop NN Policies** | 127–164 | 111–148 | *Optimise-and-learn* sob incerteza paramétrica (Teorema 4, expectativa-variância, Koopman); integrador duplo, compressor (*surge*) e sistema LTI 6-estados (JPC 2024). |
| **Chapter 8 — Neural ODEs (*Multiple Shooting*)** | 165–179 | 149–163 | Treinamento de *Neural ODEs* com *multiple shooting* + *Augmented Lagrangian* superando *spectral bias* (espiral sintética e *cascading tanks*) (IEEE L-CSS 2022). |
| **Chapter 9 — Bounding-Focused SIPs** | 180–208 | 164–192 | Discretização *max-min* (`OPT`, `GREEDY`, `2GREEDY`, `HYBRID`, `G-*`) com análise de sensibilidade (Teorema 5) vs. Blankenship & Falk (Tabelas 9.2–9.4). |
| **Chapter 10 — Conclusions & Future Work** | 209–211 | 193–195 | Síntese das contribuições e direções futuras para MPC robusto e políticas neurais. |
| **Appendix A — Koopman NN Control** | 214–231 | 198–215 | Versão DYCOPS 2022 do treinamento em malha fechada via expectativa de Koopman e quadratura adaptativa (tempo de inferência $<4\ \mu\text{s}$). |
| **Appendix B — Steady-State Detection** | 232–233 | 216–217 | Detector de estado estacionário com 2 parâmetros via teste de **Dickey-Fuller AR(1)**; **Tabela B.1** (F1 = 0,87 vs. 0,81/0,85/0,58) (ESCAPE 2023). |
| **Appendix C — RTO on Gas-Lift Rig** | 234–236 | 218–220 | Validação experimental de `MAy`, `GP-MAy` e `GP-RTO` em bancada de **poço *gas-lift***; **Fig. C.1** e **Tabela C.1** (IFAC 2023). |
| **Appendix D — 3W Dataset Classification** | **237–239** | **221–223** | **Estudo principal no Petrobras 3W Dataset** (Turan & Jäschke, IEEE PC 2021): **Tabela D.1** (contagem Real/Simulado classes 0–7), **Tabela D.2** (validação cruzada de 7 classificadores com/sem seleção) e **Tabela D.3** (métricas por classe da *Decision Tree* no teste). |
| **Contracapa / Dados Editoriais** | 240 | — | ISBN / ISSN e ficha editorial NTNU 2024:85. |
