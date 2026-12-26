---
title: "Detecção de Anomalias em Poços de Produção de Petróleo Offshore com a Utilização de Autoencoders e Técnicas de Reconhecimento de Padrões"
author: "Rodrigo Scoralick Fontoura do Nascimento"
advisor: "Prof. DSc. Bruno Henrique Groenner Barbosa (Orientador); DSc. Ricardo Emanuel Vaz Vargas (Coorientador); DSc. Ismael Humberto Ferreira dos Santos (Coorientador)"
year: 2021
institution: "Universidade Federal de Lavras (UFLA) — Programa de Pós-Graduação em Engenharia de Sistemas e Automação"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 107
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_rodrigo_nascimento.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
models_evaluated: ["Stacked Autoencoders", "Isolation Forest", "One-Class SVM", "k-NN", "Decision Tree", "Linear Discriminant Analysis", "SVM", "PCA"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Detecção de Anomalias em Poços de Produção de Petróleo Offshore com a Utilização de Autoencoders e Técnicas de Reconhecimento de Padrões

**Ficha Técnica Resumida**
- **Autor:** Rodrigo Scoralick Fontoura do Nascimento (funcionário Petrobras / mestrando UFLA)
- **Orientação:** Bruno Henrique Groenner Barbosa (UFLA); Coorientadores: Ricardo Emanuel Vaz Vargas e Ismael Humberto Ferreira dos Santos (Petrobras)
- **Ano / Defesa:** 2021 (aprovada em 30 de abril de 2021)
- **Instituição:** Universidade Federal de Lavras (UFLA), Lavras – MG
- **Páginas:** 107 páginas no PDF (numeração textual 1–104)
- **Ferramenta Computacional:** MATLAB® (incluindo aplicativo *Classification Learner*) e implementação de *Isolation Forest* de Liu, Ting e Zhou (2008).

---

## 1. Problema, Escopo e Contribuição Central

A dissertação aborda o problema de **detecção automática de falhas (anomalias) online** em séries temporais multivariadas de poços de produção de petróleo offshore, investigando o uso de **autoencoders empilhados (*stacked autoencoders*)** para extração automática de características (*feature learning*) e redução de dimensionalidade, em alternativa ou complemento à engenharia manual de atributos (*handcrafted features*) e ao PCA.

O trabalho divide-se em **dois estudos de caso distintos com dados reais**:

1. **Poço Não Surgente (Elevação Artificial por *Gas Lift* Contínuo) — Base Privada (Petrobras):**
   - Dados coletados do *PI System* (OSIsoft) / SCADA de uma plataforma offshore entre **06/12/2018 e 06/03/2019** (~90 dias), com **129.592 observações** amostradas a **1 minuto** ($1/60\text{ Hz}$).
   - Contém **16 variáveis** (topo e fundo) e duas classes rotuladas por operadores de campo e sala de controle: **Não-Falha** (126.577 obs.) e **Falha** (3.015 obs., divididas em **Falha Abrupta** com 2.143 obs. e **Falha Suave** com 872 obs.).
   - Abordagem supervisionada binária após redução de dimensionalidade de $16 \to 9 \to 5$ via *stacked autoencoders*.

2. **Poços Surgentes (Elevação Natural) — *3W Dataset* (Vargas et al., 2019, v1.0):**
   - Utiliza exclusivamente **instâncias `WELL` (reais)** extraídas do *PI System* no Projeto MAE (*Monitoramento de Alarmes Especialistas*, UN-ES), amostradas a **1 Hz** (1 segundo). Instâncias `SIMULATED` e `DRAWN` são descritas na composição geral do 3W (Tabela 3.2), mas **não são usadas no treinamento ou validação**, pois o estudo implementa estritamente o **Benchmark 2** de Vargas et al. (2019).
   - Seguindo a Regra 1 do Benchmark 2, são selecionadas **31 instâncias reais** das classes **1, 2, 5, 6, 7 e 8** que possuem períodos normais $\ge 20\text{ minutos}$ (classes 3 e 4 não participam deste benchmark).
   - **Contribuição central no 3W:** Em vez de janelamento deslizante com estatísticas manuais (como Vargas et al., 2019 e Junior et al., 2020), o autor expande cada observação no tempo adicionando **100 atrasos (*lags*)** às 5 variáveis ($5 \to 500$ dimensões) e comprime o espaço com **autoencoders em cascata** ($500 \to 300 \to \{100, 50, 10, 2\}$) antes de alimentar classificadores *one-class* (*Isolation Forest* e *One-Class SVM*). Isso eleva a média do F1-Score em até **18 p.p.** no OCSVM e **10 p.p.** na Floresta de Isolamento frente aos baselines da literatura.

### Composição do 3W Dataset utilizada como referência (Tabela 3.2)

| Tipo de Evento | Real (`WELL`) | Simulado (`SIMULATED`) | Desenhado (`DRAWN`) | Total | No Benchmark 2? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0 — Normal** | 597 | - | - | 597 | Períodos normais dentro das instâncias |
| **1 — Aumento Abrupto de BSW** | 5 | 114 | 10 | 129 | Sim ($\ge 20$ min normais) |
| **2 — Fechamento Espúrio de DHSV** | 22 | 16 | - | 38 | Sim ($\ge 20$ min normais) |
| **3 — Intermitência Severa** | 32 | 74 | - | 106 | Não |
| **4 — Instabilidade de Fluxo** | 344 | - | - | 344 | Não |
| **5 — Perda Rápida de Produtividade** | 12 | 439 | - | 451 | Sim ($\ge 20$ min normais) |
| **6 — Restrição Rápida na Válvula Choke** | 6 | 215 | - | 221 | Sim ($\ge 20$ min normais) |
| **7 — Incrustação na Válvula Choke** | 4 | - | 10 | 14 | Sim ($\ge 20$ min normais) |
| **8 — Hidrato em Linha de Produção** | 3 | 81 | - | 84 | Sim ($\ge 20$ min normais) |

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### 2.1 Elevação Natural vs. *Gas Lift* Contínuo
- **Poços surgentes:** A própria energia (pressão) do reservatório eleva o fluido multifásico (óleo, água, gás e sedimentos) até a superfície.
- **Poços não surgentes (*gas lift* contínuo):** Com a depleção ou insuficiência de pressão do reservatório, injeta-se gás de alta pressão proveniente do *header* de gás na plataforma pelo espaço anular entre o revestimento e a coluna de produção até uma válvula de orifício (*gas lift valve*), reduzindo a densidade média da coluna de fluido e, portanto, o gradiente hidrostático entre o fundo do poço (`PT1` / PDG) e o separador de superfície.
- **Instrumentação topo vs. fundo:** Sensores de fundo e leito marinho (PDG na coluna de produção, TPT na ANM — Árvore de Natal Molhada) são mais suscetíveis a ruídos e falhas que os sensores de topo na plataforma (a montante/jusante da `SDV` e da válvula *choke* de produção).

### 2.2 Assinatura Física da Falha Suave (*Gas Lift*)
Para a falha suave indefinida observada entre 16/02/2019 e 19/02/2019 (redução gradual do fluxo até o cessamento total / "morte do poço"):
- **Pressão PDG (`PT1`):** Tende a **aumentar** devido à obstrução ao longo do caminho de escoamento na coluna/linha de produção.
- **Temperatura na ANM (`TT2` / TPT):** Com a queda ou parada da vazão de fluido quente vindo do reservatório, tende a **cair e equilibrar-se com a temperatura do leito marinho** ($2\,^\circ\text{C}$ a $6\,^\circ\text{C}$ em águas profundas).
- **Temperatura a montante da *choke* (`TT3`):** Tende a **cair e igualar-se à temperatura da superfície do mar**.

### 2.3 Classes de Anomalias no 3W e Janelas Temporais de Confirmação (Tabela 2.2)
Seguindo a taxonomia de Isermann e Ballé (1997), as falhas dividem-se em **abruptas** (desvios rápidos), **incipientes** (desvios lentos/graduais) e **esporádicas/intermitentes**. Na Tabela 2.2 (adaptada de Vargas, 2019), são estabelecidos os horizontes temporais típicos para confirmação de cada evento no 3W:

| Classe | Anomalia | Mecanismo Físico / Operacional Resumido | Tempo de Falha (Janela de Confirmação) |
| :---: | :--- | :--- | :---: |
| **1** | Aumento abrupto de BSW | Elevação repentina da fração de água e sedimentos (frequentemente associada à água de injeção), prejudicando garantia de fluxo, escoamento e favorecendo incrustação. | $12\text{ h}$ |
| **2** | Fechamento espúrio de DHSV | Atuação indevida da válvula de segurança de subsuperfície (normalmente aberta), às vezes sem indicação clara no supervisório. | $5\text{ min} - 20\text{ min}$ |
| **3** | Intermitência Severa | *Severe slugging*: bolsões alternados de líquido e grandes bolhas de gás em trechos inclinados/verticais com periodicidade definida ($30, 45$ ou $60\text{ min}$) e alta amplitude nos sensores. | $5\text{ h}$ |
| **4** | Instabilidade de Fluxo | Oscilações relevantes em pelo menos uma variável com amplitudes toleráveis e **sem periodicidade definida**; pode evoluir para intermitência severa. | $15\text{ min}$ |
| **5** | Perda Rápida de Produtividade | Queda na energia do sistema (pressão estática, BSW, viscosidade, diâmetro) levando à redução ou interrupção do escoamento. | $12\text{ h}$ |
| **6** | Restrição Rápida na Válvula *Choke* | Estrangulamento rápido e indesejado na *choke* de produção (operação manual/anômala). | $15\text{ min}$ |
| **7** | Incrustação na Válvula *Choke* | Deposição gradual de sais inorgânicos por variações de pressão, temperatura, concentração e pH. | $72\text{ h}$ |
| **8** | Hidrato em Linha de Produção | Formação de estruturas cristalinas água + gases leves/hidrocarbonetos curtos em baixa temperatura e alta pressão, obstruindo o escoamento. | $30\text{ min} - 5\text{ h}$ |

### 2.4 Tratamento do Regime Transiente (`+100`) e Sensores
- Seguindo a especificação do Benchmark 2 de Vargas et al. (2019), **todas as observações do período transiente (`+100`) e do estado estável de anomalia são re-rotuladas conjuntamente como classe positiva (anomalia)**, enquanto observações normais (`0`) são rotuladas como negativas e observações não rotuladas são mantidas como estão.
- Isso torna a detecção essencialmente **precoce durante o transiente**, o que é crítico para eventos rápidos como Fechamento Espúrio de DHSV (5–20 min) e Restrição Rápida de *Choke* (15 min), mas cria desafios quando o evento tem dinâmica muito lenta (ex.: Incrustação na *Choke* — 72 h).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Caso 1: Poço Não Surgente (*Gas Lift*)
- **Variáveis (16 tags da Tabela 2.1):** `PT1` (Pressão PDG), `TT1` (Temp. PDG), `PT2` (Pressão ANM), `TT2` (Temp. ANM), `PT2a` (Pressão anular), `PT3a` (Pressão montante SDV Produção), `PT3` (Pressão montante *choke*), `TT3` (Temp. montante *choke*), `PT4a` (Pressão montante SDV *gas lift*), `TT4` (Temp. montante SDV *gas lift*), `FT4` (Fluxo instantâneo *gas lift*), `FV4` (Posição válvula *gas lift*), `PT4` (Pressão jusante válvula *gas lift*), `PT4b` (Pressão *header* *gas lift*), `SDVL` (on/off), `SDVP` (on/off).
- **Amostragem:** 1 minuto (interpolação linear interna do *PI System*).
- **Split temporal sem mistura entre janelas:** A série de 129.592 amostras foi dividida em **duas metades contíguas de 64.796 observações**:
  - *Primeira janela:* 498 Falha (apenas Falha Abrupta) e 64.298 Não-Falha.
  - *Segunda janela:* 2.517 Falha (inclui Falha Abrupta + Falha Suave) e 62.279 Não-Falha.
  - Foram feitos dois experimentos cruzados: treinar em uma janela (com validação cruzada 2-fold no MATLAB) e testar na outra janela completa. Note-se que treinar apenas na primeira janela impede o modelo de ver *Falha Suave* durante o treino.

### 3.2 Caso 2: Poços Surgentes (*3W Dataset* — Benchmark 2)
- **Variáveis usadas (5 de 8 sensores do 3W v1.0):** Pressão PDG (`P-PDG`), Pressão TPT (`P-TPT`), Temperatura TPT (`T-TPT`), Pressão a montante da válvula *choke* (`P-MON-CKP`) e Temperatura a jusante da válvula *choke* (`T-JUS-CKP`).
- **Amostragem:** 1 Hz (1 segundo).
- **Limpeza e Pré-processamento:**
  1. **Tratamento de `NaN`:** Observações contendo valores `NaN` foram **interpoladas**. (O trabalho não menciona tratamento explícito de sensores congelados/*frozen* ou remoção de *outliers* univariados).
  2. **Re-rotulagem:** Transiente de anomalia re-rotulado como anomalia (classe positiva).
  3. **Normalização:** Padronização Z-score (**média zero e variância unitária**), evitando que escalas distintas entre pressão (bar/kgf/cm²) e temperatura (°C) dominem os pesos.
  4. **Construção de Janela Temporal via Atrasos (*Time-Delay Embedding*):** Em vez de extrair estatísticas de janelas deslizantes de 180 s, o autor insere **100 atrasos** $(k-1), (k-2), \dots, (k-100)$ para cada uma das 5 variáveis, expandindo cada instante $k$ de $5$ para **$500$ atributos** ($5 \times 100$ — nota: a Fig. 3.10 ilustra as 5 variáveis com atrasos até $(k-100)$, totalizando 500 entradas; na Tabela 4.3 e Tabela 14 o autor refere-se ao vetor completo sem autoencoder como *"com 500 atrasos e sem redução"*). Para homogeneidade, as **100 primeiras observações** de cada instância são descartadas.
- **Estratégia de *Split* e Prevenção de *Data Leakage* (Regra 2 do Benchmark 2):**
  - Treinamento e validação são **por instância** (31 rodadas independentes, uma por poço/evento selecionado, sem misturar poços diferentes no treino *one-class*).
  - **Treino (*one-class*):** Apenas amostras **normais** do início da série — **primeiros 60%** (experimento principal) ou **primeiros 25%** (experimento reduzido).
  - **Validação/Teste:** Os **40% finais** das amostras normais (no caso 60/40) são misturados aleatoriamente com **todas as amostras positivas (anomalia)**, mantendo no conjunto de validação o **mesmo número de amostras de cada classe (positiva e negativa)** conforme Regra 2. Como treino usa o prefixo temporal normal e o teste usa o sufixo normal + período de falha subsequente, preserva-se a causalidade temporal entre treino e teste.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Extração de Características: *Stacked Autoencoders* (Autoencoders Esparsos em Cascata)
Diferente de Vargas et al. (2019) e Junior et al. (2020), que utilizaram 6 estatísticas *handcrafted* (mediana, média, desvio padrão, variância, máximo e mínimo) em até 15 janelas deslizantes de 180 observações, Nascimento utiliza **autoencoders empilhados (2 camadas ocultas treinadas em cascata)** como extrator não linear de características.

**Formulação matemática do Autoencoder (Seção 2.3.1.2):**
Para entrada $x \in \mathbb{R}^n$, codificação $h \in \mathbb{R}^m$ e reconstrução $z \in \mathbb{R}^n$ com ativação sigmoide $s_f(t) = (1 + e^{-t})^{-1}$:
$$h = s_f\left(W^{(1)}x + b^{(1)}\right), \qquad z = s_f\left(W^{(2)}h + b^{(2)}\right)$$

A função de custo minimizada combina erro quadrático médio de reconstrução, penalidade de esparsidade (divergência de Kullback-Leibler) e regularização L2 de pesos:
$$E(\theta) = J_{\text{MSE}}(\theta) + J_{\text{Sparse}}(\theta) + J_{\text{weight}}(\theta)$$
onde:
$$J_{\text{MSE}}(\theta) = \frac{1}{n}\sum_{i=1}^{n} \frac{1}{2}\left\|x_i - z_i\right\|^2$$
$$J_{\text{Sparse}}(\theta) = \beta \sum_{j=1}^{m_2} \text{KL}(\rho, \hat{\rho}_j), \qquad \text{KL}(\rho, \hat{\rho}_j) = \rho\log\frac{\rho}{\hat{\rho}_j} + (1-\rho)\log\frac{1-\rho}{1-\hat{\rho}_j}, \qquad \hat{\rho}_j = \frac{1}{n}\sum_{i=1}^{n} h_j(x_i)$$
$$J_{\text{weight}}(\theta) = \frac{\lambda}{2}\sum_{l=1}^{2}\sum_{i=1}^{S_l}\sum_{j=1}^{S_{l+1}} \left(w_{ij}^{(l)}\right)^2$$

**Topologias empregadas:**
- **Poço Não Surgente (*Gas Lift*):** 16 entradas $\to$ AE1 (9 neurônios ocultos) $\to$ AE2 (5 neurônios ocultos) $\to$ Classificadores (redução de ~70%). Comparado com PCA (5 componentes) e entradas brutas (16 variáveis).
- **Poços Surgentes (*3W Dataset*):** 500 entradas (5 variáveis $\times$ 100 atrasos) $\to$ AE1 (300 neurônios ocultos) $\to$ AE2 (**100, 50, 10 ou 2** neurônios ocultos) $\to$ Detectores *one-class*. Comparado com PCA (500 $\to$ 100 e 500 $\to$ 10), sem atrasos (5 variáveis) e vetor completo de 500 atributos sem redução.

### 4.2 Classificadores e Hiperparâmetros

**Poço Não Surgente (MATLAB *Classification Learner*, Tabela 3.3):**
- **Árvore de Decisão:** Número máximo de divisões = `25`; critério de impureza = `Índice Gini`.
- **Análise de Discriminante Linear (LDA):** Estrutura de covariância = `Total`.
- **SVM:** Kernel `Gaussiano`; escala do kernel = `0,56`; método multiclasse = `One-vs-One`.
- **k-NN:** Número de vizinhos $k = 7$; métrica = `Euclidiana`; pesos das distâncias = `Igual`.

**Poços Surgentes (Detectores *One-Class*, Tabela 3.4 — hiperparâmetros fixos herdados de Junior et al., 2020, sem busca/otimização):**
- **Floresta de Isolamento (*Isolation Forest*):** `n_estimators = 150`, `max_samples = 1.0`, `max_features = 1.0`, `bootstrap = False`, `contamination = 0`.
- **One-Class SVM (OCSVM):** `kernel = 'rbf'`, `gamma = 0.001`, `nu = 0.1`.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Poço Não Surgente (*Gas Lift*) — Tabelas 4.1 e 4.2

**Experimento A — Treino na 1ª janela (sem Falha Suave) e Teste na 2ª janela (com Falha Abrupta + Falha Suave) (Tabela 4.1):**

| Modelo | Recall | Precision | F1-Score |
| :--- | :---: | :---: | :---: |
| Árvore de Decisão (AE 5D) | 0,7799 | 0,3758 | 0,5072 |
| Discriminante Linear (AE 5D) | 0,9329 | 0,4529 | 0,6098 |
| SVM (AE 5D) | 0,4000 | 0,0064 | 0,0125 |
| k-NN (AE 5D) | 0,9943 | 0,4819 | 0,6492 |
| SVM sem redução (16D) | 0 | 0 | 0 |
| **k-NN sem redução (16D)** | **0,9956** | **0,5447** | **0,7042** |
| k-NN com PCA (5D) | 0,9862 | 0,4251 | 0,5941 |

**Experimento B — Treino na 2ª janela e Teste na 1ª janela (Tabela 4.2):**

| Modelo | Recall | Precision | F1-Score |
| :--- | :---: | :---: | :---: |
| Árvore de Decisão (AE 5D) | 0,8418 | 0,8012 | 0,8210 |
| Discriminante Linear (AE 5D) | 0,9062 | 0,7952 | 0,8471 |
| SVM (AE 5D) | 0,7878 | 0,8574 | 0,8212 |
| k-NN (AE 5D) | 0,8846 | 0,8313 | 0,8571 |
| SVM sem redução (16D) | 0,8692 | 0,8421 | 0,8554 |
| **k-NN sem redução (16D)** | **0,9195** | **0,8996** | **0,9095** |
| k-NN com PCA (5D) | 0,8634 | 0,8176 | 0,8398 |

- **Ganho de velocidade no k-NN:** Com *stacked autoencoder* (5D), a inferência atingiu **12.000 obs./s** contra **1.600 obs./s** sem redução (16D) (~7,5–8× mais rápido em Intel Core i3 / 4 GB RAM, com tempo de treino do AE < 20 s).

### 5.2 Poços Surgentes (*3W Dataset* — Benchmark 2, 31 Instâncias Reais) — Tabela 4.3

Média e desvio padrão do **F1-Score** nas 31 rodadas (Teste de Friedman entre modelos com 60% de treino resultou em $p\text{-value} = 2{,}5 \times 10^{-11}$, rejeitando igualdade de médias):

| Configuração / Trabalho | One-Class SVM (F1 Média ± DP) | Floresta de Isolamento (F1 Média ± DP) |
| :--- | :---: | :---: |
| 25% treino normal + AE 2D | $0{,}6565 \pm 0{,}2394$ | $0{,}7865 \pm 0{,}1703$ |
| 60% treino normal + AE 2D | $0{,}6814 \pm 0{,}2170$ | $0{,}7997 \pm 0{,}1532$ |
| 60% treino normal + AE 10D | $0{,}6926 \pm 0{,}2068$ | $0{,}8067 \pm 0{,}1456$ |
| 60% treino normal + AE 50D | $0{,}7033 \pm 0{,}2069$ | $0{,}8160 \pm 0{,}1396$ |
| **60% treino normal + AE 100D** | **$0{,}7201 \pm 0{,}1972$** | **$0{,}8277 \pm 0{,}1360$** |
| 60% treino normal + PCA 100D | — | $0{,}7956 \pm 0{,}1428$ |
| 60% treino normal + PCA 10D | — | $0{,}7328 \pm 0{,}1507$ |
| Sem inclusão de atrasos (5D) | — | $0{,}6766 \pm 0{,}1395$ |
| **Com 500 atributos (atrasos) e sem redução** | — | **$0{,}8345 \pm 0{,}1329$** |
| Vargas et al. (2019) — baseline | $0{,}5320 \pm 0{,}0750$ | $0{,}7430 \pm 0{,}1790$ |
| Junior et al. (2020) — baseline | $0{,}5670 \pm 0{,}1620$ | $0{,}7270 \pm 0{,}1820$ |

### 5.3 Desempenho por Classe de Anomalia no Melhor Modelo com AE (Tabela 4.4)
Resultados da **Floresta de Isolamento (60% treino + AE 100D)** separados por classe de falha vs. janela temporal típica:

| Classe de Anomalia | Média F1-Score | Tempo de Falha (Tabela 2.2) |
| :--- | :---: | :---: |
| **Falha 1** (Aumento abrupto de BSW) | $0{,}8505$ | $12\text{ h}$ |
| **Falha 2** (Fechamento espúrio de DHSV) | **$0{,}9939$** | $5\text{ min} - 20\text{ min}$ |
| **Falha 5** (Perda rápida de produtividade) | $0{,}8023$ | $12\text{ h}$ |
| **Falha 6** (Restrição rápida na *choke*) | $0{,}8368$ | $15\text{ min}$ |
| **Falha 7** (Incrustação na *choke*) | **$0{,}7330$** | $72\text{ h}$ |
| **Falha 8** (Hidrato em linha de produção) | $0{,}7931$ | $30\text{ min} - 5\text{ h}$ |

### 5.4 Análise de Casos Críticos e Custo Computacional
- **Casos extremos por poço (Apêndice A, Tabela 8 — IF + AE 100D):**
  - `WELL0000620180618110721` (Falha 7 — Incrustação): $\text{F1} = 0{,}4922$ (vs. média $0{,}8546$ nos demais poços da classe), pois apenas **0,99%** dos dados eram normais (~1.000 de ~124.000 obs.), prejudicando severamente a aprendizagem *one-class* da região normal.
  - `WELL0000620170802123000` (Falha 1 — BSW): $\text{F1} = 0{,}5296$ (vs. média $0{,}9311$ nos demais poços da classe 1).
- **Trade-off AE vs. PCA:** Para ~100.000 obs., PCA $500 \to 100$ levou **~1 min** (96% do F1 do AE), enquanto o *stacked autoencoder* levou **~30 min** (30× mais lento para treinar).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Camada de Detecção (`detection` — Motor LightGBM / TreeSHAP / ISA-18.2):**
   - **Poder dos *lags* temporais vs. estatísticas manuais:** O ganho de F1 da Floresta de Isolamento de **0,6766** (sem atrasos) para **0,8277** (AE 100D) / **0,8345** (500 atributos com atrasos sem redução) prova que capturar a dinâmica recente (100 s = 1 min 40 s em 1 Hz) é muito mais informativo do que features pontuais ou poucas janelas de 180 s. Para o **LightGBM**, devemos incluir *lags* / derivadas / médias móveis em múltiplos horizontes, já que árvores de decisão lidam nativamente com alta dimensionalidade sem exigir 30 min de treino de Autoencoder (e, diferente do AE que cria variáveis latentes opacas $h^2_1 \dots h^2_{100}$, manter features explícitas preserva a interpretabilidade do **TreeSHAP** para o operador).
   - **Falhas lentas exigem horizontes longos (Classe 7 = 72 h, Classe 1/5 = 12 h):** Uma janela de 100 s falhou justamente na Classe 7 ($\text{F1}=0{,}7330$), enquanto brilhou na Classe 2 ($\text{F1}=0{,}9939$, janela de 5–20 min). O motor de detecção deve combinar **múltiplas escalas temporais** (curta: 1–5 min; média: 15–60 min; longa: 6–24 h) para não perder incrustação nem BSW gradual.
   - **Armadilha de generalização em falhas não vistas e *Recall* vs. *Precision*:** No estudo de *gas lift*, modelos treinados apenas com falhas abruptas sofreram queda severa de *Precision* ao testar na janela com falha suave (ex.: SVM caiu para F1=0,0125; k-NN manteve *Recall*=0,9943 mas com *Precision*=0,4819). Isso reforça a necessidade de alarmes com **histerese / *deadband* / tempo de confirmação (ISA-18.2)** para não inundar a sala de controle com falsos positivos quando a precisão oscilar perto de 0,48.
   - **Armadilha do desbalanceamento / escassez de baseline normal:** Instâncias com pouco período normal (ex.: 1.000 amostras normais em 124.000) colapsam modelos *one-class* ($\text{F1}=0{,}49$). Além disso, avaliar apenas no nível de observação (ponto a ponto) mascara o tempo real de atraso na detecção de eventos — o próprio autor aponta em Trabalhos Futuros a necessidade de avaliar **no nível de evento/falha**.

2. **Camada de Replay 1 Hz (`replay`):**
   - **Warm-up obrigatório de janela:** Como o pipeline descarta os primeiros 100 passos ($k-1 \dots k-100$) para preencher o buffer de *lags*, o simulador de **Replay 1 Hz** precisa prever um período de *warm-up* antes de liberar predições válidas ou inicializar buffers com segurança.
   - **Interpolação de `NaN`:** O trabalho interpola `NaN` indiscriminadamente; em tempo real (1 Hz), interpolação linear só é segura em falhas curtas de comunicação — `NaN` prolongado ou sensor congelado (*frozen*) deve ser sinalizado como qualidade ruim (*bad quality*) para não gerar falsos normais.

3. **Camada de UI de Sala de Controle (`ui`):**
   - **Custo assimétrico de erros:** O autor enfatiza que na operação offshore o **Falso Negativo é muito mais custoso que o Falso Positivo** (parada de poço, formação de hidrato, perda de milhares de dólares/dia). A UI deve priorizar alto *Recall* na triagem, mas filtrar alarmes transitórios via lógica ISA-18.2 (confirmação temporal conforme Tabela 2.2) e evitar variáveis latentes opacas de autoencoder na tela do operador — exibindo sensores físicos interpretáveis (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`) e sua contribuição SHAP.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

> **Nota de paginação:** O PDF possui 107 páginas físicas; a numeração impressa inicia na página 15 do texto (página 18 do arquivo PDF), havendo um deslocamento de **+3** entre a numeração do rodapé/sumário e a página física do PDF até o corpo principal (e **+3** no Apêndice A: p. 91 impressa = p. 94 do PDF).

| Seção / Elemento | Conteúdo Principal | Páginas Impressas | Páginas PDF |
| :--- | :--- | :---: | :---: |
| Elementos Pré-textuais | Capa, folha de rosto, ficha catalográfica, aprovação, resumo, listas de figuras/tabelas/siglas | — | 1–17 |
| **Cap. 1 — Introdução** | Contexto E&P offshore / pré-sal (ANP), motivação, revisão breve (SIA, hidratos) e objetivos | 15–22 | 18–25 |
| **Cap. 2 — Referencial Teórico** | Elevação natural e *gas lift* (P&ID Fig. 2.3, Tabela 2.1 com 16 tags), 8 eventos do 3W e tempos de falha (Tabela 2.2), RNAs/ReLU/LeakyReLU/PReLU, *Autoencoders* (Eqs. 2.5–2.13), Árvore de Decisão, LDA, SVM/OCSVM, k-NN, *Isolation Forest*, falhas em sistemas dinâmicos, matriz de confusão e k-fold | 23–53 | 26–56 |
| **Cap. 3 — Material e Métodos** | Base *gas lift* (PI System, 129.592 obs., Falha Abrupta vs. Suave, Figs. 3.1–3.5, Tabela 3.1); Base *3W* (Tabela 3.2, Benchmark 2); Stacked AE (16→9→5 e 500→300→{100,50,10,2}); pré-processamento, 100 atrasos, hiperparâmetros (Tabelas 3.3 e 3.4) | 54–71 | 57–74 |
| **Cap. 4 — Resultados e Discussões** | Resultados *gas lift* (Tabelas 4.1 e 4.2, velocidade 12k vs 1.6k obs/s); resultados *3W* (Teste de Friedman, Tabela 4.3 comparativa com Vargas 2019 e Junior 2020, Tabela 4.4 por classe/tempo, análise AE vs PCA e casos extremos) | 72–79 | 75–82 |
| **Cap. 5 — Conclusões e Trab. Futuros** | Síntese dos ganhos, limitações (nível de observação vs. nível de falha, busca de atrasos) | 80–82 | 83–85 |
| **Referências** | Bibliografia completa | 83–90 | 86–93 |
| **Apêndice A** | Tabelas 1 a 14: *Recall*, *Precision* e *F1-Score* detalhados por poço (`WELL...`, 31 instâncias) para cada configuração de Floresta de Isolamento e OCSVM no 3W | 91–104 | 94–107 |
