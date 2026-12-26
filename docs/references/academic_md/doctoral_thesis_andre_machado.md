---
title: "Methodologies to Improve One-Class Classifier Performance Applied to Multivariate Time Series"
author: "André Paulo Ferreira Machado"
advisor: "Dr. Celso José Munaro (Orientador); Dr. Patrick Marques Ciarelli (Coorientador)"
year: 2024
institution: "Universidade Federal do Espírito Santo (UFES) – Programa de Pós-Graduação em Engenharia Elétrica"
degree_type: "doctoral_thesis"
original_language: "en"
page_count: 119
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_andre_machado.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
models_evaluated: ["LSTM Autoencoder", "One-Class SVM (OCSVM)", "DTW + k-means (DBA)", "Apriori", "Fusion #1 (OR)", "Fusion #2 (SFS)", "Fusion #3 (Complementar M11'/M22')"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Methodologies to Improve One-Class Classifier Performance Applied to Multivariate Time Series

- **Autor:** André Paulo Ferreira Machado
- **Orientação:** Dr. Celso José Munaro (UFES) e Dr. Patrick Marques Ciarelli (UFES) — banca inclui Dr. Ricardo Emanuel Vaz Vargas (Petrobras)
- **Instituição / Grau:** Tese de Doutorado em Engenharia Elétrica — UFES (aprovada em 05/04/2024)
- **Extensão:** 119 páginas (idioma original: inglês)
- **Publicações associadas:** Machado et al. (2022, *Journal of Petroleum Science and Engineering* 218, 110983) e Machado et al. (2024, *Expert Systems with Applications* 243, 122895)

---

## 1. Problema, Escopo e Contribuição Central

A tese investiga como melhorar o desempenho de classificadores de classe única (*One-Class Classifiers* — OCC) aplicados a séries temporais multivariadas (MTS) industriais sujeitas a heterogeneidade intra-classe (envelhecimento de reservatório/equipamento, diferentes regimes operacionais, variáveis ausentes ou congeladas) e sobreposição entre classes na transição normal $\to$ falha.

A tese propõe **duas metodologias complementares**:
1. **Agrupamento de Séries Temporais por Similaridade (DBA + k-means + Apriori) para Ensembles de OCC:** Em vez de treinar um único OCC com todas as instâncias heterogêneas da classe-alvo (que gera fronteiras frouxas ou mal ajustadas), cada variável é particionada por similaridade temporal usando *Dynamic Time Warping* (DTW) com *DTW Barycenter Averaging* (DBA) e *k-means* ($k=2$). Em seguida, o algoritmo **Apriori** minera subconjuntos frequentes de instâncias e variáveis similares ($SS^1_i, SS^2_i$), treinando múltiplos *LSTM Autoencoders* especializados e combinando-os (Fusão #1, #2 e #3).
2. **Deslocamento Temporal de Rótulos (*Time-Shift of Labels*):** Na fase de treinamento, rótulos positivos no início da transição (região de *sample overlapping* indistinguível da normalidade) são deslocados temporalmente até que a variável mais sensível à falha atinja um limiar $\gamma \in (0, 1]$ de variação em relação ao estado normal, reduzindo falsos positivos e melhorando a separação normal vs. falha.

**Datasets utilizados:**
- **Petrobras 3W Dataset (versão original — Vargas et al., 2019):** 1.984 instâncias totais (`WELL` reais = 1.025; `SIMULATED` via OLGA = 939; `DRAWN` desenhadas à mão = 20), cobrindo classe `0` (597 reais) e classes `1` a `8`.
  - Análise detalhada de clustering: **Classes 1, 2 e 8** (com dinâmicas distintas: mista, rápida e lenta).
  - Avaliação global de clustering: **Classes 1, 2, 3, 4, 5, 6 e 8** (Classe 7 excluída por ter apenas 4 instâncias reais e 10 desenhadas à mão, consideradas inadequadas para ML).
  - Análise de *Time-Shift*: **Classes 2 e 8** contra amostras negativas de todas as 9 classes (`0` a `8`).
- **ICM Hydraulic System Dataset (Helwig et al., 2015a):** 2.205 instâncias experimentais, 17 sensores (100 Hz a 1 Hz), 4 falhas concorrentes (*Cooler*, *Valve*, *Leakage*, *Accumulator*).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### 2.1 Variáveis Selecionadas vs. Descartadas
O 3W possui 8 variáveis de processo, porém 3 variáveis ligadas ao *gas-lift* (`P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`) foram descartadas por não estarem associadas a poços surgentes naturais e apresentarem alta indisponibilidade. Foram mantidas **5 variáveis principais**:

| Índice | Variável | Descrição Física | Unidade |
|---:|---|---|---|
| `0` | `P-PDG` | Pressão no manômetro permanente de fundo de poço (*Permanent Downhole Gauge*) | Pa |
| `1` | `P-TPT` | Pressão no transdutor de temperatura/pressão da ANM (*Temperature/Pressure Transducer*) | Pa |
| `2` | `T-TPT` | Temperatura no transdutor da ANM | °C |
| `3` | `P-MON-CKP` | Pressão a montante da válvula *choke* de produção (plataforma) | Pa |
| `4` | `T-JUS-CKP` | Temperatura a jusante da válvula *choke* de produção (plataforma) | °C |

### 2.2 Dinâmica Temporal dos Eventos e Regime Transiente (`+100`)
- Com exceção das **Classes 3** (*Intermitência Severa*) e **4** (*Instabilidade de Fluxo*), que já se iniciam em regime anômalo sem fase normal prévia, todos os eventos seguem a sequência: **Normal (`0`) $\to$ Transiente de falha (`+100`, ex.: `101`, `102`, `108`) $\to$ Regime permanente de falha (`1`..`8`)**.
- Na modelagem OCC da tese, **tanto os dados transientes (`+100`) quanto os estacionários são tratados como classe positiva (falha)** durante a avaliação/detecção para permitir ação preemptiva antes da degradação total.
- **Dinâmicas contrastantes estudadas:**
  - **Classe 1 (*Abrupt BSW Increase*):** Única com instâncias reais (5), simuladas (114) e desenhadas (10). O clustering DTW revelou padrões opostos na mesma classe — ex.: `T-TPT` apresenta dois clusters onde o centróide 1 decresce e o centróide 2 cresce ao longo do tempo (ganho de similaridade $>60\%$).
  - **Classe 2 (*Spurious DHSV Closure*):** Proporção equilibrada entre reais (22) e simuladas (16). Possui a **dinâmica mais rápida** (ordem de poucos minutos do transiente ao estado estacionário), porém com alta indisponibilidade de sensores de superfície: `T-JUS-CKP` ausente em 50,00% (+ 2,63% congelada = 52,63% *unassigned*) e `P-MON-CKP` ausente em 36,84%.
  - **Classe 4 (*Flow Instability*):** Ausência de padrão temporal estruturado (oscilações irregulares), motivo pelo qual o clustering por similaridade DTW não melhorou o desempenho.
  - **Classe 8 (*Hydrates in Production Lines*):** 3 reais e 81 simuladas. Possui a **dinâmica mais lenta** (evolui ao longo de horas; período transiente de $\approx 23.046\text{ s}$ nos testes), causando forte *sample overlapping* entre o estado normal e o início da formação de hidrato.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Tratamento de `NaN`, Sensores Congelados (*Frozen*) e Downsampling (3W)
1. **Split antes do pré-processamento estatístico:** Divisão por **instância** (nunca por amostra, para preservar dependência temporal e evitar *data leakage*):
   - Experimentos de *Clustering*: **60% treino, 20% validação, 20% teste** (por classe).
   - Experimentos de *Time-Shift*: **80% treino / 20% teste** na Classe 2; **50% treino / 50% teste** na Classe 8, testados contra um *pool* negativo contendo instâncias aleatórias de todas as classes `0`..`8`.
2. **Critério de variável *unassigned* (inutilizável na instância):**
   - Análise preliminar mostrou padrão bimodal de falhas de coleta: valores ausentes são $<3\%$ ou $100\%$ da instância.
   - Uma variável é marcada como *unassigned* se **missing $> 3\%$** OU se **frozen $> 95\%$** (proporção do valor único mais frequente em relação ao tamanho total do sinal).
   - Se $0 < \text{missing} \le 3\%$, os valores ausentes são preenchidos por **interpolação linear**.
   - Incidência real observada (Tabela 10): `P-PDG` congelada em 3,10% (Classe 1), 15,79% (Classe 2) e 1,19% (Classe 8); `P-MON-CKP` ausente em 36,84% (Classe 2); `T-JUS-CKP` ausente/congelada em 52,63% (Classe 2) e 3,57% (Classe 8).
3. **Padronização Z-score:** Calculada usando exclusivamente média e desvio-padrão dos dados de treino e aplicada à validação e ao teste.
4. **Downsampling por média móvel sem sobreposição:** Investigou-se fatores $1, 10, 50, 100$ e $200$ com LSTM mantida fixa. Não houve diferença estatística em $\mu_M$ até o fator **100**, que foi adotado (reduz 100x o volume de amostras, preservando tendência e acelerando o treino).
5. **Janelamento deslizante:**
   - Transformação em tensor 3D `(amostras, time_steps, variáveis)` com janela $L = 10$.
   - **Sem sobreposição** no pipeline de clustering; **com sobreposição** no pipeline de *time-shift*.

### 3.2 Medição de Aumento de Similaridade ($IS$)
Para comprovar que o clustering aumenta a homogeneidade intra-cluster em relação ao conjunto *baseline* $C^b_{x_i} = DS - C^0_{x_i}$ (sem instâncias *unassigned*), define-se o ganho de similaridade por variável ($j \in \{1, 2\}$) e global:
$$IS^{0j}_{x_i} = 100\left(1 - \frac{DTW(C^j_{x_i})}{DTW(C^b_{x_i})}\right), \qquad IS^{0j} = 100\left(1 - \frac{\mu(DTW(C^j_{x_i}),\; i=1,\dots,n_j)}{\mu(DTW(C^b_{x_i}),\; i=1,\dots,n_0)}\right)$$

---

## 4. Engenharia de Atributos (Features) e Modelos

Não há extração manual de atributos estatísticos; os modelos operam diretamente sobre as **séries temporais multivariadas janeladas e normalizadas** ($L=10$).

### 4.1 Pipeline de Clustering Multivariado (DTW/DBA + Apriori)
1. **DTW + k-means (DBA):** Cada variável $x_i$ ($i=0,\dots,4$) das instâncias de treino é agrupada independentemente em $k=2$ clusters ($C^1_{x_i}, C^2_{x_i}$) usando `tslearn` com centróides calculados por *DTW Barycenter Averaging* (DBA), gerando $2n$ clusters univariados (instâncias onde $x_i$ é *unassigned* não entram em nenhum dos dois clusters).
2. **Apriori para interseção de variáveis e instâncias:** Minera combinações frequentes de variáveis dentro dos clusters `1` (separadamente dos clusters `2`) cuja interseção de instâncias atinja o suporte mínimo $s$:
   - No 3W: $s = 0{,}35$ para os clusters `1` e `2` (ex.: Classe 1 gerou 31 subconjuntos no cluster 1 e 4 no cluster 2); $s = 0{,}70$ para o *baseline* $C^b$ (baseado apenas em disponibilidade).
   - No ICM: $s = 0{,}70$ (gerando 60 subconjuntos no cluster 1 e 90 no cluster 2 para *Cooler*).
3. **Seleção na validação:** Um *LSTM Autoencoder* é treinado para cada subconjunto retornado pelo Apriori; os melhores modelos por cluster ($M_1, M_2$) são selecionados pela métrica $\mu_M$ na validação (a validação e o teste **não** passam pelo clustering).

### 4.2 Modelos Avaliados e Hiperparâmetros
- **LSTM Autoencoder (Keras / TensorFlow):**
  - Treinado **exclusivamente com dados da classe de falha (positiva)**! Assim, **baixo erro de reconstrução (MSE)** indica pertencimento à falha-alvo, e erro acima do limiar indica classe negativa (normalidade ou outras falhas).
  - Arquitetura padrão (3W): `Time Steps = 10`, `Batch Size = 64` (2048 no ICM), Encoder `32 / 16` unidades, Decoder `16 / 32` unidades, `Epochs = 100`, `Learning Rate = 0.0001` (`0.0002` no ICM), otimizador `Adam`, perda `MSE`.
  - *Grid search* analisado na Classe 2: `Epochs` $[10, 20, 30]$, `LR` $[0.01, 0.001, 0.0001]$, `Batch Size` $[16, 32, 64]$.
- **One-Class SVM (scikit-learn, apenas nos experimentos de *Time-Shift*):**
  - Treinado na classe de falha; saída nativa $\{-1, +1\}$ (dispensa limiar manual). Hiperparâmetros: `kernel = 'rbf'`, `nu = 0.1`, `gamma = 'auto'`.

### 4.3 Estratégias de Fusão de Classificadores
- **Fusão #1 ($M_3$):** Combinação lógica `OR` das predições de $M_1$ e $M_2$ ($M_3 = M_1 \lor M_2$).
- **Fusão #2 (SFS):** *Sequential Forward Selection* a partir do melhor modelo $MO_0$, agregando sequencialmente modelos do *pool* via `OR` se houver ganho na métrica.
- **Fusão #3 ($M_{11'}, M_{22'}$):** Treina modelos complementares $M'_1, M'_2$ nas instâncias excluídas pelo clustering ($C'_1, C'_2$) usando as mesmas variáveis selecionadas para $M_1, M_2$, e aplica `OR` ($M_{11'} = M_1 \lor M'_1$, $M_{22'} = M_2 \lor M'_2$).

### 4.4 Regra do *Time-Shift* de Rótulos
Seja $r \in \{0, 1\}$ o rótulo original (negativo/positivo) e $t_1$ o instante da transição $0 \to 1$. Normaliza-se cada variável $y_i$ entre 0 e 1, e seleciona-se a variável com menor índice médio de resposta rápida:
$$I(i) = \begin{cases} \text{RMSE}(r - y_i), & \text{se } y_i(t_1) = 0 \\ \text{RMSE}(r - |y_i - 1|), & \text{se } y_i(t_1) = 1 \end{cases}$$
No treino, os rótulos de normalidade são estendidos (deslocados) até que a variável selecionada atinja o percentual $\gamma \in (0, 1]$ de sua excursão total (onde $\gamma = 1{,}0$ significa rótulo original sem deslocamento).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Métricas Propostas
Além de `F1-score` e `Specificity` ($TN / (TN + FP)$), a tese define duas métricas operacionais essenciais:
1. **IIP (*Instances Identification Percentage*):** Porcentagem das instâncias-alvo de teste em que o modelo identifica **pelo menos 1 amostra de falha E pelo menos 10% das amostras normais iniciais** (impede que modelos que preveem "tudo falha" ou "tudo normal" obtenham notas altas).
2. **Métrica Composta $\mu_M$:**
   $$\mu_M = \frac{F_1 + \text{Specificity} + IIP}{3}$$
   *(Para classes 3 e 4 do 3W e para o dataset ICM, onde IIP não se aplica, $\mu_M = (F_1 + \text{Specificity})/2$.)*
3. **Tempo de Detecção (*Detection Time*):** Janela deslizante de $L = 60$ amostras; a falha é considerada detectada no timestamp da **primeira amostra** da janela em que $\ge 40\%$ das amostras forem classificadas como falha.

### 5.2 Resultados do Clustering por Similaridade no 3W (LSTM Autoencoder)

| Classe 3W | Modelo | Variáveis Selecionadas | % Instâncias (Treino / Val / Teste) | F1 | Specificity | IIP | $\mu_M$ | Ganho $IS$ / Ganho $\mu_M$ |
|---|---|---|---|---:|---:|---:|---:|---|
| **1 (BSW)** | $M_b$ (baseline) | `{0,1,2,3}` | 96,10% / 69,33% / 68,21% | 0,14 | 1,00 | 0,73 | 0,624 | — |
| **1 (BSW)** | $M_1$ | `{0,1,2}` | 37,66% / 77,83% / 74,58% | 0,66 | 0,98 | 0,54 | 0,725 | — |
| **1 (BSW)** | $M_2$ | `{0}` | 50,65% / 90,00% / 89,17% | 0,19 | 0,95 | 0,89 | 0,675 | — |
| **1 (BSW)** | **$M_3$ (Fusão #1)** | `{0,1,2}` $\lor$ `{0}` | — | **0,69** | 0,95 | 0,62 | **0,753** | **$IS$: +37% / $\mu_M$: +21%** |
| **2 (DHSV)** | $M_b$ (baseline) | `{0,1,2}` | 76,19% / 76,44% / 76,25% | 0,62 | 1,00 | 0,50 | 0,708 | — |
| **2 (DHSV)** | **$M_1$** | `{1,2}` | 42,86% / 76,44% / 77,08% | **0,76** | 0,99 | **0,83** | **0,858** | **$IS$: +84% / $\mu_M$: +21%** |
| **2 (DHSV)** | $M_2$ | `{1,2}` | 52,38% / 76,44% / 77,08% | 0,34 | 0,94 | 0,83 | 0,706 | — |
| **2 (DHSV)** | $M_3$ (Fusão #1) | — | — | 0,55 | 0,93 | 0,83 | 0,770 | — |
| **8 (Hidrato)** | $M_b$ (baseline) | `{0,1,2,3}` | 100% / 68,74% / 68,91% | 0,75 | 0,99 | 1,00 | 0,91 | — |
| **8 (Hidrato)** | **$M_1$** | `{1,2}` | 48,98% / 77,83% / 74,86% | **0,80** | 0,98 | 1,00 | **0,93** | **$IS$: +17% / $\mu_M$: +2%** |
| **8 (Hidrato)** | $M_2$ | `{0}` | 48,98% / 90,00% / 88,61% | 0,71 | 0,89 | 1,00 | 0,87 | — |
| **8 (Hidrato)** | $M_3$ (Fusão #1) | — | — | 0,78 | 0,88 | 1,00 | 0,89 | — |

**Resumo das 7 classes avaliadas no 3W (Tabela 17 — ganho médio global de 10% em $\mu_M$):**
- **Classe 3:** $M_b$ ($\mu_M=0{,}80$, $F_1=0{,}60$, Spec $=1{,}0$) $\to$ **$M_2$** ($\mu_M=\mathbf{0{,}91}$, $F_1=0{,}83$, Spec $=1{,}0$).
- **Classe 4:** $M_b$ ($\mu_M=\mathbf{0{,}91}$, $F_1=0{,}81$) $\to$ $M_1$ ($\mu_M=0{,}90$), $M_2$ ($\mu_M=0{,}73$) — sem ganho pela ausência de padrão temporal.
- **Classe 5:** $M_b$ ($\mu_M=0{,}64$, $F_1=0{,}92$, $IIP=0{,}01$) $\to$ $M_1$ ($\mu_M=0{,}63$, $IIP=0{,}10$), $M_2$ ($\mu_M=0{,}57$, $IIP=0{,}12$).
- **Classe 6:** $M_b$ ($\mu_M=0{,}68$, $F_1=0{,}77$, $IIP=0{,}31$) $\to$ **$M_1$** ($\mu_M=\mathbf{0{,}74}$, $F_1=0{,}61$, $IIP=0{,}64$).
- **Validação cruzada (12 execuções, Classe 2):** Teste Wilcoxon ($p = 0{,}0522$) e Paired t-test ($p = 0{,}0404$) confirmaram superioridade estatística de $M_2$ sobre $M_b$; após *grid search* de hiperparâmetros na Classe 2, $M_2$ (`epochs=30, lr=0.001, batch=64`) atingiu $\mu_M = \mathbf{0{,}92}$ (+30% vs. $M_b$ com 0,69).

### 5.3 Resultados do *Time-Shift* de Rótulos (Classes 2 e 8 do 3W)

**Classe 2 (DHSV — 1.794.670 amostras negativas, 12.220 positivas, 81 instâncias de teste):**

| Modelo | $\gamma$ | F1 | Specificity | IIP | $\mu_M$ | Tempo de Detecção (% transiente) | Acurácia |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM Autoencoder | 1,00 (orig.) | 0,5829 | 0,9938 | 100% | 0,8579 | 123 s (2,84%) | 0,9924 |
| LSTM Autoencoder | 0,70 | 0,8887 | 0,9992 | 100% | 0,9626 | 207 s (4,78%) | 0,9985 |
| **LSTM Autoencoder** | **0,60** | **0,9360** | **1,0000** | **100%** | **0,9787** | **191 s (4,41%)** | **0,9992** |
| OCSVM | 1,00 (orig.) | 0,8880 | 1,0000 | 100% | 0,9627 | 355 s (8,20%) | 0,9986 |
| OCSVM | 0,70 | 0,7952 | 1,0000 | 100% | 0,9317 | 574 s (13,26%) | 0,9977 |

**Classe 8 (Hidrato — 1.835.592 amostras negativas, 982.761 positivas, 112 instâncias de teste):**

| Modelo | $\gamma$ | F1 | Specificity | IIP | $\mu_M$ | Tempo de Detecção (% transiente) | Acurácia |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM Autoencoder | 1,00 (orig.) | 0,9055 | 0,9480 | **0,00%** | 0,6178 | 23.046 s (100%) | 0,9339 |
| LSTM Autoencoder | 0,85 | 0,6073 | 1,0000 | 100,00% | 0,8691 | **13.416 s (58,21%)** | 0,8033 |
| **LSTM Autoencoder** | **0,80** | **0,6136** | **1,0000** | **100,00%** | **0,8712** | **13.676 s (59,34%)** | 0,8056 |
| OCSVM | 1,00 (orig.) | 0,8715 | 0,9626 | 28,20% | 0,7054 | 20.211 s (87,70%) | 0,9150 |
| **OCSVM** | **0,90** | **0,5645** | **1,0000** | **100,00%** | **0,8548** | **14.868 s (64,51%)** | 0,8895 |

*Comparação com literatura (Tabela 26):* Na Classe 2, LSTM ($\gamma=0{,}6$) obteve Acurácia `0,9992`, F1 `0,9360`, IIP `1,00`, superando RF de Marins et al. (2021) (`0,8708` / `-` / `0,58`) e DT de Turan & Jäschke (2021) (`0,6000` / `0,4900` / `-`). Na Classe 8, LSTM ($\gamma=0{,}8$) atingiu média(Acc, IIP) = `0,9028` vs. RF `0,8629`, enquanto $\gamma=0{,}9$ deu IIP `0,00` apesar de F1 `0,9531` (armadilha de métrica isolada).

### 5.4 Validação no Dataset Hidráulico (ICM)
- Clustering reduziu de **17 variáveis para 1 a 3 variáveis**, elevando o F1-Score em todas as classes: *Cooler* `0,74 -> 1,00` (+35%), *Valve* `0,47 -> 0,85` (+57%), *Leakage* `0,53 -> 0,87` (+64%), *Accumulator* `0,74 -> 0,78` (+5%).
- **Fusão #3 ($M_{11'} / M_{22'}$)** foi a melhor estratégia de fusão: *Cooler* `1,00` ($M_{22'}$, +35%), *Valve* `0,89` ($M_{22'}$, +89%), *Leakage* `0,98` ($M_{11'}$, +85%), *Accumulator* `0,83` ($M_{11'}$, +12%). Fusão #2 (SFS) não superou os modelos individuais.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha de Métricas Isoladas (`detection`):** Acurácia e até mesmo F1-score isolados podem mascarar modelos inúteis em produção (ex.: na Classe 8 com $\gamma=1{,}0$, o LSTM teve F1 `0,9055` e Acurácia `0,9339`, mas **IIP = 0%**, ou seja, falhou em distinguir o período normal inicial do período de falha em 100% das instâncias). **Lição:** O motor de avaliação do Copilot deve medir obrigatoriamente **IIP** (ou detecção de transição normal $\to$ anomalia) e **tempo de detecção em janela deslizante** ($L=60\text{ s}$, limiar $\ge 40\%$), além de F1/Precision/Recall.
2. **Qualidade de Dados e Sensoriamento Real (`replay` & `detection`):** Mesmo com 8 colunas no Parquet/CSV do 3W, variáveis de *gas-lift* são frequentemente inaplicáveis a poços surgentes, e `T-JUS-CKP` / `P-MON-CKP` sofrem mais de 36–52% de ausência/congelamento na Classe 2. **Lição:** Nossa camada de *Replay* e *Feature Engineering* não pode exigir disponibilidade simultânea dos 5–8 sensores; modelos LightGBM ou submodelos por subconjunto de sensores (`{P-TPT, T-TPT}`, `{P-PDG}`) devem lidar graciosamente com *unassigned variables* (critério $>3\%$ ausentes ou $>95\%$ congelamento).
3. **Sobreposição na Transição `+100` (`detection`):** O rótulo transiente `+100` em falhas lentas (Classe 8 — Hidratos) começa muito antes de haver assinatura clara nos sensores. Treinar modelos considerando os primeiros minutos do `+100` como idênticos à falha plena contamina a fronteira de decisão e gera falsos positivos em operação normal. **Lição:** Avaliar *time-shift* de rótulos ou ponderação progressiva no treino para eventos de dinâmica lenta (Classes 1, 5, 7, 8).
4. **Custo de DTW/DBA em Multiclasse (`detection`):** O próprio autor reconhece (Seção 6.3) que aplicar clustering DTW+Apriori em classificadores multiclasse (exigindo combinações entre clusters positivos e negativos) é computacionalmente proibitivo; além disso, **Classe 4** não se beneficia de agrupamento por forma temporal por ser aperiódica. **Lição:** Para o Copilot (LightGBM multiclasse), usar os achados físicos (ex.: subgrupos heterogêneos dentro da Classe 1 onde `T-TPT` sobe ou desce) como inspiração para *features* estatísticas/tendência e estratificação de validação, sem tentar clustering DTW combinatório no treino multiclasse.
5. **Visualização de Alarme e Tempo de Resposta (`ui`):** A definição formal de disparo de alarme na Seção 5.10.1 (persistência de $\ge 40\%$ de amostras anômalas em uma janela de 60 s, retrocedendo o timestamp de detecção para o início da janela) casa diretamente com a filosofia ISA-18.2 anti-*chattering* da nossa UI de Sala de Controle.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Páginas (PDF) | Conteúdo Principal |
|---|---:|---|
| Pré-textuais (Resumo, Abstract, Listas, Sumário) | 1–22 | Ficha de aprovação, resumo PT/EN, listas de 62 figuras, 47 tabelas e siglas |
| **Cap. 1 – Introduction** | 23–29 | Problema de classificação de MTS, subconceitos, *class overlapping* (Fig. 2), hipóteses e objetivos |
| **Cap. 2 – One-class Classification** | 31–36 | Taxonomia OCC (densidade, fronteira, reconstrução), equações LSTM (Eq. 2.1–2.6), LSTM-AE (Eq. 2.7), OCSVM (Eq. 2.8–2.14) |
| **Cap. 3 – Time Series Clustering** | 37–44 | DTW (Eq. 3.1–3.4), k-means + DBA, algoritmo Apriori para MTS (Tabelas 1–5) |
| **Cap. 4 – Ensembles of One-Class Classifiers** | 45–47 | Arquitetura MCS (geração, seleção, fusão — Fig. 5), DCS/DES/MODES |
| **Cap. 5 – Methodology** | 49–62 | Pré-processamento, $IS$ (Eq. 5.2–5.5), janelamento $L=10$, Fusões #1–#3 (Figs. 8–10), *Time-Shift* (Fig. 11), métricas F1/Spec/IIP/$\mu_M$/Detection Time (Eq. 5.6–5.10, Fig. 12) |
| **Cap. 6 – Applications and Results** | 63–112 | **6.1 3W Dataset** (pp. 63–93: Tabelas 7–26, Figs. 13–40); **6.2 Hydraulic System ICM** (pp. 93–111: Tabelas 27–47, Figs. 41–62); **6.3 Limitações** (pp. 111–112) |
| **Cap. 7 – Conclusion & References** | 113–119 | Síntese quantitativa, trabalhos futuros e referências bibliográficas |
