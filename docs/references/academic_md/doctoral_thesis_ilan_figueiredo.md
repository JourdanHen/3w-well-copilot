---
title: "Uma Nova Abordagem de Inteligência Artificial Baseada em Autoaprendizagem Profunda para Manutenção Preditiva em um Ambiente de Produção de Petróleo e Gás Offshore"
author: "Ilan Sousa Figueirêdo"
advisor: "Prof. Dr. Erick Giovani Sperandio Nascimento (Orientador); Prof.ª Dr.ª Lílian Lefol Nani Guarieiro (Coorientadora)"
year: 2023
institution: "Centro Universitário SENAI CIMATEC — Programa de Pós-Graduação Stricto Sensu em Modelagem Computacional e Tecnologia Industrial"
degree_type: "doctoral_thesis"
original_language: "pt"
page_count: 142
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_ilan_figueiredo.pdf"
classes_3w_covered: [0, 2, 6]
variables_3w_used: ["P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL"]
models_evaluated: ["C-AMDATS", "Luminol Bitmap", "SAX-REPEAT", "k-NN", "Bootstrap", "RRCF", "CNN-1D", "CNN1D-LSTM", "MLP", "Autoaprendizagem Profunda (Self-Learning)"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Uma Nova Abordagem de Inteligência Artificial Baseada em Autoaprendizagem Profunda para Manutenção Preditiva em um Ambiente de Produção de Petróleo e Gás Offshore

**Ficha Técnica:**
- **Autor:** Ilan Sousa Figueirêdo
- **Orientação:** Prof. Dr. Erick Giovani Sperandio Nascimento (SENAI CIMATEC) e Prof.ª Dr.ª Lílian Lefol Nani Guarieiro (SENAI CIMATEC)
- **Banca Examinadora (16/02/2023):** Prof. Dr. Erick Giovani Sperandio Nascimento (SENAI CIMATEC), Prof.ª Dr.ª Lílian Lefol Nani Guarieiro (SENAI CIMATEC), Prof. Dr. Alex Álisson Bandeira Santos (SENAI CIMATEC), Prof. Dr. Fernando Luiz Pellegrini Pessoa (SENAI CIMATEC), Prof. Dr. Fábio Borges de Oliveira (LNCC) e Prof. Dr. Ricardo Emanuel Vaz Vargas (PETROBRAS).
- **Instituição:** Centro Universitário SENAI CIMATEC — Programa de Pós-Graduação *Stricto Sensu* em Modelagem Computacional e Tecnologia Industrial, Salvador/BA, 2023.
- **Infraestrutura Computacional:** Supercomputador AIRIS (*Artificial Intelligence Repsol Sinopec Brazil Integrated System*), Centro de Supercomputação e Inovação Industrial (CS2I) do SENAI CIMATEC — CPU Intel(R) Xeon(R) Gold 6148 @ 2.40GHz, 376 GB RAM, Python 3.6.
- **Nota de Extração de Texto:** A tese segue o formato de coletânea de 4 manuscritos. Os **Manuscritos 1** (págs. PDF 45–66 / doc 33–56) e **4** (págs. PDF 110–126 / doc 100–116) estão incorporados no PDF como imagens sem camada de texto extraível (`page_text` vazio). Todo o conteúdo dos Capítulos 1, 2, 3.1.2 (Manuscrito 2), 3.1.3 (Manuscrito 3), 4, 5 e Apêndice A foi extraído integralmente via texto.

---

## 1. Problema, Escopo e Contribuição Central

### Problema Abordado
Em ambientes industriais offshore de Óleo e Gás (O&G), séries temporais multivariadas coletadas por sistemas supervisórios (PI / SCADA) raramente possuem rótulos confiáveis de estado operacional (`normal` vs. `falha` ou tipo específico de falha). A rotulagem manual exige tempo extensivo de engenheiros especialistas sobrecarregados e está sujeita a imprecisões temporais nos relatórios operacionais (resolução de minuto e atraso entre o evento físico e o registro em sala de controle). Isso inviabiliza o uso direto de modelos puramente supervisionados de Aprendizagem Profunda em grande escala.

### Escopo e Base 3W Utilizada
A tese é estruturada em duas grandes frentes (4 manuscritos + Apêndice A):
1. **Aprendizagem Não Supervisionada (Manuscritos 1, 2 e 3):** Avaliação comparativa de 6 algoritmos (`C-AMDATS`, `Luminol Bitmap`, `SAX-REPEAT`, `k-NN`, `Bootstrap`, `RRCF`) para reconhecimento automático de padrões anômalos e apoio à rotulagem inicial:
   - *Manuscrito 1 (IntechOpen, 2020):* Estudo inicial em séries meteorológicas e máquinas rotativas *(páginas em imagem no PDF)*.
   - *Manuscrito 2 (JSCI, 2021 / Rio Oil & Gas 2020):* 4 estudos de caso reais de um turbogerador de 28 sensores do **FPSO P-50** (Campo de Albacora Leste, Bacia de Campos — Petrobras / Repsol Sinopec).
   - *Manuscrito 3 (OTC-31297-MS, 2021):* Aplicação na base pública **Petrobras 3W** (Vargas et al., 2019), utilizando **exclusivamente 5 instâncias reais (`WELL`)** de 3 poços surgentes naturais da UO-ES, cobrindo **Classe 0 (Normal)**, **Classe 2 (Fechamento Espúrio de DHSV — `SC-DHSV`)** e **Classe 6 (Restrição Rápida em Choke de Produção — `QR-PCK`)**. Não foram usadas instâncias `SIMULATED` nem `DRAWN` nos experimentos reportados em texto.
2. **Aprendizagem Semi-Supervisionada / Autoaprendizagem Profunda (Manuscrito 4 + Apêndice A):**
   - Proposição de um modelo semi-supervisionado de **autoaprendizagem profunda (*deep self-learning*)** com **CNN-1D** e **CNN1D-LSTM** (comparado à **MLP** no Apêndice A) para classificar séries temporais multivariadas não rotuladas do 3W.
   - **Ciclo em 4 etapas (Cap. 1 / Resumo):**
     1. Separação aleatória de uma pequena porção inicial de dados não rotulados da base 3W.
     2. Aplicação de algoritmo não supervisionado (`C-AMDATS`) para gerar pseudo-rótulos iniciais (normal vs. anômalo).
     3. Ciclo iterativo de aprendizagem profunda supervisionada: treinamento com pseudo-rótulos, predição sobre novos lotes não rotulados e filtragem via **Camada de Confiança** baseada nas probabilidades da função de ativação **Softmax** para incorporar apenas as predições mais confiáveis como novos pseudo-rótulos.
     4. Critério de parada e emprego de **Transfer Learning** para incorporar novas classes de falha (evoluindo de classificação binária `Normal` vs. `QR-PCK` para multiclasse `Normal`, `QR-PCK` e `SC-DHSV`).

### Contribuição Central
Demonstrar que a combinação de agrupamento multivariado não supervisionado (`C-AMDATS`) com autoaprendizagem profunda iterativa via camada de confiança Softmax e *Transfer Learning* alcança desempenho equiparável ao aprendizado supervisionado clássico (**96% de acurácia** e **98% de AUC-PRC** no semi-supervisionado vs. **99% de acurácia** e **97% de AUC-PRC** no supervisionado, segundo o Resumo e Capítulo 4), eliminando a necessidade de rotulagem manual massiva por especialistas.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### Contexto dos Poços Surgentes Naturais (*Naturally Flowing Wells*)
- Poços surgentes naturais possuem pressão de reservatório suficiente para elevar hidrocarbonetos à superfície sem elevação artificial contínua (bombeio mecânico, *gas lift* ou BCS), embora possam operar de modo intercalado com elevação artificial.
- Possuem menor instrumentação, menos malhas de controle e menor automação que plataformas/equipamentos rotativos de superfície.
- Os dados reais da base 3W analisados no Manuscrito 3 foram extraídos do sistema *Plant Information* (PI) da Unidade Operacional do Espírito Santo (UO-ES) à taxa de **1 Hz** (1 amostra/segundo).

### Eventos 3W Analisados e Mecanismos Físicos
1. **Fechamento Espúrio de DHSV — *Spurious Closure of Downhole Safety Valve* (`SC-DHSV`, Classe 2):**
   - A DHSV é uma válvula de segurança de subsuperfície instalada na coluna de produção para fechamento de emergência do poço ou desconexão física em cenários catastróficos na superfície.
   - Falhas espúrias fecham a válvula inadvertidamente sem comando ou aviso na superfície (por exemplo, queda de pressão no atuador hidráulico).
   - A detecção automática viabiliza procedimentos operacionais de reabertura rápida, evitando perdas prolongadas de produção e custos adicionais.
2. **Restrição Rápida em Choke de Produção — *Quick Restriction in Production Choke* (`QR-PCK`, Classe 6):**
   - A válvula *choke* de produção (`PCK`) fica no início da unidade de produção para controlar a vazão do poço na superfície.
   - Quando operada manualmente, pode sofrer restrições rápidas indesejadas, impactando diretamente a produção de O&G e exigindo detecção rápida para reversão da falha.

### Sensores Utilizados e Assinaturas Observadas
Das 8 tags originais do 3W, apenas **5 variáveis** estavam disponíveis nos eventos reais selecionados (Manuscrito 3, Tabela 1):

| Variável 3W | Descrição | Unidade | Observação de Disponibilidade |
| :--- | :--- | :---: | :--- |
| `P-TPT` | Pressão no transdutor de temperatura/pressão (`TPT`) | Pa | Presente nos 5 datasets |
| `T-TPT` | Temperatura no transdutor (`TPT`) | °C | Presente nos 5 datasets |
| `P-MON-CKP` | Pressão a montante da choke de produção (`CKP`) | Pa | Presente nos 5 datasets |
| `T-JUS-CKP` | Temperatura a jusante da choke de produção (`CKP`) | °C | Presente nos 5 datasets |
| `P-JUS-CKGL` | Pressão a jusante da choke de gas lift (`CKGL`) | Pa | **Ausente** nos Datasets 3 e 5 (`WELL-00004`) |

- **Regime transiente vs. estacionário:** No 3W, cada evento anômalo possui até três períodos: `normal`, `faulty transient` (pré-evento/evento em curso) e `faulty steady state` (regime permanente após o evento). No Manuscrito 3, os autores fundiram `faulty transient` e `faulty steady state` em uma única classe de falha (`Class 1` binária), registrando picos abruptos ascendentes ou descendentes nas séries multivariadas logo no início da linha vermelha que marca a transição para a falha.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### Inventário dos 5 Datasets Reais do 3W (Manuscrito 3)
Extraídos sem pré-processamento prévio de limpeza do PI da UO-ES a **1 Hz**:

| Dataset ID | Arquivo 3W | Tipo de Falha (Original 3W) | Início – Fim | Desbalanceamento (% Falha) | Pontos Totais | Variáveis | Linhas |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | `WELL-00002_20140301151700` | `QR-PCK` (Classe 6) | 01/03/2014 15:17:00 – 18:28:17 (3h11m17s) | 13,6% | 57.390 | 5 | 11.478 |
| **2** | `WELL-00002_20140212170333` | `QR-PCK` (Classe 6) | 12/02/2014 17:03:33 – 23:49:42 (6h46m09s) | 38,1% | 121.850 | 5 | 24.370 |
| **3** | `WELL-00004_20171031181509` | `QR-PCK` (Classe 6) | 31/10/2017 18:15:09 – 19:14:54 (59m45s) | 24,5% | 14.344 | 4 | 3.586 |
| **4** | `WELL-00009_20170313160804` | `SC-DHSV` (Classe 2) | 13/03/2017 16:08:04 – 18:00:21 (1h52m17s) | 47,4% | 33.690 | 5 | 6.738 |
| **5** | `WELL-00004_20171031200059` | `QR-PCK` (Classe 6) | 31/10/2017 20:00:59 – 20:28:56 (27m57s) | 49,3% | 6.712 | 4 | 1.678 |

### Limpeza, Tratamento de `NaN` e Reamostragem
- **Manuscrito 3 (3W):** Nos 5 eventos selecionados não havia `NaN` nas colunas das variáveis medidas, mas havia alguns `NaN` na coluna `class`. Pontos localizados entre os períodos `faulty transient` e `faulty steady state` foram rotulados como falha e os demais como normal.
- **Manuscrito 2 (FPSO P-50, 28 sensores, 1–30 Hz):** Os sensores eram dessincronizados (até 5,81% de `NaN` no total e até 15,83% dentro da zona de falha do Dataset III). Foi aplicada **reamostragem por média de 1 minuto**:
  $$\bar{x} = \frac{1}{n} \sum_{t_0 \le t_i < t_0 + 1\text{ min}} x_i$$
  seguida de **interpolação linear** para preenchimento de `NaN`.
- **Normalização e Janelamento (Cap. 2 e Manuscritos 2/3):**
  - Para `Luminol Bitmap` e `SAX-REPEAT`, aplica-se **Z-Score** ($Z = \frac{x - \mu}{\sigma}$) e redução dimensional via **PAA** (*Piecewise Aggregate Approximation*, média de seções de tamanho igual) + janelas deslizantes *lead/lag*.
  - Para redes profundas (LSTM e CNN-1D no Cap. 2 / Manuscrito 4), as séries multivariadas $X \in \mathbb{R}^{n \times m}$ são remodeladas em tensores 3D com parâmetro `lookback` (`amostras × passos temporais × atributos`).
  - **Prevenção de vazamento e avaliação:** No aprendizado não supervisionado, os rótulos verdadeiros do 3W são usados **exclusivamente na etapa de avaliação** (*benchmarking*). No Apêndice A (MLP), os resultados de teste foram obtidos em dados retidos que não passaram pelo treinamento (`dados de teste`), mas detalhes minuciosos do particionamento por poço ou evento do Manuscrito 4 não constam na camada de texto (páginas em imagem).

---

## 4. Engenharia de Atributos (Features) e Modelos

Não foi realizada extração manual de *features* estatísticas clássicas nos manuscritos em texto: os algoritmos operam diretamente sobre os sinais multivariados brutos (ou reamostrados / normalizados via Z-score + PAA/SAX).

### Modelos Não Supervisionados Avaliados (Manuscritos 2 e 3)
1. **C-AMDATS (*Cluster-based Algorithm for Anomaly Detection in Time Series Using Mahalanobis Distance*):**
   - Divide a série temporal em subgrupos de tamanho inicial (`ICS`, ex.: `60 s` no 3W ou `30 min` no FPSO P-50) e reconstrói iterativamente os grupos atribuindo amostras ao centroide mais próximo pela **Distância de Mahalanobis** (que incorpora a matriz de covariância $S^{-1}$ e evita o viés esférico/circular da distância Euclidiana):
     $$d_M = \sqrt{(\vec{x} - \vec{\mu})^T S^{-1} (\vec{x} - \vec{\mu})}$$
   - Mescla clusters similares quando o módulo da diferença entre coordenadas dos centroides é $\le \sigma \cdot \text{Clustering Factor}$.
   - Calcula o **Anomaly Score** de cada padrão $p$:
     $$AS_p = \frac{|T|}{|p|}$$
     onde $|T|$ é o tamanho total da série e $|p|$ o tamanho do padrão. Padrões raros recebem scores maiores.
   - **Hiperparâmetros ótimos no 3W (Tabela 4 do Manuscrito 3):** `ICS = 60 s` (todos os 5 casos); `Clustering Factor = 2.2` (#1), `1.8` (#2, #4, #5) e `0.8` (#3).
2. **Luminol Bitmap:** Z-Score + PAA + discretização SAX (alfabeto fixo de 4 símbolos `a,b,c,d`) em janelas *lead/lag*, contagem de subpalavras em grade bitmap RGB e distância quadrática entre bitmaps ($Dist(BA, BB) = \sum (BA_{ij} - BB_{ij})^2$). Ótimo no 3W: `Detector Score = 0.1`, `Precision = 10` (100 no #2), `Window Size = 100` (1000 no #4), `Chunk Size = 1` ou `100`.
3. **SAX-REPEAT:** Aplica SAX separadamente a cada dimensão, combina subpalavras multivariadas e agrupa via *k-means*, aplicando o mesmo $AS_p = |T|/|p|$ do C-AMDATS. Ótimo no 3W: `Window Size = 100–250`, `PAA Size = 2`, `Alphabet Size = 2–4`.
4. **k-NN não supervisionado:** Soma das distâncias Euclidianas aos $k$ vizinhos mais próximos como score de anomalia, com limiar pelo parâmetro `contamination`. Ótimo no 3W: `k = 500` (100 no #2), `contamination = 0.2–0.3`.
5. **Bootstrap:** Reamostragem com reposição ($\delta^* = \bar{x}^* - \bar{x}$) para estimar intervalos de confiança ($90\%, 95\%, 99\%$) com 100–400 iterações; pontos fora do intervalo são marcados como anomalias.
6. **RRCF (*Robust Random Cut Forest*):** Ensemble de árvores aleatórias (`55` ou `220` árvores, `Tree Size = 128` ou `256`, `Shingle Size = 4`), usando profundidade média do corte como score de anomalia.

*Nota metodológica:* `Luminol Bitmap`, `k-NN`, `Bootstrap` e `RRCF` são univariados; por isso, foram executados por variável e tiveram suas métricas médias calculadas para comparação com `C-AMDATS` e `SAX-REPEAT` (nativamente multivariados). O critério de seleção de hiperparâmetros foi **AUC-PRC**.

### Modelos Profundos e Arquitetura Semi-Supervisionada (Manuscrito 4 e Apêndice A)
- **Topologias avaliadas no Manuscrito 4:** `CNN-1D` e `CNN1D-LSTM` *(diagramas e hiperparâmetros detalhados estão nas páginas 110–126 em formato imagem)*.
- **Topologia MLP reproduzida no Apêndice A (para comparação):**
  `Input` $\rightarrow$ `Dropout (10%)` $\rightarrow$ `Dense (400, ReLU)` $\rightarrow$ `Dropout (20%)` $\rightarrow$ `Dense (400, ReLU)` $\rightarrow$ `Dropout (20%)` $\rightarrow$ `Dense (500, ReLU)` $\rightarrow$ `Dropout (30%)` $\rightarrow$ `Dense (Rótulos, Softmax)`.
- **Mecanismo de Autoaprendizagem (Self-Learning):** Uso da camada **Softmax** como filtro de confiança para incorporar iterativamente apenas predições de alta confiança ao conjunto pseudo-rotulado, seguido de **Transfer Learning** para adicionar a classe `SC-DHSV` ao modelo previamente treinado para `Normal` vs. `QR-PCK`.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Benchmark Não Supervisionado na Base 3W (Manuscrito 3 — Média dos 5 Casos Reais)

| Algoritmo | ACC (%) | PR (%) | REC (%) | F1 (%) | SP (%) | AUC-ROC (%) | AUC-PRC (%) | Tempo Médio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C-AMDATS** | **99,3 ± 1,0** | **98,7 ± 2,8** | **99,0 ± 1,4** | **98,9 ± 1,3** | **99,0 ± 1,4** | **99,1 ± 0,9** | **98,0 ± 2,7** | 670,8 ± 782,6 |
| **SAX-REPEAT** | 80,4 ± 10,5 | 68,1 ± 21,5 | 78,7 ± 17,9 | 71,1 ± 15,9 | 78,7 ± 17,9 | 80,8 ± 12,0 | 62,3 ± 22,0 | 37,0 ± 66,4 |
| **k-NN** | 76,5 ± 14,2 | 71,4 ± 22,3 | 50,0 ± 21,0 | 57,1 ± 20,9 | 50,0 ± 21,0 | 71,1 ± 13,2 | 61,7 ± 14,9 | 3,1 ± 1,7 |
| **Bootstrap** | 76,0 ± 11,8 | 75,5 ± 16,0 | 59,2 ± 12,2 | 59,2 ± 12,2 | 64,0 ± 11,3 | 72,8 ± 9,7 | 64,1 ± 9,0 | **0,5 ± 0,2** |
| **Luminol Bitmap** | 67,0 ± 7,3 | 57,5 ± 20,1 | 67,4 ± 7,7 | 58,0 ± 12,7 | 67,4 ± 7,7 | 66,4 ± 6,8 | 49,4 ± 18,1 | 61,2 ± 40,0 |
| **RRCF** | 64,0 ± 12,2 | 43,1 ± 16,9 | 12,4 ± 1,0 | 12,4 ± 1,0 | 18,4 ± 2,9 | 51,8 ± 1,1 | 35,9 ± 15,5 | 2.127,0 ± 2.945,8 |

**Desempenho detalhado do `C-AMDATS` por estudo de caso do 3W (Tabela 5 e 6 do Manuscrito 3):**

| Caso 3W | Tipo | ACC (%) | PR (%) | REC (%) | F1 (%) | AUC-ROC (%) | AUC-PRC (%) | Tempo (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 (`WELL-00002`, 13,6% falha)** | `QR-PCK` | 99,5 | 100,0 | 96,7 | 98,3 | 98,3 | 97,1 | 2.159,5 |
| **#2 (`WELL-00002`, 38,1% falha)** | `QR-PCK` | 97,5 | 93,7 | 100,0 | 96,8 | 97,9 | 93,7 | 98,9 |
| **#3 (`WELL-00004`, 24,5% falha)** | `QR-PCK` | 99,9 | 100,0 | 99,7 | 99,8 | 99,8 | 99,7 | 297,7 |
| **#4 (`WELL-00009`, 47,4% falha)** | `SC-DHSV` | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 739,8 |
| **#5 (`WELL-00004`, 49,3% falha)** | `QR-PCK` | 99,4 | 100,0 | 98,8 | 99,4 | 99,4 | 99,4 | 58,2 |

### 5.2 Benchmark Não Supervisionado no FPSO P-50 (Manuscrito 2 — 4 Casos Reais, 28 Sensores)

| Algoritmo | ACC (%) | PR (%) | REC (%) | F1 (%) | AUC-ROC (%) | AUC-PRC (%) | Tempo Médio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C-AMDATS** | **99 ± 1** | **91 ± 8** | **99 ± 1** | **94 ± 5** | **99 ± 1** | **90 ± 8** | 2.411,4 ± 4.026,7 |
| **SAX-REPEAT** | 98 ± 2 | 79 ± 22 | 88 ± 14 | 83 ± 18 | 93 ± 8 | 73 ± 26 | 156,5 ± 93,3 |
| **Bootstrap** | 95 ± 2 | 68 ± 18 | 76 ± 14 | 76 ± 14 | 86 ± 7 | 56 ± 16 | **3,4 ± 0,3** |
| **k-NN** | 94 ± 2 | 54 ± 17 | 83 ± 12 | 64 ± 15 | 89 ± 6 | 48 ± 18 | 12,3 ± 2,9 |
| **Luminol Bitmap** | 69 ± 6 | 27 ± 13 | 98 ± 4 | 39 ± 14 | 82 ± 3 | 26 ± 12 | 12,7 ± 5,1 |
| **RRCF** | 88 ± 4 | 20 ± 5 | 22 ± 7 | 22 ± 7 | 58 ± 3 | 11 ± 4 | 2.860,9 ± 2.035,1 |

### 5.3 Benchmark Semi-Supervisionado vs. Supervisionado e Ablation MLP (Resumo, Cap. 4 e Apêndice A)

- **Resultados globais (Manuscrito 4 — reportados no Resumo e Cap. 4 Conclusões):**
  - **Semi-supervisionado (Autoaprendizagem Profunda com `CNN-1D` / `CNN1D-LSTM`):** **96% de acurácia** (Resumo) e **98% de AUC-PRC** (Cap. 4).
  - **Supervisionado clássico (treinado com milhares de dados rotulados):** **99% de acurácia** (Resumo) e **97% de AUC-PRC** (Cap. 4).
  - **Custo computacional:** O modelo semi-supervisionado leva **8 a 10 vezes mais tempo** de desenvolvimento que o supervisionado por ser incremental/iterativo, sendo **75% a 85% desse tempo** consumido pela etapa não supervisionada (`C-AMDATS`).
  - *(Nota: As tabelas numéricas detalhadas de comparação entre `CNN-1D`, `CNN1D-LSTM` e supervisionado encontram-se nas páginas 110–126 em imagem, não extraíveis por texto).*

- **Reprodução com MLP no Apêndice A — Cenário Binário (`Normal` vs. `QR-PCK`, Tabela AP.A.1):**

| Classe | ACC (%) | Precision (%) | Recall (%) | F1-Score (%) | Specificity (%) | AUC-ROC (%) | AUC-PRC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 91,254 | 100,000 | 81,529 | 89,825 | 100,000 | 98,652 | 98,744 |
| **QR-PCK** | 91,254 | 85,755 | 100,000 | 92,331 | 81,529 | 98,652 | 98,423 |
| **Média ± DP** | **91,254 ± 0,000** | **92,877 ± 10,072** | **90,764 ± 13,060** | **91,078 ± 1,772** | **90,764 ± 13,060** | **98,652 ± 0,000** | **98,583 ± 0,227** |

- **Reprodução com MLP no Apêndice A — Cenário Multiclasse via Transfer Learning (`Normal`, `QR-PCK`, `SC-DHSV`, Tabela AP.A.2):**

| Classe | ACC (%) | Precision (%) | Recall (%) | F1-Score (%) | Specificity (%) | AUC-ROC (%) | AUC-PRC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 57,298 | 59,928 | 78,256 | 67,876 | 48,462 | 87,430 | 83,310 |
| **QR-PCK** | 57,298 | 36,598 | 17,869 | 24,014 | 84,088 | 69,303 | 49,778 |
| **SC-DHSV** | 57,298 | 63,664 | 70,203 | 66,774 | 81,276 | 89,975 | 83,783 |
| **Média ± DP** | **57,298 ± 0,000** | **53,397 ± 14,668** | **55,443 ± 32,788** | **52,888 ± 25,012** | **71,275 ± 19,807** | **82,236 ± 11,272** | **72,290 ± 19,498** |

*Conclusão do Apêndice A:* A MLP apresentou **underfitting** severo ao tentar expandir via *Transfer Learning* para multiclasse (`57,3%` de ACC e `24,0%` de F1 em `QR-PCK`), mostrando-se incapaz de atingir o desempenho das topologias temporais/convolucionais `CNN-1D` e `CNN1D-LSTM`.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Camada de Detecção (`detection` / LightGBM + TreeSHAP + ISA-18.2):**
   - **Custo vs. Acurácia do `C-AMDATS`:** Embora atinja `98,9%` de F1 médio no 3W sem rótulos, o `C-AMDATS` consome em média `670,8 s` (~11 min) no 3W e `2.411 s` (até `8.439 s`) no FPSO P-50 devido à inversão da matriz de covariância na distância de Mahalanobis — inviável para inferência online 1 Hz sem paralelização em GPU, mas excelente como ferramenta offline de triagem/pseudo-rotulagem.
   - **Fusão de regimes +100 (`transient` + `steady state`):** A tese agrupa o período transiente e o estacionário como uma única falha binária. Em um sistema operacional ISA-18.2, entretanto, o copilot precisa distinguir **início da anomalia (transiente)** para gerar alarme precoce e **regime pós-falha** para evitar *alarm flooding*.
   - **Sensores faltantes por poço (`P-JUS-CKGL` ausente em `WELL-00004`):** Modelos produtivos no 3W não podem assumir disponibilidade constante das 8 tags; nosso motor LightGBM deve lidar nativamente com `NaN`/tags ausentes ou usar imputação consciente.
   - **Falha de MLPs simples em multiclasse contínuo:** O Apêndice A prova empiricamente que redes densas puras (`MLP`) colapsam ao aprender múltiplas falhas (`57,3%` ACC), reforçando o uso de modelos baseados em árvores com janelas temporais (`LightGBM` + *features* de janela) ou arquiteturas sequenciais (`CNN-1D` / `LSTM`).
2. **Camada de Replay 1 Hz (`replay`):**
   - Os 5 eventos reais da tese têm taxa nativa de **1 Hz** e duram entre ~28 min (`WELL-00004_20171031200059`) e ~6h46 (`WELL-00002_20140212170333`), validando o ritmo de replay 1 Hz e oferecendo 5 casos reais específicos de `QR-PCK` (Classe 6) e `SC-DHSV` (Classe 2) com curvas conhecidas.
   - A observação sobre **dessincronização de sensores** (gerando até `15,83%` de `NaN` dentro de zonas de falha em dados reais de plataforma) alerta que o *replay* deve tolerar buracos/interpolações no stream.
3. **Camada Agente RAG de SOPs (`agent_rag`):**
   - Para `SC-DHSV` (Classe 2), o SOP deve orientar verificação da pressão do atuador hidráulico e protocolo de reabertura segura sem desconexão; para `QR-PCK` (Classe 6), o SOP deve enfatizar verificação de comando/operação manual da choke de produção (`CKP`) e reversão gradual para evitar perda de vazão.
4. **Camada de UI de Sala de Controle (`ui`):**
   - Relatórios manuais de sala de controle têm **resolução de 1 minuto** (sem segundos) e atraso humano variável após o início do evento. Na UI do copilot, a marcação temporal de eventos deve exibir timestamp em **segundos (1 Hz)** e permitir que o operador confirme ou ajuste o início real do alarme (*human-in-the-loop* inspirado na Camada de Confiança).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Conteúdo | Páginas PDF | Páginas Internas | Observações |
| :--- | :---: | :---: | :--- |
| **Pré-textuais, Resumo, Abstract, Listas e Sumário** | 1–12 | i–xii | Ficha catalográfica, banca, siglas e índice |
| **Cap. 1 — Introdução, Objetivos e Questões Norteadoras** | 13–17 | 1–5 | Contexto O&G, justificativa e organização |
| **Cap. 2 — Revisão Bibliográfica** | 18–43 | 6–31 | Séries temporais, MPd, MLP/RNN/LSTM/CNN, CS2I/AIRIS, Estado da Arte |
| **Cap. 3.1.1 — Manuscrito 1 (IntechOpen, 2020)** | 43–66 | 31–56 | Intro em texto (p. 43–44); corpo nas págs. **45–66 em imagem sem texto** |
| **Cap. 3.1.2 — Manuscrito 2 (JSCI — FPSO P-50)** | 67–92 | 57–82 | 28 sensores, 4 estudos de caso, Tabelas 1–6 completas |
| **Cap. 3.1.3 — Manuscrito 3 (OTC-31297-MS — Base 3W)** | 93–108 | 83–98 | 5 casos reais `WELL`, Classes 0/2/6, Tabelas 1–6 completas |
| **Cap. 3.2.1 — Manuscrito 4 (IEEE TPAMI — Deep Self-Learning)** | 109–126 | 99–116 | Intro em texto (p. 109); corpo nas págs. **110–126 em imagem sem texto** |
| **Cap. 4 — Conclusões e Trabalhos Futuros** | 127–128 | 117–118 | Resultados comparativos (98% vs 97% AUC-PRC), gargalo 75–85% |
| **Cap. 5 — Produção Científica e Referências** | 129–139 | 119–129 | 6 publicações do doutorado e bibliografia completa |
| **Apêndice A — Reprodução com MLP (Binário e Multiclasse)** | 140–142 | 130–132 | Arquitetura MLP, curvas de perda e Tabelas AP.A.1 e AP.A.2 |
