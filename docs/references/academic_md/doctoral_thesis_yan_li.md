---
title: "Predictive Analysis and Critical Event Monitoring in Large Dynamic Networks"
author: "Yan Li"
advisor: "Dr. Tingjian Ge; Dr. Cindy Chen"
year: 2023
institution: "University of Massachusetts Lowell (Computer Science Department)"
degree_type: "doctoral_thesis"
original_language: "en"
page_count: 152
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_yan_li.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-JUS-CKGL", "QGL"]
models_evaluated: ["VTeller (PGM/DBN)", "Cracking R-tree + JL Transform", "StateBasedEmbedding (TransE + Attention + Active Sets)", "Probabilistic State Machine (PSM) + AlignTrajectory (A*) + Dijkstra", "Sequential Association Rule Mining (SAR / GSP)", "ICPE / IC3E (Bayesian + Bloom Filters)", "Kernel SVM (KSVM)", "IL-Miner", "LSTM (Keras/TensorFlow)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Predictive Analysis and Critical Event Monitoring in Large Dynamic Networks

> **Aviso de Extração do PDF Original:** O PDF `doctoral_thesis_yan_li.pdf` possui codificação customizada de fontes na camada de texto extraível (`page_text`): caracteres alfabéticos do corpo apresentam deslocamento ASCII sistemático (corrigido durante a leitura) e **dígitos numéricos/símbolos matemáticos em texto corrido e na Tabela 4 (p. 137 do PDF) foram mapeados como espaços em branco pelo extrator**, permanecendo legíveis apenas os rótulos de eixos das figuras geradas em Matplotlib. Em estrita conformidade com a integridade factual, valores numéricos suprimidos na camada de texto são explicitamente marcados como `[não extraível no page_text]`.

**Ficha Técnica Resumida:**
- **Autor:** Yan Li (Ph.D. in Computer Science, University of Massachusetts Lowell, 2023).
- **Orientadores:** Dr. Tingjian Ge e Dr. Cindy Chen (banca: Dr. Xiangnan Kong).
- **Escopo Geral:** A tese propõe quatro frentes para análise preditiva em redes dinâmicas e fluxos multivariados (*data streams*): (1) predição de atributos não observados via Modelo Gráfico Probabilístico hierárquico (`VTeller`); (2) consultas *top-k* e agregadas em grafos de conhecimento virtuais via transformada JL e índice *cracking* R-tree; (3) predição de temporização de eventos (*Event Timing Prediction*) com grafo dinâmico de ordem de eventos, conjuntos ativos e *embeddings* com atenção; e (4) monitoramento de iminência de eventos críticos (*Critical Event Monitoring*) via Máquina de Estados Probabilística (`PSM`) aprendida continuamente.
- **Uso do Petrobras 3W Dataset:** As frentes (3) e (4) utilizam o **Petrobras 3W Dataset** (*Oil well data*, Vargas et al., 2019 — versão original com classes 0–8, referenciado como dataset público brasileiro de poços de petróleo, >1 GB e ~1 tupla/s) como um dos principais *benchmarks* reais de fluxo multivariado para validar previsão de eventos indesejáveis e monitoramento contínuo de iminência.

---

## 1. Problema, Escopo e Contribuição Central

A tese investiga o problema de detectar e antecipar eventos críticos em **fluxos de dados contínuos e multi-atributo** (*multi-attribute data streams*), nos quais:
1. Os padrões precursores de eventos críticos são **sutis, complexos e heterogêneos** entre subfluxos (*substreams*, ex.: diferentes poços, pacientes ou veículos), tornando impraticável exigir que o usuário especifique manualmente expressões regulares ou regras rígidas de *Complex Event Processing* (CEP).
2. É necessário responder, em tempo real e com baixa latência de atualização, **se um evento-alvo ocorrerá "em breve" ($r_1$, dentro de uma janela curta $\delta_1$) ou "muito depois" ($r_2$, após $\delta_2$)**, além de produzir um **escore contínuo de iminência** indicando o quão próximo o estado atual do fluxo está do evento crítico $e_C$.

### Contribuições Centrais Relevantes ao 3W
- **Descoberta automática de eventos relevantes compostos (`GetTopRelevantEvents`):** Combina *bitmaps*, amostragem por reservatório e busca $A^*$ guiada por *upper bound* analítico de **TF-IDF** para minerar combinações de eventos básicos (aumentos/quedas de sensores) que precedem eventos-alvo em 1 passada sobre o fluxo.
- **Grafo Dinâmico de Ordem de Eventos (`Activation Graph`) + *Embedding* Baseado em Estado (`StateBasedEmbedding`):** Estende `TransE` com **conjuntos ativos ($V_a$)**, **nós efêmeros ($v_a$)** e **parâmetros de atenção ($a_{xe}$)** treinados via SGD incremental em janela deslizante para predizer relações temporais $r_1$ (*happening soon*) e $r_2$ (*happening long after*).
- **Monitoramento de Iminência via Máquina de Estados Probabilística (`PSM`):** Converte tuplas de séries multivariadas em um Grafo de Conhecimento Dinâmico preservando relações via decomposição *lossless join*, agrupa *embeddings* de estados via *k-means* em $\kappa$ estados interpretáveis (sendo $s_\kappa = \sigma^*$ o estado crítico) e mede a iminência pelo custo total = **custo de alinhamento histórico (`AlignTrajectory`, busca $A^*$)** + **custo projetado até $\sigma^*$ (Dijkstra)**, com garantias teóricas via **Complexidade de Rademacher**.

### Versão e Instâncias do 3W Utilizadas
- **Fonte:** 3W Dataset v1 (Vargas et al., 2019 — repositório `ricardovvargas/3w_dataset`, classes `0` a `8`).
- **Natureza no pipeline:** Tratado como *multistream* de ~1 tupla/segundo (`1 Hz`), onde aumentos e reduções nos atributos de medição são discretizados em eventos básicos e cada tipo de evento indesejável real constitui um evento-alvo $e_x$ (ou estado crítico $\sigma^*$). O documento não discrimina separadamente instâncias `WELL`, `SIMULATED` ou `DRAWN` nem reporta métricas isoladas por classe `1..8`.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

Embora a tese seja formulada sob a ótica de Ciência da Computação (Bancos de Dados e *Stream Mining*), os experimentos no 3W extraem diretamente **interpretabilidade física das variáveis do poço** por meio dos estados da `PSM` e dos **pesos de atenção aprendidos**:

- **Variáveis explicitamente mencionadas (Seção 4.3.1 e 4.3.4):**
  - `P-PDG`: Pressão no *Permanent Downhole Gauge* (fundo do poço, próximo ao reservatório).
  - `T-TPT` e `P-TPT`: Temperatura e Pressão no *Temperature and Pressure Transducer* (Árvore de Natal Molhada - ANM).
  - `P-JUS-CKGL`: Pressão à jusante da válvula *Choke* de *Gas Lift*.
  - `QGL`: Vazão de gás de *gas lift*.
  - Demais atributos de medição das tuplas do 3W ("*among many others*"), discretizados em eventos básicos de **elevação** (*increases*) e **queda** (*decreases*).
- **Descoberta empírica pelas atenções da `PSM` (PDF p. 134–135):**
  - Os clusters latentes da `PSM` no 3W correspondem fisicamente a **regimes operacionais de medição do poço**.
  - Pelos pesos de atenção $a_e$ aprendidos para prever eventos críticos, **`T-TPT` ("temperature at TPT") e `P-JUS-CKGL` ("pressure at JUS-CKGL") mostraram-se substancialmente mais críticos do que `P-PDG` ("pressure at PDG") e `QGL`**.
- **Regime transiente (`+100`) vs. estacionário e falhas de sensor:** A tese não modela explicitamente os códigos `+100` (`101..108`) como classes separadas nem trata congelamento (*frozen*) ou *outliers* de sensores por regras dedicadas; o algoritmo trata transições de regime implicitamente através da sequência de estados discretos na `PSM` e penaliza trajetórias atípicas via custo de deleção em `AlignTrajectory`.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Discretização e Construção do Grafo Dinâmico
1. **Para Predição de Temporização (`Event Timing Prediction`):**
   - Cada atributo contínuo do 3W é particionado em eventos básicos binários/discretos representando **aumentos e diminuições** dos valores de medição.
   - Um evento $e$ no instante $t$ é um predicado booleano sobre a tupla $r_t$.
   - **Definição temporal $r_1$ vs. $r_2$:**
     - $r_1$ (*happening soon*): $e$ torna-se verdadeiro em $(r_i, t_i)$ com $0 < t_i - t^* < \delta_1$.
     - $r_2$ (*happening long after*): $e$ permanece falso em todo $(r_i, t_i)$ para $t_i \le t^* + \delta_2$ ($\delta_2 > \delta_1$).
   - Nos experimentos do 3W (Seção 4.3.2, PDF p. 117–118), múltiplos horizontes $\delta_1$ (frações dos eventos-alvo configuradas em minutos) foram avaliados, e $\delta_2$ foi fixado em escala de horas (valores exatos suprimidos pela codificação de fonte do PDF).
2. **Para Monitoramento de Eventos Críticos (`PSM`):**
   - Cada tupla $u$ em um subfluxo $s(u)$ é decomposta de forma sem perdas (*lossless join decomposition*, Teorema 9) em relações binárias $(k(u), e, r_a)$ ligando um nó-chave $k(u)$ aos nós de evento $e \in \varepsilon(a)$ de cada atributo $a$.
   - Cria-se um nó de estado $\sigma_t$ por tupla e arestas temporais $r_t$ (*followed-by*) ligando $\sigma_{t_1} \to \sigma_{t_2}$ sempre que $t_1$ precede $t_2$ por no máximo $\delta$.

### 3.2 Janelamento Deslizante e Estratégia de Treino/Teste
- **Janela deslizante (*sliding window*) de tamanho $w$:**
  - Na predição de temporização sobre o 3W (Figuras 43, 49, 50), testaram-se janelas de **$w \in \{1\text{M}, 1.7\text{M}, 2.4\text{M}, 3\text{M}\}$ tuplas** (e $w \in \{1\text{M}, 2\text{M}, 3\text{M}\}$ para acurácia de $r_1$ e $r_2$).
  - O treinamento ocorre **incrementalmente em uma passada sobre o fluxo**, mantendo em memória apenas uma fila $Q_a$ de conjuntos ativos de comprimento até $\delta_2$ e um *buffer* de amostragem por reservatório (`cap`) para arestas não-alvo (`ntarR1`, `ntarR2`).
- **Avaliação Temporal (Prevenção de *Data Leakage*):**
  - Os testes de predição são executados **estritamente sobre a janela futura imediatamente posterior à janela de treinamento** (*walk-forward / sequential split*), evitando vazamento temporal.
  - **Achado crítico sobre tamanho de janela $w$ no 3W (PDF p. 125):** Aumentar $w$ inicialmente melhora precisão e *recall*, mas **aumentar $w$ além de certo ponto (ex.: de $2\text{M}$ para $3\text{M}$) degrada a acurácia**, pois dados históricos muito antigos distraem o aprendizado das características latentes do regime atual (*concept drift*).

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Seleção de Eventos Precursores (`GetTopRelevantEvents`)
Para descobrir combinações discriminativas (eventos compostos de cardinalidade $1$ a $m$) sem explosão exponencial:
- Mantém dois *bitmaps* por evento básico $e_j$:
  - $B_1(e_j)$: bit $i = 1$ se $e_j$ ocorre em $[t - \delta_1, t)$ antes da $i$-ésima ocorrência do evento-alvo $e_x$.
  - $B_2(e_j)$: bit $i = 1$ se $e_j$ ocorre em $[t - \delta_1, t)$ na $i$-ésima tupla de uma amostra aleatória do fluxo geral $S$.
- O escore TF-IDF de um evento composto $e_i' = e_i \cap e_j$ tem cota superior exata (Teorema 8):
  $$w(e_i') = \begin{cases} c \log\left(\frac{N}{c}\right), & \text{se } c < \frac{N}{e} \\ \frac{N}{e} \log(e), & \text{caso contrário} \end{cases}$$
  onde $c = |B_1(e_i')|$ e $N$ é o tamanho da amostra em $B_2$, permitindo poda $A^*$ exata para retornar os *top-$n$* eventos mais preditivos.

### 4.2 Embedding Dinâmico com Atenção (`StateBasedEmbedding` e `ContinuousRepresentationLearning`)
- **Predição de Temporização ($r_1, r_2$):**
  - O conjunto ativo $E_a$ agrega os eventos verdadeiros na tupla atual por meio de um nó efêmero $v_a$ e pesos de atenção normalizados ($\sum_{x \in E_a} a_{xe} = n$).
  - Função de perda (estendendo `TransE` L2 com amostragem negativa $\sigma \in \{+1, -1\}$):
    $$f = \sum_{(E_a, e, r) \in S_{\text{batch}}} \sigma((E_a, e, r)) \sum_{i=1}^{d} \left[ H_i - U_i - \frac{1}{n} \sum_{x \in E_a} a_{xe}(E_{x,i} + U_{x,e,i}) \right]^2$$
  - Na inferência, para decidir entre $r_1$ e $r_2$, compara-se a perda sem amostra negativa para $U = r_1$ vs. $U = r_2$; vence a relação com menor perda.
- **Monitoramento de Eventos Críticos (`PSM`):**
  - Função de perda conjunta sobre arestas chave-evento ($S_{\text{KE}}$) e arestas temporais ($S_T$):
    $$\mathcal{L}(G) = \sum_{(k, e, r_a) \in S_{\text{KE}}} \left[ \text{sgn}(\cdot) \| \mathbf{k} + \mathbf{r}_a - \mathbf{e} \|_2 \right] + \sum_{(\sigma_1, \sigma_2, r_t) \in S_T} \left[ \text{sgn}(\cdot) \| f(\sigma_1) + \mathbf{r}_t - f(\sigma_2) \|_2 \right]$$
    com agregação por atenção:
    $$f(\sigma) = \begin{cases} \boldsymbol{\sigma}^*, & \text{se } \sigma = \sigma^* \\ \sum_{e \in N(\sigma)} a_e (\mathbf{e} + \mathbf{r}_e), & \text{se } \sigma \neq \sigma^* \end{cases}, \quad \sum_{e \in N(\sigma)} a_e = 1, \; a_e \ge 0$$

### 4.3 Máquina de Estados Probabilística (`PSM`) e Escore de Iminência
1. **`GenerateStateMachine`:** Agrupa os vetores $f(\sigma)$ das tuplas da janela $W$ via *k-means* em $\kappa - 1$ clusters $D_1, \dots, D_{\kappa-1}$ (mais o estado crítico $s_\kappa = \sigma^*$). Estima probabilidades de transição $P_{jq}$ por amostragem de $l$ pares:
   $$P_{jq} \leftarrow P_{jq} + 1 - \left\| \frac{\sigma_1 + \mathbf{r}_t}{\|\sigma_1 + \mathbf{r}_t\|} - \sigma_2 \right\|_2$$
   com erro máximo limitado por Complexidade de Rademacher (Teorema 10).
2. **`SelectStateNumber`:** Otimiza $\kappa^*$ por subida de gradiente maximizando a diferença de custo de alinhamento entre o fluxo real $W$ e uma sequência semi-aleatória embaralhada $W'$ (preservando multiconjuntos e graus).
3. **Escore Contínuo de Iminência:** Soma de dois termos sobre um histórico recente $H$ de tamanho $h$ (ex.: 10 tuplas):
   - **Custo de *blend-in* (`AlignTrajectory`, $A^*$):** Custo mínimo para alinhar $H$ à `PSM` $M$ (match $-\log P_{s's}$, deleção $-\alpha \log \min_i P_{i,H[0]}$, ou flutuação).
   - **Custo futuro projetado (Dijkstra):** Menor caminho de arestas ponderadas por $-\log P_{ij}$ do estado atual estimado até $\sigma^*$. Eventos críticos ocorrem nos **vales** dessa curva de custo total.

### 4.4 Baselines Comparados
- **Predição de Temporização:** `SAR` (*Sequential Association Rule Mining* via GSP), `ICPE` / `IC3E` (*Bayesian + Bloom Filters*), `KSVM` (*Kernel SVM*).
- **Monitoramento Crítico:** `IL-Miner` (descoberta de padrões por instância) e `LSTM` (Python 3.7.7, Keras 2.4.3, TensorFlow 2.3.1, otimizador Adam, função de perda MAE, sequência defasada em $X$ unidades de tempo).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

Devido à supressão de dígitos na camada de texto do PDF (conforme aviso no cabeçalho), apresentamos fielmente todos os resultados extraíveis dos eixos das figuras e da Tabela 4, sinalizando onde os números originais foram omitidos pelo extrator.

### 5.1 Throughput de Treinamento e Seleção de Eventos no 3W
| Etapa / Método no 3W | Faixa de Parâmetros Avaliada | Throughput Observado (eixos das figuras) | Fonte no PDF |
| :--- | :--- | :--- | :--- |
| `GetTopRelevantEvents` (3W) | 5 a 25 eventos-alvo | $\approx 0{,}995 \times 10^5 \text{ a } 1{,}03 \times 10^5$ tuplas/s | Fig. 38 (p. 118) |
| Treinamento `StateBasedEmbedding` (3W) | $w \in \{1\text{M}, 1{,}7\text{M}, 2{,}4\text{M}, 3\text{M}\}$ | $\approx 1{,}0 \times 10^4 \text{ a } 9{,}0 \times 10^4$ tuplas/s (decresce levemente com $w$; supera `SAR` e `KSVM`) | Fig. 43 (p. 121) |
| Inferência de predição por tupla | Pós-treinamento | Menos de algumas dezenas de microssegundos (ordem $\mu\text{s}$/tupla) | Seção 4.3.2 (p. 122, 126) |
| `ContinuousRepresentationLearning` (3W) | Dimensão do vetor $d \in [20, 100]$ | $\approx 0{,}5 \times 10^5 \text{ a } 4{,}0 \times 10^5$ tuplas/s (contínuo vs. *batch*) | Fig. 56 (p. 130) |
| Learning throughput `PSM` (3W vs. Hospital) | $\kappa$ clusters variando | $\approx 0{,}5 \times 10^5 \text{ a } 2{,}5 \times 10^5$ tuplas/s ($\ge 2$ ordens de magnitude acima da LSTM) | Fig. 58 (p. 132) |

### 5.2 Acurácia (Precision e Recall) no 3W — Event Timing ($r_1$ e $r_2$) e Monitoramento Crítico
- **Predição de Temporização ($r_1$ "happening soon" e $r_2$ "happening long after", Figs. 49–50, p. 124–125):**
  - Na comparação entre `SAR`, `IC3E`, `KSVM` e o método proposto ($w \in \{1\text{M}, 2\text{M}, 3\text{M}\}$), o método proposto supera consistentemente os três *baselines* em Precision e Recall (faixa reportada no Abstract/Seção 4.3.2: ~0,70 a quase 1,00 nos datasets avaliados; `IC3E` apresenta a pior acurácia).
  - No 3W especificamente, $w=2\text{M}$ supera $w=1\text{M}$ e $w=3\text{M}$ (degradação em $w=3\text{M}$ por excesso de histórico antigo).
  - O *Recall* tende a ser ligeiramente superior à *Precision* porque a janela de teste finita pode não conter ocorrências futuras que já estão em formação (*incomplete ground truth*).
- **Monitoramento de Iminência de Eventos Críticos — Tabela 4 (p. 137 do PDF):**

| Dataset | LSTM (Prec) | LSTM' (Prec) | ILM (Prec) | Ours / PSM (Prec) | LSTM (Rec) | LSTM' (Rec) | ILM (Rec) | Ours / PSM (Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hosp` | `[n/e]` | `[n/e]` | `[n/e]` | `[n/e]` | `[n/e]` | `[n/e]` | `[n/e]` | `[n/e]` |
| `3W` | `[n/e]` | `—` | `[n/e]` | `[n/e]` | `[n/e]` | `—` | `[n/e]` | `[n/e]` |
| `taxi` | `[n/e]` | `—` | `[n/e]` | `[n/e]` | `[n/e]` | `—` | `[n/e]` | `[n/e]` |

*(Nota: `[n/e]` = valores numéricos não extraíveis na camada `page_text` devido à fonte do PDF; `—` indica que `LSTM'` com horizonte $0{,}85X$ foi avaliada apenas em `hosp`. Qualitativamente, a Seção 4.3.4 p. 137–138 relata que o modelo `PSM` tem acurácia competitiva ou ligeiramente inferior à `LSTM` alinhada no horizonte fixo $X$, supera amplamente o `IL-Miner` em recall por não exigir padrão sintático rígido, evita a queda da `LSTM'` quando $X$ varia, entrega interpretabilidade explícita via estados e é **duas ordens de magnitude mais rápido** que a `LSTM`.)*

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Camada de Detecção (`detection` — LightGBM / TreeSHAP / ISA-18.2):**
   - **Armadilha da janela longa em fluxos não estacionários:** O experimento no 3W provou que aumentar $w$ de $2\text{M}$ para $3\text{M}$ reduz a acurácia por incorporar regimes antigos do poço. Em produção, janelas adaptativas ou decaimento exponencial protegem contra *concept drift*.
   - **Sensores mais informativos segundo atenção aprendida:** A `PSM` apontou **`T-TPT` e `P-JUS-CKGL`** como muito mais críticos que `P-PDG` e `QGL` na formação de estados precursores de eventos no 3W — um *prior* valioso para validar as explicações TreeSHAP do nosso motor LightGBM e priorizar alarmes ISA-18.2.
   - **Escore contínuo de iminência (alinhamento + distância até falha):** Em vez de alertas binários secos, a combinação "consistência com trajetória histórica + distância projetada até estado crítico" inspira diretamente métricas graduais de risco/severidade pré-alarme (ex.: transientes `+100`) antes do disparo de alarme crítico.
   - **Limitação da discretização binária:** Converter sensores contínuos apenas em predicados de aumento/queda perde magnitude e taxa de variação exata; o nosso uso de *features* estatísticas/espectrais contínuas em janelas deslizantes no LightGBM supera essa perda.
2. **Camada de Replay (`replay` — 1 Hz):**
   - O processamento em uma passada com filas de tamanho $\delta_2$ e amostragem por reservatório mantém memória constante e vazão de $10^4$–$10^5$ tuplas/s — mais que suficiente para o *replay* 1 Hz multi-poço em tempo real.
3. **Camada de UI (`ui` — Sala de Controle):**
   - A `PSM` reforça a necessidade operacional de **modelos interpretáveis**: operadores offshore rejeitam modelos opacos como `LSTM` quando precisam decidir uma parada de produção. Exibir trajetórias de estado e contribuição de variáveis (`T-TPT`, `P-JUS-CKGL`, etc.) aproxima o diagnóstico da linguagem de engenharia do operador.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Conteúdo Principal | Páginas no PDF (1-indexed) |
| :--- | :--- | :---: |
| Capa, Folha de Rosto, Banca e Abstract | Metadados (UMass Lowell, 2023, Tingjian Ge & Cindy Chen) e resumo | 1–6 |
| Agradecimentos, Sumário, Listas de Tabelas e Figuras | Navegação completa (Tabelas 1–4, Figuras 1–61) | 7–14 |
| Cap. 1: *Introduction* & *Related Work* | Motivação em grafos dinâmicos, CEP e revisão da literatura | 15–25 |
| Cap. 2: *Problem Formulation* | Formulação formal: atributos, links virtuais, *event timing* e *critical event monitoring* | 25–29 |
| Cap. 3.1: *Attribute Values Prediction* (`VTeller`) | Agrupamento de vértices, Baum-Welch hierárquico, DBN e atualização incremental | 29–48 |
| Cap. 3.2: *Unobserved Links Prediction* | Transformada JL, *Cracking R-tree* e consultas *top-k*/agregadas | 48–66 |
| Cap. 3.3: *Event Timing Prediction & Critical Event Monitoring* | `Activation Graph`, `GetTopRelevantEvents`, `StateBasedEmbedding`, `PSM`, `AlignTrajectory`, Rademacher | 66–95 |
| Cap. 4.1–4.2: Experimentos (Tráfego e Knowledge Graphs) | HK traffic, NY taxi, Freebase, MovieLens, Amazon | 95–115 |
| Cap. 4.3: Experimentos (*Event Timing* & *Critical Event Monitoring*) | **Setup e resultados com Petrobras 3W Dataset ("Oil well data")**, Figs. 38, 43, 49–50, 56, 58 e Tabela 4 | 115–139 |
| Cap. 5–6: *Conclusions* & *Recommendations* | Síntese e trabalhos futuros | 140–142 |
| Referências Bibliográficas & Ficha ProQuest | 70 referências (incl. Vargas et al., 2019 [53] e publicações de Yan Li [67–70]) | 143–152 |
