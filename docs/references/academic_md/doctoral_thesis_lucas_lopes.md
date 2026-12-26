---
title: "Open-World Learning Applied to Oil Wells Using Autoencoder-Based Clustering"
author: "Lucas Gouveia Omena Lopes"
advisor: "Prof. Dr. William Wagner Matos Lira (Orientador); Prof. Dr. Thales Miranda de Almeida Vieira (Coorientador)"
year: 2025
institution: "Universidade Federal de Alagoas (UFAL) — Centro de Tecnologia, Programa de Pós-Graduação em Engenharia Civil"
degree_type: "doctoral_thesis"
original_language: "en"
page_count: 101
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_lucas_lopes.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
variables_3w_used: ["P-PDG", "T-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "P-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKP", "T-MON-CKP", "QGL", "QBS", "ESTADO-DHSV", "ESTADO-M1", "ESTADO-M2", "ESTADO-W1", "ESTADO-W2", "ESTADO-XO", "ESTADO-PXO", "ABER-CKGL", "ABER-CKP"]
models_evaluated: ["Decision Diagram (DD / Decision Tree)", "LSTM Autoencoder", "One-vs-All Binary LSTM Ensemble", "LSTM Multiclass", "Dense Binary Classifier on Latent Space", "One-Class SVM (OCSVM)", "Random Forest (Classifier & Regressor)", "Decision Tree", "Variational Autoencoder (VAE)", "Deep Clustering Network (DCN)", "DBSCAN", "Mean Shift", "K-means", "Hybrid Clustering (Distance Filter + K-means + Mean Shift)", "Analytical PVT / Motiee Equation"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Open-World Learning Applied to Oil Wells Using Autoencoder-Based Clustering

**Ficha Técnica Resumida:**
- **Autor:** Lucas Gouveia Omena Lopes
- **Orientador / Coorientador:** Prof. Dr. William Wagner Matos Lira / Prof. Dr. Thales Miranda de Almeida Vieira
- **Instituição:** Universidade Federal de Alagoas (UFAL) — Centro de Tecnologia, Programa de Pós-Graduação em Engenharia Civil (Maceió-AL, Brasil)
- **Ano:** 2025 | **Extensão:** 101 páginas no PDF (99 folhas catalogadas; texto principal em inglês; p. 4 do PDF sem texto extraível/imagem)
- **Publicações Associadas:**
  - Cap. 2: Aranha et al. (2024a), *SPE Journal*, 29:1540–1553.
  - Cap. 3: Lopes et al. (2024), *SSRN Electronic Journal* (submetido à *Petroleum Science and Technology*).
  - Cap. 4: Resultados submetidos para publicação (inéditos à época da defesa).
- **Hardware de Experimento:** Intel Xeon (2 vCPUs), 13 GB RAM, GPU NVIDIA T4.

---

## 1. Problema, Escopo e Contribuição Central

A tese aborda o monitoramento contínuo e a detecção/classificação de anomalias em poços de petróleo offshore sob o paradigma de **Open-World Learning (OWL)** (Chen & Liu, 2018), resolvendo a principal limitação de abordagens tradicionais (*closed-world*): modelos supervisionados multiclasse forçam anomalias inéditas a serem classificadas em categorias conhecidas, gerando diagnósticos falsos em ambientes industriais dinâmicos.

**Versões do 3W Dataset e Dados Proprietários:**
- **3W Dataset v1.0 (Vargas et al., 2019b):** 1.984 instâncias e 8 classes de anomalias (Classes 1–8) + estado normal (Classe 0).
- **3W Dataset v2.0 (atualização de 2024):** 2.228 instâncias, novas variáveis e 9 classes de anomalias (adicionada Classe 9 — *Hydrate in Service Line*). No Cap. 4, o treinamento utiliza o **3W Dataset 2.0** e a validação usa **40% das instâncias reais** desse conjunto (sem depender exclusivamente de dados sintéticos/simulados para validação final).
- **Dados Reais Proprietários (Petrobras):**
  - Sistema implantado em campo (Cap. 2) em **mais de 20 FPSOs**, monitorando **mais de 250 poços submarinos** (produtores e injetores com ANM multiplexada) nas **Bacias de Santos e Campos**, com três estudos de caso detalhados no pré-sal da Bacia de Santos (*Well 1*, *Well 2* e *Well 3*).
  - **Nova Anomalia Inédita (Cap. 4):** Falha em **Downhole Interval Control Valve (ICV)** — dados reais anonimizados de **9 poços produtores (Wells 1 a 9)**, usada como teste *out-of-distribution* ponta a ponta para provar a capacidade do pipeline de descobrir, agrupar, validar e aprender uma 10ª classe de anomalia.

**Contribuição Central (Arquitetura Cíclica de 6 Etapas — Caps. 1 e 4):**
1. **Pré-processamento e Sincronização** (1 Hz no 3W / séries temporais multivariadas).
2. **Detecção Binária Normal vs. Anômalo via Autoencoder** (erro de reconstrução — SMAPE no Cap. 2; MAE/MSE com limiar probabilístico no Cap. 4 — e *Decision Diagram* analítico por esquema de válvulas).
3. **Classificação de Anomalias Conhecidas (*One-vs-All*):** *Ensemble* de classificadores binários LSTM (Cap. 3) ou redes densas sobre o espaço latente do autoencoder combinadas via voto ponderado com **One-Class SVM (OCSVM)** e o sinal do autoencoder para rejeição de não-classe (*"none of the classes"*, Cap. 4).
4. **Detecção de Ruído e Clusterização de Anomalias Desconhecidas:** Representação latente extraída por um autoencoder treinado com todos os dados; **DBSCAN + Mean Shift** verificam se há estrutura agrupável ou apenas ruído; **Random Forest Regressor** estima o número de clusters ($k$); **K-means + Mean Shift + Filtro Dinâmico de Distância** (inspirado em OSNN) formam os clusters candidatos.
5. **Validação Humana (*Human-in-the-Loop*) e *Virtual Classes*:** Especialistas refinam e nomeiam novos clusters (com opção de operar temporariamente com *virtual classes* antes da validação humana).
6. **Aprendizado Contínuo:** Treinamento de novo classificador binário (+ OCSVM) para a classe descoberta e retreinamento dos classificadores anteriores incluindo a nova classe como amostra negativa.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Instrumentação Considerada:**
  - Tabela 3.1 lista todas as variáveis do 3W: pressões (`P-PDG`, `P-TPT`, `P-MON-CKP`, `P-JUS-CKP`, `P-JUS-CKGL` em $\text{Pa}$), temperaturas (`T-TPT`, `T-JUS-CKP`, `T-MON-CKP`, `T-PDG` em $^\circ\text{C}$), vazões (`QGL`, `QBS` em $\text{m}^3/\text{s}$), estados de válvulas (`ESTADO-DHSV`, `ESTADO-M1`, `ESTADO-M2`, `ESTADO-PXO` em $\{0, 0.5, 1\}$; além de `W1`, `W2`, `XO` no Cap. 2) e abertura de *chokes* (`ABER-CKGL`, `ABER-CKP` em $\%$).
  - **Trade-off Operacional (Cap. 3 e 4):** Embora existam até 17+ variáveis na Tabela 3.1, muitos poços reais não dispõem de todos os sensores. Por isso, o Cap. 2 usa `P-PDG`, `T-PDG`, `P-TPT`, `T-TPT` e `PT`; o Cap. 3 restringe para **apenas `TPT` e `PDG`** (priorizando `TPT` quando escasso); e o Cap. 4 padroniza **4 canais**: `P-PDG`, `T-PDG`, `P-TPT` e `T-TPT`.
- **Classes do 3W Dataset 2.0 (Cap. 3, p. 48):**
  - `0`: Normal State | `1`: Abrupt Increase of BSW | `2`: Spurious Closure of DHSV | `3`: Severe Slugging | `4`: Flow Instability | `5`: Rapid Productivity Loss | `6`: Quick Restriction in PCK | `7`: Scaling in PCK | `8`: Hydrate in Production Line | `9`: Hydrate in Service Line.
  - Amostras rotuladas nos arquivos como *normal state*, *transient state* (`+100`) e *anomalous state*.
- **Variação Relativa Extrema de Carregamento por Anomalia (Tabela 1.1 — p. 19):**
  Cada anomalia possui assinatura probabilística distinta ($\text{Média} \pm \text{Desvio Padrão}$ da variação relativa extrema em $\%$):

| ID | Anomalia | `P-PDG` (%) | `P-TPT` (%) | `T-TPT` (%) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | Abrupt Increase of BSW | $19.90 \pm 16.20$ | $23.20 \pm 21.20$ | $-18.50 \pm 18.90$ |
| 2 | Spurious Closure of DHSV | $10.20 \pm 10.20$ | $3.40 \pm 5.29$ | $-86.80 \pm 12.10$ |
| 3 | Severe Slugging | $4.61 \pm 6.72$ | $9.70 \pm 12.31$ | $-11.60 \pm 16.07$ |
| 4 | Flow Instability | $0.06 \pm 0.16$ | $0.99 \pm 1.29$ | $-0.61 \pm 0.94$ |
| 5 | Rapid Productivity Loss | $0.31 \pm 2.85$ | $0.72 \pm 2.85$ | $-2.62 \pm 7.78$ |
| 6 | Quick Restriction in PCK | $0.00 \pm 3.77$ | $3.55 \pm 3.77$ | $-0.09 \pm 0.04$ |
| 7 | Scaling in PCK | $0.33 \pm 1.38$ | $1.34 \pm 1.38$ | $-0.44 \pm 0.45$ |
| 8 | Hydrate in Production Line | $20.20 \pm 18.20$ | $43.51 \pm 18.20$ | $-95.10 \pm 10.80$ |

- **Dinâmica dependente de Válvulas e Regimes Transientes (Cap. 2):**
  - A correlação de Pearson entre `PT`, `TPT` e `PDG` altera-se fortemente entre o estado aberto e fechado da válvula Master-2 (`M2`, Fig. 2.2).
  - Manobras de válvulas geram transientes abruptos de pressão e temperatura; por isso, o *Decision Diagram* entra em estado **`Analyzing`** aguardando estabilização antes de retomar a detecção e o treino, evitando que manobras planejadas sejam confundidas com anomalias.
  - Em fechamentos espúrios de `DHSV` / `M1` (*Well 1* e *Well 3*, pré-sal Santos), a assinatura ocorre de forma abrupta com divergência entre o estado comandado/reportado da válvula e o comportamento de pressão/temperatura (`T-TPT` despenca em média $-86.8\%$), sendo mitigada por ciclagem da válvula.
  - No *Well 2* (pré-sal Santos), observou-se comunicação de pressão pela válvula de *gas-lift* com o poço fechado (diagnosticada apenas posteriormente em intervenção *light workover* sem o sistema).
- **Física PVT da Formação de Hidratos — Fórmula de Motiee (Cap. 3, p. 51–52):**
  - Hidratos dependem de água livre, gás natural, alta pressão e baixa temperatura (tempo de resposta típico no 3W entre 30 min e 5 h).
  - Temperatura crítica de formação de hidrato via equação de Motiee (1991) para gás metano (pior caso), com pressão $P$ e densidade do gás $\rho$:
    $$T = -238.245 + 78.997 P - 5.35 P^2 + 349.473877 \rho - 151.055 \rho^2 - 27.60 P \rho$$
  - Índice de confiança de risco de hidrato ($0\%$ a $100\%$):
    $$C = 100 \cdot \frac{T - T_{\text{hydrate}}}{T}$$
  - A Figura 3.3 mostra que a matriz de correlação dos sensores para formação de hidratos difere nitidamente da matriz global de todos os eventos (Figura 3.2), justificando classificadores especializados por evento.
- **Sobreposição Física de Assinaturas (Cap. 4):**
  - **Classe 4 (Flow Instability)** apresenta variações mínimas na Tabela 1.1 e alta dispersão no espaço latente t-SNE (Fig. 4.8), sendo a classe mais difícil de separar.
  - **Falha de ICV (Interval Control Valve)** compartilha assinaturas de pressão/temperatura com **Classe 2 (Fechamento Espúrio de DHSV)** e **Classe 5 (Perda Rápida de Produtividade)**, fazendo com que $48\%$ das amostras de ICV sejam inicialmente confundidas com as classes 2 e 5 antes da rejeição combinada com OCSVM + autoencoder (Fig. 4.9 e p. 80).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

- **Sincronização e Estado de Válvulas (Cap. 2):**
  - Séries coletadas em intervalos heterogêneos são sincronizadas (1 Hz no 3W) e segmentadas pela combinação de estados das válvulas (`DHSV`, `M1`, `M2`, `W1`, `W2`, `XO`, `PXO`, `choke`). Cada esquema de válvulas possui seu próprio modelo, parâmetros de normalização e tolerância no Cap. 2 (no Cap. 4, unifica-se o autoencoder para múltiplos poços, assumindo alguns falsos positivos durante manobras de abertura/fechamento de válvulas).
- **Tratamento de Qualidade de Sinal (Cap. 2, p. 43):**
  - **Sensores Congelados (*Frozen Sensors*):** verificação contínua de repetição idêntica de leitura por um intervalo de tempo; quando detectado, o sensor congelado é sinalizado na saída para impedir falsos positivos.
  - **Dados Inválidos / `NaN`:** valores nulos ou não numéricos são removidos antes de alimentar os modelos.
  - **Congelamento de Média Móvel:** quando o sistema detecta anomalia, a atualização das médias móveis de referência é imediatamente suspensa para não contaminar a linha de base normal.
- **Normalização e Prevenção de Hipersensibilidade (Cap. 2, p. 35–36):**
  - Escalonamento Min-Max para $[0, 1]$:
    $$x' = \frac{x - \min_x}{\max_x - \min_x}$$
  - **Injeção de Ruído Uniforme (*Dithering*):** quando o sensor opera com variância muito baixa ($\max_x - \min_x$ pequeno), o Min-Max amplifica micro-oscilações causando falsos alarmes. Adiciona-se ruído uniforme $\epsilon$ entre $0\%$ e $0.5\%$ da média dos dados recebidos:
    $$y = x' + \epsilon$$
- **Janelamento e Retreino Contínuo:**
  - **Cap. 2 (LSTM Autoencoder):** Tensor de entrada `(None, 5, 500)` — 5 variáveis (`P-TPT`, `P-PDG`, `PT`, `T-TPT`, `T-PDG`) e janela/dimensão de 500 amostras (~5.000 s de operação real a 10 s ou 500 pontos normais validados pelo DD). Retreino automático a cada **500 novas amostras normais** para lidar com *concept drift* e *data drift*.
  - **Cap. 3 (Binary LSTM Ensemble):** Sequências **sem sobreposição (*no overlap*)** de comprimento $n$ segundos a 1 Hz, gerando mais de **200.000 pares sequência-rótulo**. Cada sequência recebe o rótulo do seu **último ponto** (*last-sample labeling*). Testados comprimentos $n \in \{150, 300, 600, 900, 1200, 1500, 2250, 3000, 3750, 4500, 5250, 6000, 6750, 7500\}\text{ s}$, selecionando **$n = 900\text{ s}$ (15 min)** como compromisso operacional ideal (abaixo do tempo mínimo de resposta de 30 min para hidratos segundo Vargas et al., 2019).
  - **Cap. 4 (Open-World Learning Pipeline):** Janelas de **200 passos temporais (200 s)** com **4 sensores** (`P-PDG`, `T-PDG`, `P-TPT`, `T-TPT`), formato `(4, 200)` (800 dimensões achatadas antes da redução latente). Redução de 900 s (Cap. 3) para 200 s visando abranger toda a diversidade de anomalias do 3W 2.0 com menor latência.
- **Estratégia de Split e Prevenção de Data Leakage:**
  - **Nível de Amostra (*Sample*) vs. Nível de Instância (*Instance*):** Avaliado principalmente no nível de *sample* (segmentos de tamanho fixo), mas com métricas reportadas também no nível de *instance* (arquivo completo de evento, considerando acerto quando há ao menos uma detecção positiva na instância).
  - **Validação Cruzada Aleatória (Cap. 4):** **100 splits aleatórios treino-validação** usando **40% das instâncias reais do 3W Dataset 2.0** para validação (reportando Média $\pm$ Desvio Padrão).
  - **Simulação de Classes Desconhecidas (Cap. 4):** Seleção de trios de classes ocultas dentre as 9 classes conhecidas — todas as combinações de 3 em 9 (nota: no texto da p. 81 é citado "168 grupos", embora $\binom{9}{3} = 84$), treinando com 6 classes e testando descoberta nas 3 ocultas, além do teste totalmente independente na falha real de ICV (Wells 1–9). *Nota crítica:* No nível de *sample*, o split aleatório dentro de instâncias ou janelas adjacentes exige atenção (ver Seção 6).

---

## 4. Engenharia de Atributos (Features) e Modelos

### A. Cap. 2 — Sistema Dual (Decision Diagram + LSTM Autoencoder)
- **Decision Diagram (DD):** Árvore analítica hierárquica que verifica: (1) identificação do poço; (2) primeiro dado vs. mudança de estado de válvula (`Analyzing` até estabilizar) vs. estado constante; (3) comparação contra portfólio de regras com tolerância fixa de **$5\%$** sobre médias móveis. Reporta estados como `Normal`, `Anomalous`, `Analyzing`, `Network not trained` e `DHSV/M1 closed`.
- **LSTM Autoencoder:** Entrada `(None, 5, 500)` $\to$ `LSTM(16, ReLU)` $\to$ `LSTM(4, ReLU)` $\to$ `RepeatVector(5)` $\to$ `LSTM(4)` $\to$ `LSTM(16)` $\to$ `TimeDistributed(Dense(500))`. Otimizador Adam, 500 épocas, *batch size* 100.
- **Erro de Reconstrução (SMAPE) e Limiar Gaussiano:**
  $$\text{SMAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \frac{|F_i - A_i|}{(|A_i| + |F_i|)/2}, \qquad tol_{IA} = \mu + k \cdot \sigma \quad (k = 3, \approx 99.7\%\text{ normal})$$
  Níveis de risco operacionais acima de $tol_{IA}$: $>30\%$ (baixo), $>70\%$ (médio), $>100\%$ (alto).

### B. Cap. 3 — Ensemble One-vs-All de Classificadores Binários LSTM
- Um classificador binário LSTM por classe de anomalia (classe-alvo $= 1$, todas as demais classes + normal $= 0$).
- Otimização via **Keras-Tuner (Random Search)** avaliado por acurácia de validação: número de camadas/unidades LSTM (`32` a `128`), *dropout* (`0.1` a `0.5`), camadas/unidades densas (`32` a `64`), taxa de aprendizado (`1e-4` a `1e-2`), Adam, *binary cross-entropy*, 25 épocas, *early stopping* (paciência 5), *batch size* 64. (Valores exatos da arquitetura final constam na imagem da Fig. 3.4, não legível como texto).
- **Aplicação Híbrida para Hidratos:** Combinação da probabilidade do classificador binário LSTM com a curva PVT analítica de Motiee (1991) em dashboard Node-RED.

### C. Cap. 4 — Pipeline Open-World Learning (OWL)
1. **Autoencoder Detector de Anomalias (somente dados normais):** Arquitetura LSTM + Dense sobre entrada `(4, 200)` (Fig. 4.2); busca em grade (*grid search*) no espaço latente entre $50\%$ e $1\%$ da dimensão original (800) selecionou dimensão latente **$16$ ($2\%$ da dimensão original)**. Limiar probabilístico sobre MAE/MSE de reconstrução:
   $$\text{predict}_{AE} = \begin{cases} \dfrac{r_{\text{error}}}{tol_{IA}}, & \text{se } r_{\text{error}} < tol_{IA} \\ 1.0, & \text{caso contrário} \end{cases}$$
2. **Autoencoder Extrator de Características (dados normais + anômalos):** Treinado com todas as classes conhecidas para formar espaço latente discriminativo de **128 dimensões** (p. 69 menciona espaço latente 128-D na etapa de *bounding box volume*; arquitetura na Fig. 4.3). Comparado com **VAE** e **DCN** (Deep Clustering Network): **AE padrão** foi escolhido pois AEs falham em reconstruir dados inéditos e os posicionam nas **bordas do espaço latente**, facilitando a separação de novidades, enquanto VAE e DCN tendem a forçar/regularizar novidades para dentro de clusters conhecidos (Fig. 4.5).
3. **Classificadores Binários + OCSVM + Voto Ponderado:**
   - Redes densas binárias *one-vs-all* treinadas **exclusivamente sobre dados anômalos** (normal já filtrado na etapa anterior) no espaço latente do encoder.
   - **OCSVM** auxiliar treinado nas representações latentes da classe positiva para delimitar fronteira fechada e detectar *non-class*.
   - **Esquema de Voto Ponderado:**
     $$S_i = w_i^{(b)} s_i^{(b)} + w_i^{(o)} s_i^{(o)}, \qquad \hat{y} = \begin{cases} \arg\max_i S_i, & \text{se } \max_i S_i \ge \tau \\ \text{"none of the classes"}, & \text{caso contrário} \end{cases}$$
     com $\tau = 0.65$ calibrado por *grid search* ocultando classes conhecidas no estudo de caso ICV. Pesos calibrados por classe na Tabela 4.4 (e.g., $w_i^{(b)} \in [0.52, 0.77]$, $w_i^{(o)} \in [0.23, 0.48]$; para `None`, $w_{\text{AE}} = 0.26$ e $w^{(o)} = 0.74$).
4. **Filtro de Ruído e Estimador de Clusters ($k$):**
   - **DBSCAN + Mean Shift** verificam se o lote desconhecido tem densidade estruturada ou é apenas ruído.
   - **Random Forest Regressor** estima $k$ a partir de **8 features de lote** (Tabela 4.2): `Number of Points`, `Silhouette Score`, `Davies-Bouldin Index`, `Calinski-Harabasz Score`, `Inertia` (K-means), `Average K`, `Entropy K` e `Bounding Box Volume` (raio médio ao centroide no espaço latente 128-D), sendo:
     $$\text{estimated}_k = \frac{\text{average}_k + \text{entropy}_k}{2}$$
5. **Clusterização Híbrida com Filtro Dinâmico de Distância:**
   - Executa **K-means** (com $k$ estimado pelo RF) e **Mean Shift**; calcula uma terceira partição pela **interseção** entre ambos e seleciona a melhor configuração por **voto majoritário** entre Silhouette Score, Davies-Bouldin Index e Calinski-Harabasz Score.
   - **Filtro Dinâmico de Distância (inspirado em OSNN):** Mantém apenas pontos com distância ao centroide $\le T = \mu + k \cdot \sigma$, onde $R = \mu / \sigma$ e:
     $$k = \begin{cases} 2, & \text{se } R \ge 4 \\ 1 + \frac{R - 2}{2}, & \text{se } 2 \le R < 4 \\ 0, & \text{se } R < 2 \end{cases}$$
     Se $T$ descartar mais de $2/3$ dos pontos, retém-se os $2/3$ mais próximos do centroide.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Cap. 2 — Detecção Geral e Fechamento Espúrio de DHSV (3W + Poços Reais)

**Comparação no 3W Dataset — Fechamento Espúrio de DHSV (Tabelas 2.1 e 2.2):**

| Modelo / Método | Accuracy (ACC) | Balanced Acc. (ACCb) | F1-Score |
| :--- | :---: | :---: | :---: |
| Decision Tree (Turan & Jaschke, 2021) | 0.6000 | - | 0.4900 |
| Random Forest (Marins et al., 2021a) | 0.8708 | - | - |
| LSTM Autoencoder (Machado et al., 2022) | **0.9922** | - | 0.9360 |
| Decision Diagram (DD isolado) | 0.9727 | 0.9615 | 0.9758 |
| **DD + LSTM (Proposto)** | 0.9894 | **0.9771** | **0.9917** |

**Estudos de Caso em Poços Reais do Pré-Sal — Bacia de Santos (Tabelas 2.3 e 2.4):**

| Caso Real | SMAPE (%) | ACCb (DD) | F1 (DD) | ACCb (DD+LSTM) | F1 (DD+LSTM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Well 1 – 1º evento (DHSV) | 39.148 | - | - | 0.9897 | 0.9987 |
| Well 1 – 2º evento (DHSV) | 48.312 | 0.9800 | 0.9808 | 0.9988 | 0.9973 / 0.9989* |
| Well 2 (Gas-lift comm.) | 33.136 | 0.9990 | 0.9998 | 0.9998 | 0.9998 |
| Well 3 (WAG DHSV/M1) | 23.390 | 0.9988 | 0.9983 | 0.9995 / 0.9988* | 0.9993 / 0.9991* |

*(Nota: Pequenas divergências numéricas entre a Tabela 2.3 e a Tabela 2.4 do PDF original foram preservadas fielmente).*

### 5.2 Cap. 3 — Ensemble One-vs-All Binário LSTM e Caso Hidrato

**Impacto do Tamanho da Janela na Detecção Binária (Tabela 3.2):**

| Comprimento (s) | Accuracy | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: |
| 150 | 0.866 | 0.863 | 0.898 | 0.881 |
| 300 | 0.891 | 0.883 | 0.928 | 0.905 |
| 600 | 0.891 | 0.891 | 0.918 | 0.904 |
| **900 (15 min — adotado)** | **0.902** | **0.885** | **0.952** | **0.917** |
| 1500 | 0.907 | 0.911 | 0.935 | 0.923 |
| 3000 | 0.930 | 0.949 | 0.941 | 0.945 |
| 3750 | 0.961 | 0.958 | 0.985 | 0.971 |
| 5250 | 0.962 | 0.977 | 0.966 | 0.971 |
| 6000 | 0.869 | 0.968 | 0.832 | 0.895 |
| 6750 | 0.942 | 0.922 | 1.000 | 0.959 |
| 7500 | 0.966 | 0.958 | 0.994 | 0.975 |

**Classificador Binário LSTM vs. Método Analítico PVT — Hidratos (Tabela 3.3):**

| Métrica | Binary Classifier (LSTM) | Analytical Method (Motiee) |
| :--- | :---: | :---: |
| Accuracy | **90.02%** | 76.60% |
| False Positive Rate (FPR) | **16.80%** | 18.61% |
| False Negative Rate (FNR) | **4.80%** | 20.10% |

**Comparativo por Classe — LSTM Binário One-vs-All vs. Multiclass, OCSVM e Marins et al. (2021) (Tabela 3.4):**

| Classe | Binary One-vs-All (Média ± DP) | LSTM Multiclass | OCSVM | Marins Binary (1-vs-1) | Marins Multiclass |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Class 0 | 0.73 | 0.71 | - | - | - |
| Class 1 | 0.91 ($0.77 \pm 0.07$) | 0.92 | 0.63 | 0.99 | 0.51 |
| Class 2 | 0.92 ($0.85 \pm 0.04$) | 0.92 | 0.57 | 0.99 | 0.88 |
| Class 3 | 0.94 ($0.93 \pm 0.04$) | 0.87 | 0.67 | 1.00 | 0.79 |
| Class 4 | 0.65 ($0.61 \pm 0.02$) | 0.76 | 0.64 | 0.99 | 0.95 |
| Class 5 | 0.79 ($0.83 \pm 0.04$) | 0.95 | 0.69 | 0.98 | 0.83 |
| Class 6 | 0.91 ($0.81 \pm 0.11$) | 0.61 | 0.63 | 0.97 | 0.71 |
| Class 7 | 0.78 ($0.72 \pm 0.03$) | 0.87 | 0.65 | - | - |
| Class 8 | 0.90 ($0.70 \pm 0.10$) | 0.99 | 0.74 | 0.99 | - |
| Class 9 | 0.93 ($0.80 \pm 0.06$) | 0.98 | 0.63 | - | - |
| **Global** | **0.87 ($0.78 \pm 0.05$)** | **0.86** | **0.65** | **0.98** | **0.93** |

### 5.3 Cap. 4 — Pipeline Open-World Learning (3W 2.0 + Falha Inédita de ICV)

- **Detecção pelo Autoencoder (Normal vs. Anômalo):** Acurácia de **95%** na detecção de dados inéditos da falha de ICV (p. 88).
- **Comparação de Espaço Latente (Tabela 4.1):** AE padrão (`0.73`) vs. VAE (`0.727`) vs. DCN (`0.725`).
- **Estimativa de Número de Clusters via Random Forest (Tabela 4.5):** Accuracy **98.3%**, Precision **0.98**, Recall **0.86**, F1-Score **0.87** (erro médio de **1.12 clusters** quando diverge).
- **Classificadores Binários + OCSVM + Voto Ponderado (Tabelas 4.3 e 4.4):**
  - Nos classificadores binários puros (Tabela 4.3), a acurácia no experimento ICV varia de `0.69` (Classe 4) a `0.94` (Classe 6), com acurácia em nível de instância de `1.00` para Classes 1, 3, 4, 7 e 9, porém apenas `0.34 ± 0.42` para a Classe 6 (menor detecção em nível de instância).
  - Na rejeição combinada (`Binary + OCSVM + AE`, $\tau = 0.65$, Tabela 4.4): `48%` das amostras de ICV são confundidas com as classes 2 e 5, enquanto **`52%` são corretamente rejeitadas como desconhecidas** (*non-class*) e encaminhadas para clusterização (na qual DBSCAN, Mean Shift e RF estimam 1 novo cluster coeso).
- **Ablação da Clusterização de Anomalias Desconhecidas (Tabelas 4.7, 4.8 e 4.9 — Global):**

| Método de Clusterização | Exp. Acc. (Sample) | Exp. F1-Score | Mean ± STD Acc. (100 splits) | Instance Mean Acc. |
| :--- | :---: | :---: | :---: | :---: |
| K-means puro (Tabela 4.7) | 0.73 | 0.67 | $0.71 \pm 0.15$ | 0.78 |
| K-means + Filtro de Distância (Tabela 4.8) | 0.77 | 0.76 | $0.77 \pm 0.15$ | 0.82 |
| **Combinado: Filtro Dist. + K-means + Mean Shift (Tabela 4.9)** | **0.81** | **0.74** | **$0.79 \pm 0.15$** | **0.84** |

- **Detalhe por Classe do Método Combinado (Tabela 4.9 vs. Supervisionado na Tabela 4.10):**
  - Melhores clusters não supervisionados: Classe 6 (`0.99`), Classe 8 (`0.99`), Classe 9 (`0.94`), Classe 3 (`0.91`).
  - Piores clusters: Classe 4 (`0.52`, F1 `0.57`) e Classe 2 (`0.61`, F1 `0.69`).
  - Na Tabela 4.10, o agrupamento não supervisionado global (`0.81`) aproxima-se dos modelos supervisionados de Lopes et al. (2024) (`0.86`) e Marins et al. (2021b) (`0.93`), enquanto os classificadores binários propostos alcançam `0.92` global.
- **Após Validação Humana e Atualização (Classe 10 — Falha ICV, Tabela 4.11):**
  - O novo classificador binário da **Classe 10 (ICV Fault)** atinge **Accuracy 0.99, Precision 0.98, Recall 0.98, F1-Score 0.98** (classes 1–9 mantêm F1 entre `0.69` na Classe 4 e `0.95` na Classe 6).
- **Tempos de Treino e Inferência em GPU T4 / 2 vCPUs (Tabela 4.12):**
  - Treino Autoencoder detecção: $\approx 1.37\text{ min}$ | Treino Encoder: $\approx 1.24\text{ min}$ | Treino classificadores binários: $\approx 1.02\text{ min/classificador}$.
  - Inferência detecção: **6 ms** por *batch* de 32 sequências | Inferência classificação: **7 ms** por *batch* de 32 sequências/classificador.
  - Detector de ruído (DBSCAN + Mean Shift): $\approx 2\text{ s}$ / 200 pontos | Clusterização: $\approx 3\text{ s}$ / 200 pontos.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Camada `replay` (1 Hz) & Qualidade de Sinal:**
   - **Sensores Congelados e Nulos são Críticos em Produção:** Implementar explicitamente detector de valores repetidos (*frozen sensor*) e filtro de `NaN`/não-numéricos antes da inferência e do cálculo de médias móveis, sinalizando o sensor afetado na UI.
   - **Congelamento da Linha de Base:** Durante uma anomalia ativa, nunca atualizar estatísticas de referência (*moving averages* / escalonamento), ou a janela deslizante absorve a falha como novo "normal".
   - **Normalização em Baixa Variância:** Se usar Min-Max em janelas curtas onde o poço está muito estável, ruído numérico mínimo gera explosão de erro; adotar *deadband* / piso de variância ou *dithering* controlado ($0$–$0.5\%$ da média).
2. **Camada `detection` (LightGBM / TreeSHAP / ISA-18.2):**
   - **Regime de Válvulas & Supressão Pós-Manobra (ISA-18.2):** A correlação entre `P-PDG`, `P-TPT` e `T-TPT` muda drasticamente ao operar válvulas (`M2`, `DHSV`, *choke*). É indispensável incluir estado de estabilização/supressão (`Analyzing` / *shelving* temporário) após mudanças de estado de válvulas para evitar *alarm flood* por transientes operacionais legítimos.
   - **Rejeição *Open-Set* em Vez de Softmax Cego:** Um classificador multiclasse padrão sempre força falhas desconhecidas (ex.: falha de ICV) para dentro de uma das classes 1–9. Adotar pontuação *one-vs-all* com limiar de confiança ($\tau$) + detector de anomalia não supervisionado (ou distância/OOD) evita diagnósticos errados de classe 2 ou 5 quando surgir uma falha inédita.
   - **Atenção à Classe 4 (*Flow Instability*) e Classe 6 (*Instance-level*):** A Classe 4 tem variação relativa minúscula ($0.06\%$ em `P-PDG`) e alta sobreposição no espaço latente (pior desempenho em todos os modelos: F1 `0.68–0.69`). Já a Classe 6 apresentou baixa acurácia por instância (`0.34 ± 0.42`) apesar de alta acurácia por amostra (`0.94`), evidenciando que avaliar apenas no nível de *sample* pode mascarar falhas inteiras perdidas em instâncias curtas.
   - **Risco de Vazamento em Split Aleatório de Janelas:** A tese realiza *100 splits aleatórios* em amostras/janelas de 200 s; no 3W Well Copilot devemos manter estritamente **split agrupado por instância/arquivo (`GroupKFold` / `instance_id`)** para não superestimar métricas por autocorrelação temporal.
   - **Foco nos 4 Sensores Principais:** Usar `P-PDG`, `T-PDG`, `P-TPT` e `T-TPT` (ou até só `TPT` + `PDG`) garante portabilidade real entre poços com instrumentação incompleta.
3. **Camada `agent_rag` (Agente RAG de SOPs):**
   - **Fusão Neuro-Simbólica / Física + ML:** O Cap. 2 (DD + LSTM) e o Cap. 3 (Equação de Motiee + LSTM para hidratos, reduzindo FNR de $20.10\%$ para $4.80\%$) mostram que combinar o score de ML com regras analíticas/PVT traz explicabilidade operacional imediata. O agente RAG deve confrontar a predição do LightGBM/SHAP com regras termodinâmicas (e.g., curva de formação de hidratos) e verificar histórico recente de manobras de válvulas nos SOPs.
   - **Fluxo *Human-in-the-Loop* para Novidades:** Quando o motor de detecção sinalizar evento anômalo de baixa confiança nas classes conhecidas (*"none of the classes"* / *virtual class*), o agente deve sugerir ao operador a verificação de causa raiz e possível abertura de novo tipo de ocorrência, em vez de cravar um SOP incorreto.
4. **Camada `ui` (UI de Sala de Controle):**
   - O protótipo Web/Node-RED apresentado nos Caps. 2 e 3 reforça o valor de exibir em tempo real: (a) valores absolutos dos sensores (`PDG`, `TPT`), (b) erro relativo às médias móveis, (c) score de anomalia com linha de limiar/tolerância e severidade em 3 níveis (baixo $>30\%$, médio $>70\%$, alto $>100\%$), e (d) **bandeiras explícitas de estado operacional** (`Normal`, `Analyzing`, `Frozen Sensor`, `Anomalous` e risco de hidrato na curva P×T).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: o PDF possui 101 páginas físicas; a numeração impressa do documento inicia como "12" na página 14 do PDF).*

| Seção / Capítulo | Páginas PDF | Páginas Impressas | Conteúdo-Chave, Figuras e Tabelas |
| :--- | :---: | :---: | :--- |
| Pré-textuais, Resumo, Abstract, Sumário, Listas | 1–13 | – | Capa, ficha catalográfica, Resumo/Abstract, listas de figuras/tabelas (p. 4 sem texto extraível) |
| **Cap. 1 — Introduction** | 14–26 | 12–24 | Contexto OWL, Related Work, Hipótese, Metodologia cíclica (Fig. 1.1), Variação extrema por classe (Tabela 1.1, p. 21 PDF), Delimitações |
| **Cap. 2 — Dual Approach (DD + LSTM)** | 27–47 | 25–45 | Correlações por válvula M2 (Fig. 2.2), Decision Diagram (Fig. 2.3), Esquema ANM (Fig. 2.4), LSTM AE (Fig. 2.5), SMAPE & $tol_{IA}$ (pp. 34–35 PDF), Casos reais Wells 1–3 & Benchmarks DHSV (Tabelas 2.1–2.4, pp. 40–44 PDF), Protótipo UI (Fig. 2.12) |
| **Cap. 3 — Binary LSTM Ensembles** | 48–61 | 46–59 | Variáveis 3W 2.0 (Tabela 3.1), Correlação Hidrato (Fig. 3.3), Motiee PVT (Eq. 3.1–3.2, Fig. 3.5), Tamanhos de janela 150–7500 s (Tabela 3.2), Benchmark vs. Analítico e Multiclass/OCSVM/Marins (Tabelas 3.3–3.4, pp. 56–57 PDF), Sistema Hidrato (Fig. 3.10) |
| **Cap. 4 — Open-World Learning Strategy** | 62–91 | 60–89 | Fluxograma OWL (Fig. 4.1), AE Detecção vs. AE 128-D vs. VAE/DCN (Figs. 4.2–4.5, Tabela 4.1), Voto ponderado Binary+OCSVM+AE (Eq. 4.5–4.7, Tabela 4.4), Estimador RF (Tabela 4.2, Eq. 4.1, Tabela 4.5), Filtro Dinâmico de Distância (Eq. 4.2–4.4), Ablação Clusterização (Tabelas 4.6–4.10), Caso ICV Fault + Classe 10 (Fig. 4.14–4.16, Tabela 4.11), Tempos GPU T4 (Tabela 4.12) |
| **Cap. 5 — Final Remarks** | 92–94 | 90–92 | Síntese das contribuições, limitações e trabalhos futuros |
| **Bibliography** | 95–101 | 93–99 | Referências bibliográficas completas |
