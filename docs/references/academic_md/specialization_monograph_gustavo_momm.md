---
title: "Detecção de anomalias em sensores de poços submarinos com uso de redes neurais artificiais"
author: "Gustavo Garcia Momm"
advisor: "Prof. Dr. Anna Helena Reali Costa"
year: 2022
institution: "Instituto de Ciências Matemáticas e de Computação, Universidade de São Paulo (ICMC/USP) — MBA em Inteligência Artificial e Big Data"
degree_type: "specialization_monograph"
original_language: "pt"
page_count: 48
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/specialization_monograph_gustavo_momm.pdf"
classes_3w_covered: [0]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "QGL"]
models_evaluated: ["MLP (Classificação Binária)", "MLP + Sliding-Window (Previsão)"]
relevant_project_layers: ["replay", "detection"]
---

# Detecção de anomalias em sensores de poços submarinos com uso de redes neurais artificiais

**Ficha Técnica:**
- **Autor:** Gustavo Garcia Momm
- **Orientadora:** Prof.ª Dr.ª Anna Helena Reali Costa
- **Instituição:** ICMC/USP (São Carlos) — Monografia de MBA em Inteligência Artificial e Big Data (2022)
- **Escopo no 3W:** Uso exclusivo de dados reais (`WELL`) do poço `w10` da versão inicial do 3W Dataset (Vargas et al., 2019 — Mendeley Data v1), focando na detecção de falhas/anomalias em **sensores** (especificamente `P-TPT`), e não na classificação multiclasse dos eventos de processo `0..9`.

---

## 1. Problema, Escopo e Contribuição Central

O trabalho investiga a aplicação de **Redes Neurais Artificiais (RNA)** do tipo *Multi-Layer Perceptron* (MLP) para detectar leituras anômalas em sensores de poços submarinos de petróleo, visando proteger análises a jusante (como *Digital Twins* e detectores de falhas operacionais) contra medições corrompidas por erros intrínsecos de instrumentação ou falhas de transmissão.

**Base de dados e recorte experimental:**
- **Versão do 3W utilizada:** 3W Dataset v1 (Vargas et al., 2019, `https://data.mendeley.com/datasets/r7774rwc7v/1`), descrito no trabalho como contendo dados reais de 16 poços da costa brasileira amostrados a **1 Hz** (com 31,17% de dados ausentes no banco completo). Não utiliza instâncias `SIMULATED` nem `DRAWN`, restringindo-se a instâncias reais (`WELL`).
- **Seleção de poço:** Entre os conjuntos com mais de $1 \times 10^6$ observações (`w1`, `w2`, `w5`, `w6`, `w8` e `w10`), o poço **`w10`** foi escolhido por apresentar aproximadamente **$1,1 \times 10^6$ observações** (~12 dias a 1 Hz) com boa cobertura temporal e distribuições físicas plausíveis das variáveis. O poço `w6` foi descartado apesar do volume porque apresentou congelamento (*frozen sensor*) na variável `P-PDG`.
- **Contribuição central (comparação de duas formulações supervisionadas com MLP):**
  1. **Modelo de Classificação Binária:** Trata os dados originais de `w10` como leituras corretas (`classe 0`, descartando a coluna `class` original do 3W) e injeta ruído gaussiano artificial em 50% das amostras da variável `P-TPT` (`classe 1` = anomalia de sensor), avaliando a sensibilidade do classificador à magnitude da perturbação.
  2. **Modelo de Previsão (*Sliding-Window*):** Utiliza uma janela deslizante de 180 s (3 min) com as 4 variáveis selecionadas para prever o próximo instante ($t$) da variável `P-TPT` em condição normal, permitindo detectar anomalias em produção pela comparação entre valor medido e valor predito frente a um limiar de desvio.
- **Conclusão principal:** O modelo de previsão tem maior aplicabilidade prática por não depender de rótulos artificiais nem de um nível específico de perturbação sintética durante o treinamento, alcançando $R^2 > 0,95$ nos três conjuntos de teste independentes, embora apresente custo computacional de processamento aproximadamente **5 vezes superior** ao do modelo de classificação.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### Localização dos sensores e escoamento multifásico
O fluido proveniente da rocha-reservatório escoa do fundo do poço até a plataforma de produção passando por três pontos principais de instrumentação (Figura 1, p. 16):
- **Fundo do poço (PDG — *Permanent Downhole Gauge*):** mede pressão (`P-PDG`) e temperatura (`T-PDG`, embora no subconjunto analisado do 3W seja listada `P-PDG`).
- **Cabeça do poço (TPT — *Temperature and Pressure Transmitter*):** mede pressão (`P-TPT`) e temperatura (`T-TPT`).
- **Plataforma / Árvore de produção (PCK — *Production Choke* e linha de *Gas Lift*):** mede pressão a montante do *choke* de produção (`P-MON-CKP`), temperatura a jusante (`T-JUS-CKP`), pressão e temperatura a jusante da válvula de controle de gás de elevação artificial (`P-JUS-CKGL` e `T-JUS-CKGL`) e vazão de gás de *gas lift* (`QGL`).

### Categorias de falhas de sensores vs. comportamento observado no `w10`
Seguindo Jäger et al. (2014), o texto classifica as falhas de sensores em quatro categorias (Figura 2, p. 15–16):
1. **Atraso (*delay*):** defasagem temporal em relação ao valor real.
2. **Deslocamento (*offset* / *bias*):** desvio sistemático ou estocástico em relação ao sinal real.
3. **Alteração de valores (*outliers* / ruído):** picos espúrios ou aumento de variância.
4. **Indisponibilidade / Congelamento:** ausência de dados (`NaN`) ou travamento em um valor constante (como identificado em `P-PDG` do poço `w6`, Figura 11, p. 30).

### Regimes e assinaturas observadas no poço `w10`
- **Dois regimes operacionais distintos:** O poço `w10` apresenta dois períodos temporais separados por uma lacuna de dados (duas faixas contínuas na Figura 9f, p. 28; séries normalizadas na Figura 12, p. 30). Os *boxplots* comparativos entre o 1.º e o 2.º momento (Figura 16, p. 34) mostram deslocamento da mediana entre os períodos devido à mudança de condição de processo, mantendo intervalos interquartis (Q1–Q3) comparáveis.
- **Anomalias intrínsecas presentes nos dados brutos de `w10`:**
  - `P-TPT`: presença de dados espúrios pontuais (*spikes*) que se destacam da tendência local (Figura 12b, p. 30).
  - `P-PDG`: comportamento anômalo próximo ao fim do período de observação (Figura 12a, p. 30 vs. série limpa na Figura 13, p. 31).
  - **Decomposição espectral qualitativa:** As variáveis exibem uma componente de **baixa frequência** associada à dinâmica física do processo de escoamento e uma componente de **alta frequência** associada possivelmente a ruído de medição.
- **Nota sobre transientes `+100`:** A monografia não modela explicitamente a separação entre regime estacionário e transiente (`+100`) das classes de falha `1..9` do 3W, pois descarta a coluna `class` e trata falhas pontuais de sensor (`P-TPT`).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### Limpeza e filtragem inicial
1. **Remoção de valores fisicamente inválidos:** Exclusão de valores não numéricos (`NaN`) e de leituras **menores ou iguais a zero ($\le 0$)** na análise inicial de qualidade, por não possuírem significado físico esperado em operação real para essas grandezas (Seção 3.2, p. 28).
2. **Análise de lacunas e congelamento:** Mapeamento binário de disponibilidade (Figura 9) e inspeção de histogramas (Figuras 10 e 11). `w6` foi rejeitado por baixa dispersão (*frozen sensor*) em `P-PDG`; `w10` foi selecionado por possuir $1,1 \times 10^6$ observações válidas e boa variabilidade.
3. **Seleção de variáveis por correlação:**
   - A matriz de correlação de Pearson sobre as 6 variáveis normalizadas por Z-score (Figura 14, p. 32) revelou forte correlação inversa de `T-TPT` com `P-MON-CKP` e `QGL`, e forte correlação direta entre `P-MON-CKP` e `QGL`.
   - *Observação de consistência documental:* Na Seção 3.3 (p. 31), o texto afirma desconsiderar `T-TPT` e `P-MONT-CKP`, mas na Seção 3.5 (p. 33) e nos gráficos subsequentes (Figuras 16, 17, 18 e 19, p. 34–35) as variáveis efetivamente removidas foram `timestamp`, `P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`, `class` e `T-TPT`, restando **4 variáveis de entrada** nos modelos: **`P-PDG`**, **`P-TPT`**, **`P-MON-CKP`** e **`T-JUS-CKP`**.

### Normalização e imputação na etapa de treinamento
- **Normalização Z-score:** $z = (x - \mu) / \sigma$, calculada sobre os dados de treino/validação e aplicada com os mesmos parâmetros ($\mu, \sigma$) aos conjuntos de teste.
- **Imputação de dados faltantes:** Substituição pela média na etapa de preparação dos dados (Seção 3.5, p. 33).

### Divisão Treino / Validação / Teste e Janelamento
- **Conjuntos de teste (holdout temporal):** Foram isolados **3 blocos contínuos de 20 minutos** cada ($3 \times 1.200 = 3.600$ amostras a 1 Hz), representando respectivamente o **começo**, o **meio** e o **fim** do histórico de `w10` — correspondendo a **0,34% dos dados totais** (Seção 3.5, p. 33; Figuras 17–19, p. 35). Esses trechos nunca foram vistos no treino nem na validação.
- **Treino e Validação:** Os **99,66%** restantes foram divididos em **75% para treinamento** e **25% para validação**. *(Ponto de atenção metodológica: não é detalhado se a divisão 75/25 foi aleatória ou sequencial; em caso de split aleatório em séries altamente autocorrelacionadas, há risco de data leakage temporal entre treino e validação, embora os 3 conjuntos de teste de 20 min tenham sido isolados por blocos temporais).*
- **Janelamento (*Sliding-Window*, apenas no Modelo de Previsão):**
  - Tamanho da janela de entrada: **$p = 180$ segundos (3 minutos = 180 observações consecutivas a 1 Hz)** das 4 variáveis selecionadas ($X_{t-1}$ a $X_{t-p}$).
  - Passo (*stride*): **1 segundo (1 observação)**.
  - Horizonte de previsão: **1 passo à frente ($t$, 1 segundo seguinte)** apenas para a variável alvo `P-TPT` ($\hat{X}_t$). Nos primeiros 180 pontos de cada conjunto de teste não há predição (warm-up da janela).

---

## 4. Engenharia de Atributos (Features) e Modelos

O trabalho não realiza engenharia explícita de atributos estatísticos manuais (como média móvel, curtose, FFT ou derivadas); utiliza diretamente as séries normalizadas por Z-score como entrada das redes neurais.

### Formulação matemática base (MLP)
Cada neurônio $k$ combina as entradas $x = (x_1, \dots, x_m)$:
$$v_k = \sum_{i=1}^{m} (w_{ki} \cdot x_i + b_k), \qquad y_k = \varphi(v_k)$$
Com funções de ativação ReLU $\varphi(z) = \max(0, z)$ nas camadas ocultas e sigmoide logística na saída de classificação *(nota: a Eq. 2.3 do PDF contém gralha gráfica $\frac{1}{1 - e^{-z}}$ em vez de $\frac{1}{1 + e^{-z}}$)*.

### Modelo 1: Classificação Supervisionada (MLP — Keras/TensorFlow)
- **Entradas ($m = 4$):** Vetor instantâneo $x_t = (\text{P-PDG}_t, \text{P-TPT}_t, \text{P-MON-CKP}_t, \text{T-JUS-CKP}_t)$.
- **Arquitetura (baseada em Saad et al., 2021):** `Input(4) -> Dense(8, ReLU) -> Dense(4, ReLU) -> Dense(2, ReLU) -> Output(1, Sigmoid)`.
- **Geração de rótulos sintéticos de falha de sensor (baseada em Guo e Nurre, 1991):**
  - Dados originais do `w10` = `classe 0` (normal).
  - Em **50%** das amostras de treino e validação de `P-TPT`, soma-se ruído gaussiano $\omega \sim \mathcal{N}(0, (1{,}5\epsilon)^2)$, onde $\epsilon$ é a metade da amplitude máxima da variável previamente normalizada (`classe 1` = anomalia de deslocamento estocástico).
  - Em um segundo experimento de sensibilidade, o desvio padrão do ruído foi reduzido à metade ($\sigma = 0{,}75\epsilon$).
- **Treinamento:** Otimizador Adam, função de perda *Binary Cross-Entropy*:
  $$\text{Loss} = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i \log \hat{y}_i + (1 - y_i)\log(1 - \hat{y}_i) \right]$$
  Early stopping com *patience* de 20 épocas ($\Delta\text{loss} \le 10^{-4}$), máximo de 300 épocas.
- **Regra de decisão:** Saída contínua $\hat{y} \in [0, 1]$ com limiar fixo de **0,5** ($\hat{y} > 0{,}5 \Rightarrow$ anomalia de sensor).

### Modelo 2: Previsão Temporal (*Sliding-Window* MLP)
- **Entradas ($m = 720$):** Janela achatada (*flattened*) de $180 \text{ s} \times 4 \text{ variáveis} = 720$ atributos.
- **Arquitetura:** `Input(720) -> Dense(1440, ReLU) -> Dense(720, ReLU) -> Dense(360, ReLU) -> Output(1, Linear)` (mantendo a mesma proporção de neurônios entre camadas da arquitetura de classificação: $1\times \to 2\times \to 1\times \to 0{,}5\times$).
- **Alvo:** Valor normalizado de `P-TPT` no instante $t$ ($\hat{X}_t$).
- **Treinamento:** Otimizador Adam (taxas testadas: $10^{-7}$, $10^{-5}$, $10^{-4}$), *batch size* = 60, função de perda / avaliação na validação via **MAPE**:
  $$\text{MAPE}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} \frac{|y_i - \hat{y}_i|}{\max(\epsilon, |y_i|)}$$
  Early stopping com $\Delta_{\min} = 10^{-4}$, *patience* = 20 épocas, limite de 1.000 épocas.
- **Regra de detecção proposta (conceitual):** Comparar o valor medido de `P-TPT` com o valor predito $\hat{X}_t$ e disparar anomalia caso o resíduo $|y_t - \hat{y}_t|$ exceda um critério de desvio previamente definido (a monografia avalia a acurácia de reconstrução/previsão nos 3 conjuntos normais de teste, sem calibrar nem testar numericamente um limiar de resíduo sobre falhas reais).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Modelo de Classificação Binária (`P-TPT` com ruído $\sigma = 1{,}5\epsilon$)
Resultados na validação para diferentes hiperparâmetros (Tabela 4, p. 39):

| Caso | Taxa de Aprendizado | Batch Size | Épocas (parada) | Perda (BCE) | Precisão | Revocação (Recall) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (selecionado)** | $10^{-3}$ | 120 | 194 | 0,239 | **0,988** | 0,843 | **0,910** |
| 2 | $10^{-4}$ | 120 | 138 | 0,242 | 0,981 | 0,845 | 0,908 |
| 3 | $10^{-5}$ | 120 | 300 | 0,254 | 0,979 | 0,830 | 0,898 |
| 4 | $10^{-3}$ | 60 | 190 | **0,237** | 0,983 | 0,846 | **0,910** |
| 5 | $10^{-3}$ | 180 | 198 | 0,239 | 0,981 | **0,847** | 0,909 |

- **Avaliação nos 3 Conjuntos de Teste originais (sem ruído injetado, esperado = 100% classe 0):**
  - Conjunto de Teste 1: **0%** de falsos positivos (0% anômalo).
  - Conjunto de Teste 2: **0%** de falsos positivos (0% anômalo).
  - Conjunto de Teste 3: **1,1%** de falsos positivos (classificados erroneamente como anômalos).

### 5.2 Sensibilidade do Classificador à Redução do Ruído ($\sigma = 0{,}75\epsilon$)
Quando o desvio padrão do ruído gaussiano de treino foi reduzido pela metade (Tabela 6, p. 42):

| Taxa de Aprendizado | Batch Size | Épocas | Perda (BCE) | Precisão | Revocação | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^{-3}$ | 120 | 113 | 0,365 | 0,959 | 0,720 | 0,822 |

- **Colapso nos 3 Conjuntos de Teste originais (sem ruído injetado):**
  - Conjunto de Teste 1: **100%** dos dados classificados erroneamente como anômalos (100% falso alarme).
  - Conjunto de Teste 2: **5,5%** classificados erroneamente como anômalos.
  - Conjunto de Teste 3: **3,9%** classificados erroneamente como anômalos.
  - *Achado crítico:* O classificador binário supervisionado treinado com perturbação sintética torna-se altamente dependente da escala do ruído injetado e perde separabilidade quando a anomalia é sutil frente à variabilidade natural do processo.

### 5.3 Modelo de Previsão (*Sliding-Window* = 180 s)
Seleção de taxa de aprendizado na validação via MAPE (Tabela 5, p. 41):

| Caso | Janela [s] | Taxa de Aprendizado | Batch Size | Épocas (parada) | Perda na Validação (MAPE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A | 180 | $10^{-7}$ | 60 | 1000 | 78,7307 |
| **B (selecionado)** | **180** | **$10^{-5}$** | **60** | **284** | **22,9253** |
| C | 180 | $10^{-4}$ | 60 | 145 | 35,1222 |

Desempenho do Caso B nos 3 Conjuntos de Teste de 20 minutos (Tabela 7, p. 44), avaliado por $R^2$ e $\text{RMSE}$ (sobre séries normalizadas por Z-score):

| Métrica | Conjunto de Teste 1 | Conjunto de Teste 2 | Conjunto de Teste 3 |
| :--- | :---: | :---: | :---: |
| **$R^2$** | 0,951 | **0,979** | 0,971 |
| **RMSE** | 0,167 | **0,112** | 0,132 |

- O Conjunto de Teste 1 apresentou $R^2$ ligeiramente inferior (0,951) devido à menor variação relativa de `P-TPT` em relação às demais variáveis nesse trecho.
- **Custo computacional:** O modelo de previsão demandou cerca de **5× mais tempo de processamento** do que o modelo de classificação (Capítulo 5, p. 45).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Armadilhas identificadas no trabalho
1. **Imputação global pela média e Z-score em poços com múltiplos regimes:** O `w10` possui dois patamares operacionais distintos separados por lacuna de dados. Preencher `NaN` pela média global cria saltos artificiais na série temporal, e normalizar por Z-score global sem segmentar o regime operacional pode mascarar mudanças de *setpoint* (como fechamento/abertura de *choke*).
2. **Remoção indiscriminada de valores $\le 0$:** Embora útil para pressões absolutas (`P-PDG`, `P-TPT`, `P-MON-CKP`), zerar/descartar $\le 0$ indistintamente pode eliminar estados operacionais legítimos em `QGL = 0` (poço sem injeção de gás lift) ou temperaturas em °C próximas/abaixo de zero em cenários extremos, além de apagar evidência de falha de sensor tipo *congelamento em zero*.
3. **Classificador binário com ruído sintético é frágil:** Injetar ruído gaussiano i.i.d. por amostra cria um detector de variância/amplitude instantânea que colapsa (100% de falso positivo no Teste 1) quando a perturbação é reduzida à metade — além de não capturar falhas temporais realistas como *drift* lento, *bias* constante ou *frozen sensor*.
4. **Avaliação incompleta do detector por previsão:** O modelo *Sliding-Window* foi validado apenas na fidelidade de reconstrução ($R^2$, $\text{RMSE}$) em trechos saudáveis, sem demonstrar curva ROC/PR, atraso de detecção ou taxa de falsos alarmes (*FAR*) quando submetido a falhas reais ou injetadas de sensores.
5. **Inconsistência menor na seleção de variáveis:** O texto cita desconsiderar `T-TPT` e `P-MON-CKP` na p. 31, mas mantém `P-MON-CKP` e remove `QGL` e `T-TPT` no pipeline efetivo da p. 33–35.

### Lições acionáveis por camada do 3W Well Copilot
- **Camada `replay` (Replay 1 Hz & Qualidade de Dados):**
  - Validar explicitamente **sensores congelados (*frozen*)** antes do replay/inferência (o autor flagrou `P-PDG` travado em `w6` inspecionando dispersão/histograma).
  - Não usar imputação por média global em fluxos 1 Hz; preferir `NaN`-awareness nativa (como LightGBM) ou *forward-fill* com limite máximo de janela e *flag* explícita de qualidade de sinal.
  - Considerar filtragem passa-baixa ou separação de alta frequência (recomendação explícita do autor no Cap. 5) para reduzir ruído de instrumentação sem apagar assinaturas transientes (`+100`).
- **Camada `detection` (Motor LightGBM / TreeSHAP / ISA-18.2):**
  - **Separar anomalia de sensor vs. evento de processo:** Modelos de classificação de falhas de poço (classes `1..9`) podem gerar falsos alarmes críticos se `P-TPT` ou `P-PDG` estiverem com *offset*, *spike* ou congelamento. Um estágio leve de *sanity-check* de sensor (baseado em consistência multivariada ou residuais temporais em janelas de ~180 s) protege o detector principal.
  - **Alerta sobre custo vs. ganho:** Redes MLP densas com janela achatada de 720 entradas consomem ~5× mais tempo de treino/processamento; arquiteturas baseadas em árvores (LightGBM sobre atributos estatísticos de janela) tendem a ser muito mais rápidas e naturalmente robustas a `NaN` e escalas heterogêneas.
  - **Histerese e ISA-18.2:** A presença de *spikes* pontuais em `P-TPT` no `w10` e os 1,1% de falsos positivos no Teste 3 reforçam que decisões amostra-a-amostra geram *chattering* de alarme, exigindo persistência temporal / banda morta antes de acionar alertas ao operador.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Conteúdo Principal | Páginas (PDF) |
| :--- | :--- | :---: |
| **Pré-textuais** | Capa, folha de rosto, ficha catalográfica, Resumo, Abstract, Lista de Siglas, Sumário | 1–13 |
| **Cap. 1 — Introdução** | Motivação (DeepWater Horizon, Digital Twin), localização dos sensores (Fig. 1), categorias de falhas de sensores (Fig. 2), 31,17% ausentes no 3W, objetivos | 15–17 |
| **Cap. 2 — Fundamentação Teórica** | Taxonomia de detecção de anomalias (Hodge & Austin; Gupta et al.), teoria de MLP/Backpropagation, revisão do estado da arte (Guo & Nurre, Jäger et al. Tabela 1, Aggrey & Davies Fig. 7, Sobrinho et al., Saad et al., Tabela 2) | 19–25 |
| **Cap. 3 — Base de Dados Utilizada** | Descrição do 3W v1 (16 poços, 1 Hz), volume por poço (Fig. 8), lacunas (Fig. 9), seleção do `w10` e descarte do `w6` por congelamento de `P-PDG` (Figs. 10–13), matriz de correlação (Figs. 14–15), *boxplots* dos 2 regimes (Fig. 16), split 3×20 min teste + 75/25 treino/validação e Z-score (Figs. 17–19) | 27–35 |
| **Cap. 4 — Desenvolvimento e Resultados** | **4.1** MLP Classificação (`4-8-4-2-1`, ruído gaussiano em `P-TPT`, Tabela 3 métricas, Tabela 4 resultados); **4.2** MLP Previsão *Sliding-Window* 180 s (`720-1440-720-360-1`, MAPE, Tabela 5); **4.3** Avaliação nos 3 conjuntos de teste, teste com ruído reduzido (Tabela 6, Fig. 24–25) e $R^2$/RMSE da previsão (Tabela 7, Fig. 26) | 37–44 |
| **Cap. 5 — Conclusão** | Síntese comparativa (previsão superior na prática, porém ~5× mais custosa), filtro de alta frequência e uso de dados reais rotulados como trabalhos futuros | 45 |
| **Referências** | 15 referências bibliográficas (Vargas et al. 2019, Sobrinho et al. 2020, Saad et al. 2021, Jäger et al. 2014, Guo & Nurre 1991, etc.) | 47–48 |
