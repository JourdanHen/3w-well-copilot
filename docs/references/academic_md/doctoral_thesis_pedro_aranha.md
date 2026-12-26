---
title: "Desenvolvimento de metodologias baseadas em dados para predição de anomalias e garantia da integridade de poços na produção offshore de petróleo utilizando abordagens de aprendizado de máquina"
author: "Pedro Esteves Aranha"
advisor: "Prof. Dr. Marcio Augusto Sampaio Pinto (Orientador); Profa. Dra. Nara Angélica Policarpo (Coorientadora)"
year: 2025
institution: "Universidade de São Paulo (USP) — Escola Politécnica, Departamento de Engenharia de Minas e de Petróleo"
degree_type: "doctoral_thesis"
original_language: "en"
page_count: 123
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_pedro_aranha.pdf"
classes_3w_covered: [0, 2]
variables_3w_used: ["P-PDG", "T-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "ESTADO-DHSV", "ESTADO-M1", "ESTADO-M2", "ESTADO-W1", "ESTADO-W2", "ESTADO-XO", "ESTADO-PXO", "ABER-CKP"]
models_evaluated: ["Local Outlier Factor (LOF)", "Decision Diagram + LSTM Autoencoder (DD+LSTM)", "Transformer + 1D-CNN (TRANS-A/B/C/D)"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Desenvolvimento de metodologias baseadas em dados para predição de anomalias e garantia da integridade de poços na produção offshore de petróleo utilizando abordagens de aprendizado de máquina

**Ficha Técnica Resumida**
- **Autor:** Pedro Esteves Aranha (Tese de Doutorado — Versão Corrigida, 2025).
- **Orientação:** Prof. Dr. Marcio Augusto Sampaio Pinto; Coorientação: Profa. Dra. Nara Angélica Policarpo.
- **Instituição:** Escola Politécnica da Universidade de São Paulo (EPUSP), Área de Engenharia de Minas.
- **Idioma original:** Corpo textual em Inglês (composto por 3 artigos publicados em *Journal of Petroleum Exploration and Production Technology* [2024a], *SPE Journal* [2024b] e *Petroleum Exploration and Development* [2025]); elementos pré-textuais em Português e Inglês.
- **Escopo de Dados:** Benchmark público 3W (Vargas et al., 2019 — Classe 0 normal e Classe 2 fechamento espúrio de DHSV) + dados reais proprietários de >250 poços produtores/injetores em ~20 FPSOs do Pré-Sal (Bacia de Santos e Bacia de Campos), incluindo >200 poços com Completação Inteligente (*Intelligent Well Completion* — IWC).
- **Hardware de Referência:** Python 3.9, CPU Intel Core i7-12800H 2.40 GHz, 32 GB RAM, GPU Nvidia T600 4 GB.

---

## 1. Problema, Escopo e Contribuição Central

A tese ataca o problema da **detecção precoce e não supervisionada de anomalias de integridade de poços offshore** durante a produção e injeção, motivada pelos requisitos regulatórios do **SGIP (Sistema de Gerenciamento da Integridade de Poços — Resolução ANP nº 46/2016)** e pelos altos custos de intervenção com sonda marítima e perda de produção (NPT). A premissa central é operar puramente a partir de séries temporais de sensores de poço e superfície, com **dependência mínima ou nula** de modelos geológicos detalhados, propriedades PVT de fluido ou parâmetros mecânicos individuais do poço.

Como anomalias reais de integridade são raras e fortemente desbalanceadas, o autor rejeita classificadores puramente supervisionados em favor de três metodologias evolutivas de **detecção de novidade/anomalia (one-class / não supervisionadas)**, publicadas em capítulos independentes:

1. **Capítulo 2 — LOF Deslizante (*Novelty and Outlier Detection*):** Detector não supervisionado baseado em densidade local (*Local Outlier Factor*) com janela deslizante adaptativa e retreinamento contínuo apenas em janelas normais, focado em **fechamento espúrio de DHSV** (Classe 2 no 3W). Validado em **15 instâncias `WELL` reais** do dataset 3W (1 Hz) e em 4 poços reais do Pré-Sal da Bacia de Santos (30 s).
2. **Capítulo 3 — Arquitetura Dual `DD+LSTM`:** Sistema híbrido combinando um **Diagrama de Decisão (DD) baseado em regras físicas/estados de válvulas** e um **Autoencoder LSTM** treinado continuamente sobre dados classificados como normais pelo DD. Capaz de identificar anomalias mapeadas (DHSV/M1 fechada, W1 fechada, M2 fechada, vazamento na coluna / comunicação coluna-anular por GLV) e anomalias não mapeadas. Validado em **22 instâncias da Classe 2 do 3W** e implantado em produção real em **>20 FPSOs monitorando >250 poços**.
3. **Capítulo 4 — `TRANS-D` (Transformer + 1D-CNN sobre Pressões Diferenciais):** Modelo preditivo baseado em *Stacked Transformer Encoder* + convolução 1D focado em **Completação Inteligente (IWC)** e **movimento/fechamento espúrio de ICVs (*Interval Control Valves*)**, onde LOF e `DD+LSTM` falham devido à dinâmica multizona complexa. Validado em **19 instâncias da Classe 2 do 3W** e em **8 eventos reais de ICVs** distribuídos em 6 poços produtores e injetores WAG do Pré-Sal (de um parque monitorado de ~200 IWCs).

**Versão do 3W e Tipos de Instância:** Utiliza exclusivamente **instâncias reais (`WELL`)** da base pública de Vargas et al. (2019) — especificamente a Classe 0 (operação normal) e a Classe 2 (fechamento espúrio de DHSV). Instâncias `SIMULATED` e `DRAWN` do 3W não são utilizadas como base principal nos benchmarks de tabela.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### 2.1 Assinaturas Físicas Mapeadas
* **Fechamento Espúrio de DHSV / M1 (Classe 2 no 3W):** Frequentemente ocorre sem indicação hidráulica na superfície (sem queda perceptível na pressão da linha de controle). A assinatura física capturada pelos sensores é a **divergência de pressão através da barreira**: `P-PDG` (abaixo da DHSV, próximo ao reservatório) **aumenta** devido ao *buildup* de pressão, enquanto `P-TPT` (acima da DHSV, na ANM) **cai** bruscamente e `T-TPT` tende a cair por perda de fluxo quente ascendente.
* **Fechamento Espúrio de W1 (Wing Valve):** Com `ESTADO-W1` indicando aberta e abertura de choke (`ABER-CKP`) constante, há um **aumento súbito simultâneo em `P-TPT` e `P-PDG`**, pois a restrição ocorre a jusante do TPT.
* **Comunicação Coluna–Anular (ex.: falha em VGL / Gas Lift Valve):** No caso real do Poço #2 (Cap. 3), ocorreu pressurização anômala mesmo com o poço fechado devido à comunicação de pressão pela válvula de gas lift, detectável pela alteração de acoplamento entre `P-PDG`, `PT` (anular/linha) e `P-TPT`.
* **Dependência do Estado das Válvulas na Correlação entre Sensores (Fig. 14):** O autor demonstra via matrizes de correlação que o estado das válvulas (ex.: válvula Master 2 `M2` aberta vs. fechada) **inverte ou altera drasticamente a correlação entre pressões e temperaturas**. Portanto, modelos não podem misturar regimes de estados de válvulas sem segmentação ou estado `Analyzing`.
* **Completação Inteligente (IWC) e ICVs Multizona (Cap. 4):** Poços do Pré-Sal possuem 2 ou 3 zonas (Superior `U`, Intermediária `I`, Inferior `L`) controladas por ICVs hidráulicas com linha de fechamento comum (*common close line*) e linhas de abertura individuais. Fechamentos ou movimentos parciais espúrios de ICVs alteram o fluxo entre o anular em frente a cada zona (`P-U-PDG`, `P-I-PDG`, `P-L-PDG`) e a coluna (`P-PDG`), gerando assinaturas muito mais claras nos **diferenciais de pressão (`DP1..DP7`)** do que nos sensores absolutos isolados. Falhas incluem ainda bloqueio por hidratos na *stab plate* da ANM e vazamentos em linhas de controle.

### 2.2 Tratamento do Regime Transiente (`+100`) vs. Estacionário
* **Unificação para Detecção Precoce:** Tanto no Cap. 2 quanto no Cap. 4, os períodos rotulados no 3W como **estado transiente de falha (`+100`, ex.: `102`)** e **estado estacionário de falha (`2`)** são **unificados em uma única classe anômala (`fault`)** contra a classe normal (`0`), visando maximizar o tempo disponível para reação do operador (ciclagem de válvula).
* **Transientes Planejados vs. Anomalias (Cap. 3 — Estado `Analyzing`):** Mudanças legítimas comandadas pelo operador nos estados de válvulas (`M1`, `M2`, `W1`, `W2`, `DHSV`, `XO`, `PXO`, `CHOKE`) causam transientes severos de P e T. O `Decision Diagram` coloca o poço em modo **`Analyzing` (standby)** até a estabilização termohidráulica para evitar falsos positivos. Porém, o próprio Cap. 3 revela uma armadilha: no 1º evento do Poço #1, o evento anômalo ocorreu durante ou próximo a uma transição de parâmetros enquanto o LSTM estava em `Analyzing`, fazendo com que apenas o DD capturasse o evento e o LSTM perdesse a janela!

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Limpeza, `NaN`, Sensores Congelados e Ruído
* **Tratamento de `NaN` no 3W:** O autor observa que não havia `NaN` nas variáveis de processo selecionadas nas instâncias filtradas da Classe 2, mas havia poucos pontos sem rótulo (`NaN` na coluna `class`). Regra aplicada: pontos `NaN` situados **entre o período transiente e o estacionário de falha** foram rotulados como falha; os demais como normal.
* **Seleção de Instâncias (Cap. 2):** Algumas instâncias da Classe 2 do 3W foram descartadas porque **não continham dados normais no início da série temporal** (requisito indispensável para treinar a janela inicial de normalidade de um detector *one-class*).
* **Dados Reais de Campo (30 s vs. 1 Hz):** Os dados do 3W têm amostragem de **1 Hz (1 s)**, enquanto os sistemas SCADA reais do Pré-Sal entregam dados a cada **30 segundos**, com lacunas esporádicas (*gaps*).
* **Proteções do Sistema Produtivo (Cap. 3):**
  1. **Detecção de Sensores Congelados (*Frozen Sensors*):** Verifica repetição idêntica de valores ao longo de um intervalo de tempo e reporta na saída para suprimir falsos positivos.
  2. **Filtro de Dados Inválidos:** Descarta valores nulos ou não numéricos antes da inferência.
  3. **Injeção de Ruído Uniforme Anti-Saturação (Cap. 3, Eq. 12):** Quando sensores reais apresentam baixíssima variância (resolução ou condição física estável), o MinMaxScaler amplifica micro-oscilações e gera falsos alarmes. Solução adotada antes do escalonamento:
     $$y = x' + \varepsilon, \quad \varepsilon \sim \mathcal{U}(0,\; 0.005 \cdot \bar{x})$$
     (ruído uniforme entre 0% e 0,5% da média dos dados recebidos).

### 3.2 Normalização
* **Capítulo 2 (LOF):** `StandardScaler` (média zero, variância unitária), ajustado por janela de treino.
* **Capítulo 3 (`DD+LSTM`):** `MinMaxScaler` para $[0, 1]$: $x' = \frac{x - \min(x)}{\max(x) - \min(x)}$, recalculado a cada novo retreinamento de 500 amostras normais.
* **Capítulo 4 (`TRANS`):** `MinMaxScaler` para $[0, 1]$.

### 3.3 Janelamento Deslizante, Retreinamento Contínuo e Prevenção de *Data Leakage*
* **LOF (Cap. 2):**
  - **Base 3W (1 Hz):** Janela inicial de treino = **240 amostras (4 min)**; janela de teste = **60 amostras subsequentes (1 min)**; passo deslizante = **60 s**. Se a média do índice $cp$ na janela de teste $\ge \text{cp\_threshold}$, a janela é dada como normal e o treino desliza usando os últimos **180 s (3 min)** (ou mantendo o tamanho de janela sem contaminação). **Regra crítica anti-contaminação:** se a janela de teste falhar (anomalia detectada), **o modelo NÃO é retreinado**; apenas avança e testa as próximas janelas contra o último modelo normal congelado.
  - **Campo Real (30 s):** Mantém **240 amostras para treino (= 2 horas)** e **60 amostras para teste (= 30 minutos)**.
* **DD+LSTM (Cap. 3):**
  - O módulo de aprendizagem acumula **500 pontos normais** (validados pelo DD, equivalendo a ~5.000 s de produção com passo efetivo de ~10 s) antes de treinar a rede (estado `Network not trained` durante o acúmulo).
  - Para mitigar *concept/data drift*, um **novo treinamento completo** é disparado toda vez que **500 novas instâncias normais** são acumuladas, e **cada esquema de válvulas possui sua própria rede LSTM dedicada**.
* **TRANS-D (Cap. 4):**
  - **Base 3W (1 Hz):** Janela de entrada $L = 60$ amostras (1 min, passo 1) e horizonte de previsão $\tau = 60$ s.
  - **Campo Real IWC (30 s):** Janela de entrada $L = 60$ amostras (**30 minutos**) e horizonte $\tau = 60$ amostras (**30 minutos**).
  - **Treino em Campo:** Dados históricos de **3 meses** por poço, filtrando especificamente **2 horas antes e 2 horas depois** de aberturas, fechamentos ou mudanças de vazão em condições normais (excluindo longos períodos estacionários para focar em dinâmicas de manobra). Split cronológico/de dados normais em **80% treino / 20% validação**, com modelos separados para poços produtores e injetores.
  - **Sem vazamento futuro na atenção:** O Transformer utiliza *masked multi-head self-attention* (máscara triangular superior na matriz de atenção) garantindo causalidade temporal.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Variáveis Utilizadas e Engenharia de Atributos
* **Cap. 2 (LOF):** 4 variáveis brutas do 3W: `P-TPT` (Pa), `T-TPT` (°C), `P-PDG` (Pa), `P-MON-CKP` (Pa). Nos poços reais: `P-PDG`, `P-TPT`, `T-TPT`, `CHK` (% abertura).
* **Cap. 3 (`DD+LSTM`):**
  - Entradas da LSTM (5 variáveis): Pressões `P-TPT`, `PT`, `P-PDG` e temperaturas `T-TPT`, `T-PDG`.
  - Entradas adicionais do DD: Estados binários de válvulas `DHSV`, `M1`, `M2`, `W1`, `W2`, `XO`, `PXO` e abertura da `Choke` (%).
* **Cap. 4 (`TRANS`):**
  - No 3W público (3 variáveis): `P-TPT`, `T-TPT`, `P-PDG`.
  - Em IWC (12 sensores brutos): `P-TPT`, `T-TPT`, `P-PDG`, `P-U-PDG`, `P-I-PDG`, `P-L-PDG`, `T-PDG`, `T-U-PDG`, `T-I-PDG`, `T-L-PDG`, `P-SURFACE`, `CHOKE`.
  - **Atributos Calculados de Pressão Diferencial (Física Multizona):**
    - `DP1` = `P-TPT` − `P-PDG` (perda de carga na coluna)
    - `DP2` = `P-PDG` − `P-U-PDG` (queda na ICV Superior)
    - `DP3` = `P-PDG` − `P-L-PDG` (queda na ICV Inferior)
    - `DP4` = `P-U-PDG` − `P-L-PDG` (diferencial entre zonas U e L)
    - `DP5` = `P-PDG` − `P-I-PDG` (3 zonas: queda na ICV Intermediária)
    - `DP6` = `P-L-PDG` − `P-I-PDG`
    - `DP7` = `P-I-PDG` − `P-U-PDG`
  - **4 configurações avaliadas:** `TRANS-A` (12 brutos), `TRANS-B` (4–5 pressões brutas), `TRANS-C` (pressões brutas + DPs: 8–12 features), `TRANS-D` (**apenas `DP1..DP4` ou `DP1..DP7`**: 4 ou 7 features). **`TRANS-D` venceu disparado** por reduzir ruído de sensor e capturar diretamente a redistribuição de vazão causada por ICVs.

### 4.2 Formulações, Arquiteturas e Hiperparâmetros
1. **Local Outlier Factor (LOF — Scikit-learn):**
   - Densidade de alcançabilidade local:
     $$\text{lrd}_{\text{MinPts}}(p) = \frac{|N_{\text{MinPts}}(p)|}{\sum_{o \in N_{\text{MinPts}}(p)} \text{reach-dist}_{\text{MinPts}}(p, o)}, \quad \text{LOF}_{\text{MinPts}}(p) = \frac{\sum_{o \in N_{\text{MinPts}}(p)} \frac{\text{lrd}(o)}{\text{lrd}(p)}}{|N_{\text{MinPts}}(p)|}$$
   - Hiperparâmetros (via Grid Search): `n_neighbors = 32`, `algorithm = 'ball_tree'`, `leaf_size = 30`, `metric = 'minkowski'`, `p = 2`, `contamination = 'auto'`, `novelty = True`.
   - Regra de decisão: Média do índice $cp \in [-1, 1]$ na janela de teste comparada a `cp_threshold = 0` (se $\overline{cp} \ge 0 \Rightarrow$ Normal; se $\overline{cp} < 0 \Rightarrow$ Anômalo). Sensibilidade testada em `{0, 0.05, 0.10, 0.20}`.

2. **Decision Diagram + LSTM Autoencoder (`DD+LSTM`):**
   - **DD:** Árvore de regras hierárquica que verifica estado inicial/mudança de válvula (ativa `Analyzing`), analisa desvios relativos de média móvel (limiar de 5% no DD) e classifica em `Normal`, `Anomalous` ou diagnósticos específicos (`M1/DHSV Closed`, `W1 Closed`, `M2 Closed`, `Tubing leakage`).
   - **LSTM Autoencoder (Keras/Adam):** Sequência de camadas Encoder/Decoder LSTM com ativação ReLU (Fig. 17), treinado por **500 épocas**, `batch_size = 100`.
   - **Função de Erro e Limiar Estatístico:** Erro de reconstrução via **SMAPE**:
     $$\text{SMAPE} = \frac{100\%}{n}\sum_{t=1}^{n} \frac{|F_t - A_t|}{(|A_t| + |F_t|)/2}$$
     *(Nota: no PDF Eq. 9 está impresso $|F_t + A_t|$ por gralha tipográfica, tratando-se do SMAPE clássico de erro absoluto).*
   - Limiar de detecção Gaussiano com $k = 3$ (99,7%):
     $$tol_{AI} = \mu + 3\sigma$$
     Com estratificação operacional de risco: excesso de **+30% (baixo risco)**, **+70% (médio risco)** e **+100% (alto risco)**.

3. **Transformer + 1D-CNN (`TRANS`):**
   - Arquitetura baseada em Kim et al. (2023): $N = 16$ camadas *Transformer Encoder* com *masked multi-head self-attention*; representações intermediárias $h^1 \dots h^N$ empilhadas (*stacked*):
     $$h_{\text{encoder\_output}} = \text{stack}(h^1, \dots, h^N) \in \mathbb{R}^{(d \cdot N) \times L}$$
   - Decodificador com **1D CNN** para fundir informações hierárquicas ($h_{\text{conved}} \in \mathbb{R}^{d \times L}$) seguida de camada linear prevendo $\hat{X}_{t+\tau}$.
   - Hiperparâmetros: 16 camadas, `input_size = 3` (3W) ou `4..12` (IWC), `num_heads = 3` (3W) ou `4..12` (IWC), `window_size L = 60`, `forecasting tau = 60`, `lr = 0.001`, `epochs = 20` (3W) ou `10` (IWC), perda MSE.
   - Score de anomalia: distância Euclidiana instantânea entre previsto e real; limiar $tol_{AI} = \mu + 3\sigma$.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Benchmark 1 — Base Pública 3W (Classe 2: Fechamento Espúrio de DHSV)

#### Sensibilidade do LOF ao `cp_threshold` (15 instâncias reais do 3W — Tabelas 4 a 7)
| `cp_threshold` | ACC (média ± DP) | Precisão (PR) | Recall (REC) | Especificidade (SP) | F1-Score | ACCb (média ± DP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.00 (ótimo)** | **0.9919 ± 0.0071** | **0.9970 ± 0.0038** | 0.9968 ± 0.0057 | **0.9852 ± 0.0295** | **0.9969 ± 0.0030** | **0.9910 ± 0.0143** |
| 0.05 | 0.9814 ± 0.0412 | 0.9761 ± 0.0798 | 0.9975 ± 0.0054 | 0.9675 ± 0.0677 | 0.9849 ± 0.0478 | 0.9825 ± 0.0344 |
| 0.10 | 0.9601 ± 0.1006 | 0.9550 ± 0.1348 | 0.9981 ± 0.0052 | 0.9180 ± 0.1782 | 0.9702 ± 0.0906 | 0.9580 ± 0.0887 |
| 0.20 | 0.9122 ± 0.1408 | 0.9013 ± 0.1739 | 0.9982 ± 0.0052 | 0.7917 ± 0.3172 | 0.9375 ± 0.1126 | 0.8949 ± 0.1580 |

*Tempos de detecção (TD) do LOF para `cp_threshold = 0` nas 15 instâncias:* variaram de **-26 s** (antecipação pré-rótulo) a **+46 s** após o início do evento, com maioria entre -24 s e +26 s.

#### Comparativo Consolidado no 3W — Classe 2 (Tabelas 8, 10, 11 e 19)
| Método / Referência | Acurácia (ACC) | F1-Score | ACCb | IIP |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (Marins et al., 2021) | 0.8708 | — | — | 0.58 |
| Decision Tree (Turan & Jaschke, 2021) | 0.6000 | 0.4900 | — | — |
| LSTM Autoencoder (Machado et al., 2022) | **0.9992** | 0.9360 | — | **1.00** |
| Decision Diagram isolado (DD — Cap. 3, 22 inst.) | 0.9727 | 0.9758 | 0.9615 | **1.00** |
| **DD + LSTM (Cap. 3, 22 inst.)** | 0.9894 | 0.9917 | 0.9771 | **1.00** |
| **LOF (`cp_threshold = 0`, Cap. 2, 15 inst.)** | 0.9991 *(Tab. 8/19)* / 0.9919 *(Tab. 4)* | **0.9969** | **0.9910** | **1.00** |
| **TRANS (Cap. 4, 19 inst.)** | 0.9861 | 0.9882 | 0.9769 | **1.00** |

### 5.2 Benchmark 2 — Poços Reais do Pré-Sal (Bacia de Santos)

#### LOF em Poços Produtores/Injetores do Pré-Sal (Tabela 9)
| Caso Real | ACC | F1-Score | ACCb | Observação Operacional |
| :--- | :---: | :---: | :---: | :--- |
| Well #1 (Produtor, 1.955 m LDA) | 0.9606 | 0.9797 | 0.8819 | Detectado às 14:32; confirmação humana às 14:54 (+22 min antes) |
| Well #2 (Produtor, 2.029 m LDA) | 0.9561 | 0.9438 | 0.9191 | Detectado antes da percepção em campo |
| Well #3 — 1º evento (2.041 m LDA) | 0.9635 | 0.9972 | 0.9257 | Ciclagem e reabertura segura |
| Well #3 — 2º evento | 0.9848 | 0.9909 | 0.9587 | Ciclagem e reabertura segura |
| Well #4 (Injetor, 2.022 m LDA) | 0.9106 | 0.9430 | 0.7870 | Detectado antes do campo |

#### DD + LSTM em Poços Reais do Pré-Sal (Tabelas 12 e 13)
| Caso Real | SMAPE | ACCb (DD isolado) | F1 (DD isolado) | ACCb (DD+LSTM) | F1 (DD+LSTM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Well #1 — 1º evento | 39.148 | — | — | — | — *(DD capturou; humano não)* |
| Well #1 — 2º evento | 48.312 | 0.9800 | 0.9306 | **0.9886** (0.9987 Tab. 12) | **0.9373** (0.9987 Tab. 12) |
| Well #2 (Comunicação GLV) | 33.136 | 0.9990 | 0.9998 | **0.9998** | **0.9998** |
| Well #3 (Injetor WAG) | 23.390 | 0.9988 | 0.9983 | **0.9995** | **0.9993** |

#### Completação Inteligente (IWC / ICVs) — Comparativo `DD+LSTM` vs. `LOF` vs. `TRANS-D` (Tabela 21, 8 eventos em 6 poços)
| Caso IWC | `DD+LSTM` ACCb / F1 | `LOF` ACCb / F1 | `TRANS-D` ACC / ACCb / F1 |
| :--- | :---: | :---: | :---: |
| Well #1 — 1º evento (Prod.) | 0.7012 / 0.5611 | 0.7810 / 0.6363 | **0.9642 / 0.9794 / 0.9475** |
| Well #1 — 2º evento (Prod.) | 0.8119 / 0.7686 | 0.8341 / 0.8539 | **0.9625 / 0.9703 / 0.9692** |
| Well #1 — 3º evento (Prod.) | 0.7326 / 0.7696 | 0.7532 / 0.7339 | **0.9702 / 0.9791 / 0.9787** |
| Well #2 (Injetor Água) | 0.2242 / 0.0000 | 0.5968 / 0.2953 | **0.9704 / 0.9889 / 0.9346** |
| Well #3 (Injetor WAG, 3 zonas) | 0.7753 / 0.8638 | 0.8472 / 0.9267 | **0.9740 / 0.9816 / 0.9806** |
| Well #4 (Injetor WAG) | 0.7339 / 0.7344 | 0.5000 / 0.6428 | **0.9026 / 0.9303 / 0.9231** |
| Well #5 (Prod. Open-hole) | 0.6891 / 0.7393 | 0.5102 / 0.6496 | **0.9788 / 0.9900 / 0.9885** |
| Well #6 (Injetor WAG) | 0.7130 / 0.7667 | 0.7757 / 0.8179 | **0.9128 / 0.9358 / 0.9375** |
| **Média Global (8 casos)** | **0.6726 / 0.6504** | **0.6997 / 0.6945** | **0.9544 / 0.9694 / 0.9574** |

*(Ganho do `TRANS-D` sobre os anteriores em ICVs: +38,5% de acurácia relativa sobre `DD+LSTM` e `LOF`; impacto econômico estimado de ~$1,4 milhão USD por anomalia identificada ou ~$400 mil USD ao evitar 4h de parada em poço de 3.500 m³/d).*

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Para a Camada `replay` (Streaming 1 Hz e Qualidade de Dados)
* **Sensores congelados e ruído zero-variância:** Em poços reais ou janelas estáveis do 3W, variáveis com baixa variação fazem o escalonamento explodir a sensibilidade do detector. Devemos implementar no stream de replay um **detector de sinal congelado** (repetição contínua de valor) e cautela com normalizadores em janelas curtas com variância próxima de zero.
* **Diferença de cadência 1 Hz vs. 30 s:** Nossos modelos treinados no 3W (1 Hz) assumem resolução de 1 s; se futuramente ingerirmos SCADA real (30 s), janelas definidas em *número de amostras* (ex.: 240 pts = 4 min vs. 2 h) mudam completamente a escala física dos transientes. Parametrizar janelas em **segundos físicos**, não apenas em contagem de amostras.

### Para a Camada `detection` (LightGBM / TreeSHAP / ISA-18.2)
* **Gating por estado de válvulas (`Analyzing`):** A correlação entre `P-PDG`, `P-TPT` e `T-TPT` muda radicalmente quando `ESTADO-M2`, `ESTADO-M1`, `ESTADO-W1` ou `ESTADO-DHSV` mudam (Fig. 14). Um modelo único sem *awareness* de manobra gerará falsos positivos durante partidas/paradas planejadas. Nossa lógica ISA-18.2 (*shelving* / supressão transitória durante manobras comandadas) tem respaldo direto no estado `Analyzing` do `DD+LSTM`.
* **Features físicas diferenciais (`DP`) superam sensores absolutos:** A vitória absoluta do `TRANS-D` (somente diferenciais de pressão `P-TPT - P-PDG`, etc.) sobre `TRANS-A/B/C` prova que **diferenciais de pressão entre pontos da coluna** são mais robustos a *concept drift* de reservatório e ruído de medição do que valores absolutos de pressão. Incluir $\Delta P_{\text{col}} = \text{P-PDG} - \text{P-TPT}$ e $\Delta P_{\text{choke}} = \text{P-MON-CKP} - \text{P-JUS-CKP}$ no nosso extrator de features é altamente recomendado.
* **Cuidado com retreinamento contínuo contaminado:** A regra do Cap. 2 (nunca retreinar ou atualizar baseline normal se a janela atual for classificada como anômala) é essencial para evitar que o detector "aprenda a falha como normal" em anomalias lentas.
* **Trade-off computacional e generalização (Tabela 22):** `TRANS-D` tem alta complexidade, alto custo computacional e baixa generalização entre poços (exige 3 meses de histórico por poço), enquanto modelos mais leves generalizam melhor — reforçando a escolha pragmática do nosso projeto por **LightGBM** com features diferenciais e TreeSHAP para inferência em tempo real de baixo custo.

### Para a Camada `agent_rag` (Agente RAG de SOPs)
* **Ação corretiva específica por válvula:** A tese documenta o procedimento padrão de campo para fechamento espúrio de DHSV e ICV: **ciclagem da válvula (*valve cycling*) e reabertura controlada**, após confirmação cruzada de assinatura (`P-PDG` subindo + `P-TPT`/`T-TPT` caindo com linha hidráulica aparentemente normal). O RAG deve distinguir fechamento espúrio de DHSV vs. fechamento de W1 (ambos `P-TPT` e `P-PDG` sobem juntos) para não recomendar ciclagem da válvula errada.
* **Severidade em camadas (`+30% / +70% / +100%` acima de $tol_{AI}$):** Excelente padrão de escalonamento de severidade que pode mapear diretamente para níveis de prioridade de alarme ISA-18.2 (Baixo / Médio / Alto) no copiloto.

### Para a Camada `ui` (UI de Sala de Controle)
* **Visualização paralela de estado simbólico + score contínuo:** A interface do protótipo (Fig. 24) mostra lado a lado os valores absolutos, os erros relativos de média móvel e o *anomaly score* contínuo contra a linha horizontal de limiar ($tol_{AI}$), além de badges explícitos para `Frozen Sensor`, `Analyzing` (transiente de manobra) e diagnóstico de válvula (`DHSV/M1 Closed`). Reproduzir esse tripé (Série Temporal + Score/SHAP vs. Limiar + Status de Qualidade/Manobra) reduz drasticamente a fadiga de alarme.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*Nota: A numeração abaixo refere-se às páginas físicas do arquivo PDF (1 a 123); os números impressos no topo das páginas têm offset de +1 a +2 a partir do Capítulo 1.*

- **Páginas 1–16:** Pré-textuais (Capa, Folha de Rosto, Resumo/Abstract, Listas de Figuras/Tabelas/Abreviações, Sumário).
- **Páginas 17–26:** **Capítulo 1 — Introduction** (Motivação regulatória SGIP/ANP nº 46/2016, Revisão de Literatura, Objetivos, Visão Geral da Tese).
- **Páginas 27–50:** **Capítulo 2 — Unsupervised Machine Learning Model (LOF)** (Metodologia de janelas Fig. 2–3 p. 30–31; Equações LOF p. 33–34; Seleção das 15 instâncias do 3W Tab. 2 p. 38; Hiperparâmetros Tab. 3 p. 39; Sensibilidade `cp_threshold` Tab. 4–7 p. 41–43; Comparativo 3W Tab. 8 p. 45; Casos reais do Pré-Sal Fig. 8–12 e Tab. 9 p. 46–49).
- **Páginas 51–79:** **Capítulo 3 — Deep Learning + Decision Diagram Dual Approach (`DD+LSTM`)** (Matrizes de correlação M2 aberta vs. fechada Fig. 14 p. 57; Estrutura do DD Fig. 15 p. 59; Esquema de válvulas Fig. 16 p. 60; Arquitetura LSTM Autoencoder Fig. 17 p. 62; Equações SMAPE e $tol_{AI}$ p. 62–63; Injeção de ruído Eq. 12 p. 66; Comparativo 3W Tab. 10–11 p. 69–70; Casos reais e protótipo Web Fig. 20–24 e Tab. 12–13 p. 72–77).
- **Páginas 80–109:** **Capítulo 4 — Transformer-Based Approach for IWC (`TRANS-D`)** (Arquitetura IWC Pré-Sal Fig. 25–26 p. 81–82; Arquitetura Transformer + 1D-CNN Fig. 27 p. 86; Equações de atenção e perda p. 86–90; Hiperparâmetros Tab. 14 p. 92; Sensores IWC e `DP1..DP7` Tab. 16–17 p. 96–97; Benchmark 3W Tab. 18–19 p. 100–101; Resultados IWC e comparativo `DD+LSTM`/`LOF`/`TRANS-D` Fig. 28–33 e Tab. 20–21 p. 103–108).
- **Páginas 110–112:** **Capítulo 5 — Conclusions** (Consolidação e Tabela 22 comparativa qualitativa p. 112).
- **Páginas 113–123:** **References** (Referências bibliográficas completas).
