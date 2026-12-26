---
title: "Análise e modelagem integrada de dados de garantia de escoamento"
author: "Gabriel Rabelo de Oliveira"
advisor: "Prof. Dr. Eugênio Libório Feitosa Fortaleza"
year: 2026
institution: "Universidade de Brasília (UnB) - Faculdade de Tecnologia (Engenharia Mecatrônica / Controle e Automação)"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 111
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_gabriel_rabelo.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 101, 102, 105, 106, 107, 108, 109]
variables_3w_used: ["P-PDG", "T-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "QGL"]
models_evaluated: ["Random Forest", "XGBoost", "CNN-LSTM", "CNN-1D (FCN)"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Análise e modelagem integrada de dados de garantia de escoamento

**Ficha Técnica Resumida:**
- **Autor:** Gabriel Rabelo de Oliveira
- **Orientador:** Prof. Dr. Eugênio Libório Feitosa Fortaleza (UnB/FT/ENM)
- **Banca Examinadora:** Prof. Dr. Jones Yudi Mori Alves da Silva (UnB), Prof. Dr. Vinícius Vígolo (UnB), Me. Vinícius Rafael de Freitas (Kognitus)
- **Tipo / Ano:** Trabalho de Conclusão de Curso (Engenharia de Controle e Automação / Engenharia Mecatrônica) — Brasília, 14 de julho de 2026 (PRH-ANP-57/UnB e FAPESP / InfraLab)
- **Base de Dados:** Petrobras **3W Dataset 2.0.0** (2.228 instâncias brutas em 40 poços físicos reais; após filtragem de qualidade, 1.409 instâncias / 449.397 janelas de 300 s)
- **Hardware / Stack:** Python 3 (`scikit-learn`, `XGBoost`, `Keras/TensorFlow`, `NumPy`, `SciPy`, `Optuna`, `SHAP`); CPU AMD Ryzen 5 5600X (6C/12T), 16 GB RAM, GPU NVIDIA GeForce RTX 2060 (6 GB)

---

## 1. Problema, Escopo e Contribuição Central

O trabalho desenvolve, avalia e interpreta um pipeline de Aprendizado de Máquina (ML) para **classificação contínua do estado operacional de poços de petróleo offshore** no contexto de Garantia de Escoamento (GARESC), especialmente relevante em cenários de pré-sal (lâminas d'água > 2.000 m, baixas temperaturas e altas pressões no leito marinho).

### Versão do 3W e Composição das Instâncias
Foi utilizada a versão **3W Dataset 2.0.0** (Vargas et al., 2025), amostrada a **1 Hz**, composta originalmente por **2.228 instâncias** em arquivos Apache Parquet (`.parquet`), divididas por origem:
- **Reais (`WELL-[ID].parquet`):** 1.119 instâncias provenientes de 40 poços físicos reais (`WELL-00001` a `WELL-00042`, sem 17 e 18 na Tabela 2.6).
- **Simuladas (`SIMULATED-[ID].parquet`):** 1.089 instâncias geradas no simulador multifásico OLGA.
- **Desenhadas manualmente (`DRAWN-[ID].parquet`):** 20 instâncias construídas por especialistas (10 na Classe 1 e 10 na Classe 7).

Distribuição bruta das 2.228 instâncias por classe no 3W 2.0.0 (Tabela 2.5):
- **Classe 0 (Normal):** 594 (594 reais, 0 simuladas, 0 desenhadas)
- **Classe 1 (Aumento Abrupto de BSW):** 128 (4 reais, 114 simuladas, 10 desenhadas)
- **Classe 2 (Fechamento Espúrio da DHSV):** 38 (22 reais, 16 simuladas, 0 desenhadas)
- **Classe 3 (Golfadas Severas):** 106 (32 reais, 74 simuladas, 0 desenhadas)
- **Classe 4 (Instabilidade de Fluxo):** 343 (343 reais, 0 simuladas, 0 desenhadas)
- **Classe 5 (Perda Rápida de Produtividade):** 450 (11 reais, 439 simuladas, 0 desenhadas)
- **Classe 6 (Restrição Rápida no PCK):** 221 (6 reais, 215 simuladas, 0 desenhadas)
- **Classe 7 (Incrustação no PCK):** 46 (36 reais, 0 simuladas, 10 desenhadas)
- **Classe 8 (Hidrato na Linha de Produção):** 95 (14 reais, 81 simuladas, 0 desenhadas)
- **Classe 9 (Hidrato na Linha de Serviço):** 207 (57 reais, 150 simuladas, 0 desenhadas)

> **Nota de Escopo de Rótulos:** O 3W 2.0.0 possui `class` (tipo de evento + transiente `+100`) e `state` (produção, fechamento, reinício, despressurização). O autor **não utiliza** a coluna `state`, utilizando apenas `class` para classificar **17 estados operacionais**: Normal (`0`), 9 eventos ativos (`1..9`) e 7 estados transientes (`101, 102, 105, 106, 107, 108, 109`). As classes `103` e `104` não ocorrem no dataset.

### Contribuições Centrais
1. **Formulação em 17 classes (Normal + Ativos + Transientes `+100`):** permite detecção precoce durante a rampa de degradação antes do estabelecimento pleno da falha.
2. **Comparação direta entre duas famílias de modelos:** Modelos baseados em árvores sobre 88 *handcrafted statistical features* (**Random Forest** e **XGBoost**) vs. Redes Neurais Profundas sobre janelas temporais brutas $300 \times 8$ (**CNN-LSTM** e **CNN-1D FCN**), sob o mesmo protocolo **GroupKFold (5 folds por `instance_id`)** com predições Out-of-Fold (OOF).
3. **Avaliação sistemática de 3 regimes de filtragem de sinal:** Sem filtro, Filtro Gaussiano ($\sigma = 2{,}0$) e Filtro Estatístico Adaptativo ($\sigma = 0{,}5$, Gomes 2022) para XGBoost e CNN-LSTM.
4. **Interpretabilidade física via SHAP (TreeExplainer) e MDI:** demonstração de que os modelos aprendem assinaturas fisicamente coerentes com o circuito de produção vs. circuito de gás lift.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### Arquitetura Submarina e Instrumentação
O sistema de produção offshore modelado pelo 3W compreende:
- **Fundo de Poço (PDG — *Permanent Downhole Gauge*):** `P-PDG` e `T-PDG` próximos ao reservatório.
- **Árvore de Natal Molhada (ANM / TPT — *Temperature and Pressure Transducer*):** `P-TPT` e `T-TPT` no leito marinho, além de válvulas `DHSV`, `PMV` (`M1`), `AMV` (`M2`), `PWV` (`W1`), `AWV` (`W2`), `PXO`, `XO`, `SDV-P`, `SDV-GL`.
- **Choke de Produção (PCK) e Manifold:** `P-MON-CKP`, `T-MON-CKP`, `P-JUS-CKP`, `T-JUS-CKP`, `ABER-CKP`.
- **Elevação Artificial por Gás Lift (linha de serviço):** `QGL`, `ABER-CKGL`, `P-MON-CKGL`, `P-JUS-CKGL` e bomba de serviço (`QBS`, `P-JUS-BS`).

### Comportamento Físico, Transientes (`+100`) e Assinaturas Descobertas
- **Operação Normal (`0`):** `P-PDG` e `P-TPT` mantêm patamares estáveis com baixa amplitude em torno da média, sujeitos apenas a ruído natural de medição e dinâmica nominal multifásica.
- **Propagação Multivariada e Variabilidade Intra-Classe:** uma perturbação (ex.: restrição no PCK) propaga-se quase imediatamente em múltiplos pontos de pressão e temperatura; contudo, um mesmo tipo de falha (ex.: Classe 9 — Hidrato na Linha de Serviço) exibe magnitudes, tempos de estabilização e baselines completamente distintos entre poços diferentes, inviabilizando limiares fixos universais.
- **Hidrato na Linha de Produção (`8` ativo / `108` transiente):**
  - *Fase Transiente (`108`):* dominada por `T-TPT_std` baixo (resfriamento consistente puxando a temperatura para baixo com menor oscilação nominal) e `T-JUS-CKP_diff2_std` baixo (queda uniforme de temperatura a jusante do choke devido ao crescimento progressivo do plugue), além de `T-JUS-CKP_max` e `QGL_max`.
  - *Fase Ativa (`8`):* caracterizada por diferencial de pressão ao longo do bloqueio entre a ANM e o manifold — **`P-TPT_min` alto** (acúmulo de pressão a montante na ANM) e **`P-MON-CKP_max` baixo** (queda de pressão no manifold por redução de fluxo), combinados com `T-TPT_std` baixo (fluido estagnado) e alterações em `T-JUS-CKP`.
- **Hidrato na Linha de Serviço / Gás Lift (`9` ativo / `109` transiente):**
  - Assinatura completamente isolada no circuito de injeção (variáveis da linha de produção `T-TPT`, `T-JUS-CKP` e `P-MON-CKP` praticamente não aparecem no topo do SHAP).
  - *Fase Transiente (`109`):* `QGL` ainda relativamente elevado e regular (`QGL_kurtosis` baixo, `QGL_min` e `QGL_mean` altos no RF; `QGL_iqr`, `QGL_diff2_std`, `QGL_std` no XGBoost) enquanto `P-JUS-CKGL_max` começa a subir pela resistência crescente ao escoamento.
  - *Fase Ativa (`9`):* bloqueio no duto gera **queda abrupta de `QGL` (`QGL_max` e `QGL_mean` baixos)** simultânea a **acúmulo de pressão a jusante do choke de gás lift (`P-JUS-CKGL_max` alto)** e oscilações de taxa de variação (`P-JUS-CKGL_diff1_std`).

### Anomalias de Dados e Armadilhas Intrínsecas do 3W 2.0.0
1. **Variáveis ausentes:** 65,9% das variáveis apresentam lacunas; sensores de estado de válvula, pressão anular (`P-ANULAR`) e bomba de serviço (`QBS`, `P-JUS-BS`) apresentam **NaN > 80%** na maioria das classes.
2. **Variáveis congeladas (*frozen*):** cerca de **9,8%** das variáveis mantêm valor constante por longos períodos.
3. **Concentração extrema por poço físico (Tabela 2.6):** 4 poços (`WELL-00001`, `WELL-00002`, `WELL-00005`, `WELL-00006`) concentram **53%** das 1.119 instâncias reais. Classe 4 tem 57% dos episódios em 2 poços (`WELL-00002` com 112 e `WELL-00010` com 83); Classe 7 tem 19/36 episódios reais em um único poço (`WELL-00024`).
4. **Label Noise nos Transientes:** rótulos foram aplicados retroativamente por inspeção visual. Em episódios reais (ex.: Classe 6, `ABER-CKP`, `P-MON-CKP`, `P-TPT`), os sensores já mostram desvio consistente vários minutos antes do timestamp oficial de início do estado transiente (ainda marcado como Classe 0).
5. **Rotulagem incompleta na Classe 9 real:** **43 das 57 instâncias reais** de Hidrato na Linha de Serviço não contêm rótulos `109` nem `9`, contribuindo apenas com amostras da Classe `0` (Normal).
6. **Cobertura efetiva dos 8 sensores contínuos (Fig. 2.9 e Seção 5.3.1):** sensores com cobertura > 70% (`P-TPT`, `P-PDG`, `P-MON-CKP`, `T-TPT`, `T-JUS-CKP`) dominam o SHAP; os de menor cobertura — `T-PDG` (24,4%), `QGL` (32,4%) e `P-JUS-CKGL` (37,3%) — têm importância global reduzida (exceto `QGL` e `P-JUS-CKGL` especificamente para Classe 9/109).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### Fluxo Sequencial e Gestão de Memória
- **Leitura em lotes:** `batch_size = 30` arquivos Parquet (~500 MB RAM por lote).
- **Limpeza de NaNs:**
  1. Remoção de colunas 100% `NaN`.
  2. **Forward-fill limitado a 60 amostras (60 s)** consecutivas, emulando comportamento SCADA que segura o último valor válido; lacunas > 60 s são mantidas como `NaN` para preservar causalidade temporal.
  3. **Descarte de instâncias** com **> 50% de `NaN` em `P-TPT`**.
- **Seleção de 8 sensores contínuos** (baseada em relevância física GARESC, cobertura no 3W e PCA sobre 13 sensores com cobertura > 10%):
  - Pressão: `P-PDG`, `P-TPT`, `P-MON-CKP`, `P-JUS-CKGL`
  - Temperatura: `T-PDG`, `T-TPT`, `T-JUS-CKP`
  - Vazão: `QGL`
  - *(Nota: variáveis binárias/categóricas de abertura e estado de válvulas foram excluídas, assim como `P-ANULAR`, `P-JUS-BS`, `QBS`, `P-JUS-CKP`, `T-MON-CKP`, `P-MON-CKGL`, `P-MON-SDV-P`, `P-PT-P`).*

### Normalização e Filtragem de Sinal
1. **Normalização Z-score por instância:**
   $$z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}$$
   onde $\mu_j$ e $\sigma_j$ são calculados sobre **toda a instância** para cada sensor $j$, removendo diferenças de patamar absoluto entre poços. *(Atenção: ver Seção 6 sobre causalidade em tempo real).*
2. **Regimes de Filtragem pós-Z-score comparados:**
   - **Sem Filtro:** sinal Z-score bruto.
   - **Filtro Gaussiano (padrão):** `scipy.ndimage.gaussian_filter1d` com $\sigma = 2{,}0$ amostras ($\pm 2\sigma = \pm 4$ amostras, suavização efetiva $\approx 10$ s a 1 Hz).
   - **Filtro Estatístico Adaptativo (Gomes, 2022):** passa-baixa não linear bidirecional (aplicado direto e inverso para fase zero) com $\sigma = 0{,}5$ (no espaço Z-score, variações $< 0{,}5\sigma_{\text{instância}}$ são atenuadas como ruído e saltos $> 0{,}5$ são preservados):
     $$\alpha[k] = \operatorname{erf}\left(\frac{|y_O[k-1] - y_I[k]|}{\sqrt{2} \cdot 2\sigma}\right), \quad y_O[k] = (1 - \alpha[k])\, y_O[k-1] + \alpha[k]\, y_I[k]$$

### Janelamento Deslizante, Rotulagem e Imputação Final
- **Tamanho da janela:** $T = 300$ amostras ($300\text{ s}$ a 1 Hz).
- **Passo (*stride*):** $\Delta t = 150$ amostras (50% de sobreposição).
- **Descarte de janelas:** janelas com 100% `NaN` em todos os sensores são removidas.
- **Volume resultante:** **449.397 janelas** extraídas de **1.409 instâncias** válidas.
- **Rotulagem da janela:** moda da coluna `class` dentro da janela $W_j$:
  $$y_j = \operatorname{moda}(\{c_t : t \in W_j\})$$
- **Imputação pós-extração de features:** valores `NaN` remanescentes nas 88 features são imputados pela **mediana calculada exclusivamente sobre as janelas daquela mesma instância**, evitando vazamento entre treino e teste.

### Distribuição Final das 449.397 Janelas (Tabela B.1)
| Classe | Evento (Estado) | Janelas | % |
| :--- | :--- | ---: | ---: |
| `0` | Normal | 102.040 | 22,71% |
| `1` | BSW (Ativo) | 19.305 | 4,30% |
| `2` | DHSV (Ativo) | 2.409 | 0,54% |
| `3` | Golfadas (Ativo) | 32.105 | 7,14% |
| `4` | Inst. Fluxo (Ativo) | 12.238 | 2,72% |
| `5` | Prod. Rápida (Ativo) | 70.018 | 15,58% |
| `6` | PCK Restr. (Ativo) | 25.645 | 5,71% |
| `7` | PCK Incrust. (Ativo) | 914 | 0,20% |
| `8` | Hidrato Prod. (Ativo) | 4.817 | 1,07% |
| `9` | Hidrato Serv. (Ativo) | 21.122 | 4,70% |
| `101` | BSW (Trans.) | 34.991 | 7,79% |
| `102` | DHSV (Trans.) | 937 | 0,21% |
| `105` | Prod. Rápida (Trans.) | 16.045 | 3,57% |
| `106` | PCK Restr. (Trans.) | 10.181 | 2,27% |
| `107` | PCK Incrust. (Trans.) | 48.982 | 10,90% |
| `108` | Hidrato Prod. (Trans.) | 27.934 | 6,22% |
| `109` | Hidrato Serv. (Trans.) | 19.714 | 4,39% |
| **Total** | **17 classes** | **449.397** | **100,00%** |

*(Razão de desbalanceamento aproximada de 112:1 entre Classe 0 e Classe 7).*

### Split Treino/Teste e Prevenção de Data Leakage
- **GroupKFold ($K = 5$) agrupado por `instance_id`:** impede que janelas sobrepostas de um mesmo episódio estejam em treino e teste simultaneamente.
- **Justificativa para `instance_id` em vez de `well_id`:** classes raras (ex.: BSW, Restrição no PCK) têm episódios reais concentrados em apenas 2–3 poços físicos; agrupar por `well_id` em 5 folds deixaria folds sem exemplos dessas classes. (Implicação: episódios distintos do mesmo poço físico podem cair em folds diferentes).
- **Nested CV (RF e XGBoost):** $K_{\text{out}} = 5$ folds externos + $K_{\text{in}} = 3$ folds internos via `RandomizedSearchCV` ($N = 20$ combinações $\rightarrow 300$ treinos por modelo).
- **Desbalanceamento:** compensado com `compute_class_weight('balanced')` calculado sobre as instâncias de treino de cada fold.

---

## 4. Engenharia de Atributos (Features) e Modelos

### Conjunto de 88 Features Estatísticas (RF e XGBoost)
Para cada um dos **8 sensores**, são extraídas **11 estatísticas** por janela de 300 s ($8 \times 11 = 88$ features):
1. `mean` — média aritmética
2. `std` — desvio padrão
3. `min` — valor mínimo
4. `max` — valor máximo
5. `median` — mediana
6. `iqr` — amplitude interquartil ($Q_3 - Q_1$)
7. `skewness` — assimetria amostral
8. `kurtosis` — curtose amostral
9. `diff1_std` — desvio padrão da 1ª derivada numérica (velocidade de variação)
10. `diff2_std` — desvio padrão da 2ª derivada numérica (aceleração de variação)
11. `max_zscore` — máximo Z-score interno da janela (intensidade do maior pico)

### Arquiteturas e Espaços de Hiperparâmetros
1. **Random Forest (`scikit-learn`):**
   - Entrada: 88 features; `max_features='sqrt'` ($\lfloor\sqrt{88}\rfloor = 9$ candidatos por nó; busca também testou `'log2'`).
   - Busca Nested CV: `n_estimators` $\in \{100, 200, 300\}$, `max_depth` $\in \{\text{None}, 10, 20, 30\}$, `min_samples_leaf` $\in \{1, 2, 4\}$, `max_features` $\in \{\text{'sqrt'}, \text{'log2'}\}$.
2. **XGBoost:**
   - Entrada: 88 features; objetivo `multi:softmax` (17 classes via `LabelEncoder`), `tree_method='hist'`.
   - Busca Nested CV: `n_estimators` $\in \{100, 200, 300, 500\}$, `max_depth` $\in \{3, 4, 6, 8\}$, `learning_rate` $\in \{0{,}01, 0{,}05, 0{,}1, 0{,}2\}$, `subsample` $\in \{0{,}7, 0{,}8, 1{,}0\}$, `colsample_bytree` $\in \{0{,}7, 0{,}8, 1{,}0\}$, `min_child_weight` $\in \{1, 3, 5\}$.
3. **CNN-1D (FCN — Wang, Yan e Oates, 2017):**
   - Entrada: tensor bruto normalizado $300 \times 8$.
   - Arquitetura fixa: 3 blocos `Conv1D + BatchNormalization + ReLU` (padding replicando extremidades) com (128 filtros, kernel=8), (256 filtros, kernel=5), (128 filtros, kernel=3) $\rightarrow$ `GlobalAveragePooling1D` $\rightarrow$ `Dense(17, softmax)`.
   - Treinamento: Adam (`lr = 1e-3`), máx. 100 épocas, EarlyStopping monitorando F1-macro (paciência 15 épocas), redução de LR por fator 0,5 após 7 épocas sem melhora, 15% das instâncias para validação interna. *(Obs.: Tabela 4.5 cita batch size = 256, enquanto Tabela A.3 cita 512).*
4. **CNN-LSTM:**
   - Entrada: tensor bruto normalizado $300 \times 8$.
   - Arquitetura: 2 blocos `Conv1D + BN + ReLU + MaxPooling1D` comprimindo a sequência de 300 para **75 timesteps** $\rightarrow$ `LSTM` $\rightarrow$ `Dropout` $\rightarrow$ `Dense(17, softmax)`.
   - Otimização: Optuna (30 trials no fold 0 do `GroupKFold(5)`, TPE + `MedianPruner`), atingindo F1-macro de validação de **0,762** no melhor trial com: `lstm_units = 128` (de `{32, 64, 128}`), `dropout_rate = 0,24` (de `[0,1; 0,5]`), `learning_rate = 1,09e-3` (de `[1e-4; 1e-2]`), `batch_size = 512` (de `{256, 512}`). Mesmos critérios de EarlyStopping e redução de LR da CNN-1D.

### Interpretabilidade (SHAP)
- `shap.TreeExplainer` exato sobre amostra estratificada de **3.000 janelas OOF** (proporcional às 17 classes).
- Nota técnica importante: RF produz saída no espaço de probabilidade $[0, 1]$, enquanto XGBoost produz valores SHAP em **log-odds** (ex.: para classe 7 com $f \approx 0{,}2\%$, valor base $\approx \log(0{,}002/0{,}998) \approx -6$). Importância global por sensor obtida somando $|\text{SHAP}|$ médio das 11 features por sensor.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

Todas as métricas abaixo são avaliações **Out-of-Fold (OOF)** concatenadas nos 5 folds do `GroupKFold`.

### 5.1 Comparação Global entre os 4 Modelos (Filtro Gaussiano, $\sigma = 2{,}0$ — Tabela 5.1)
| Modelo | F1-macro | F1-weighted | Acurácia |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **0,9082** | **0,9361** | **0,9364** |
| **Random Forest** | 0,8716 | 0,9308 | 0,9322 |
| **CNN-LSTM** | 0,7058 | 0,7607 | 0,7557 |
| **CNN-1D (FCN)** | 0,6685 | 0,7168 | 0,7107 |

- Modelos baseados em features (RF e XGBoost) superam as redes neurais em **~20 pontos percentuais (p.p.)** de F1-macro.
- XGBoost supera RF em **+3,7 p.p.** de F1-macro; CNN-LSTM supera CNN-1D em **+3,7 p.p.** (especialmente nos transientes).

### 5.2 F1-Score por Classe Operacional (Filtro Gaussiano, $\sigma = 2{,}0$ — Tabela 5.2)
| Cl. | Evento (Estado) | RF | XGBoost | CNN-LSTM | CNN-1D |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | Normal | 0,9022 | **0,9145** | 0,7459 | 0,6116 |
| `1` | BSW (Ativo) | **0,9410** | 0,9389 | 0,6768 | 0,6692 |
| `2` | DHSV (Ativo) | 0,9722 | **0,9729** | 0,9318 | 0,8961 |
| `3` | Golfadas (Ativo) | 0,9641 | **0,9674** | 0,9095 | 0,9170 |
| `4` | Inst. Fluxo (Ativo) | **0,9188** | 0,8988 | 0,6869 | 0,4727 |
| `5` | Prod. Rápida (Ativo) | 0,9789 | **0,9819** | 0,8992 | 0,8881 |
| `6` | PCK Restr. (Ativo) | **0,9904** | 0,9901 | 0,5940 | 0,6924 |
| `7` | PCK Incrust. (Ativo) | 0,0086 | **0,5712** | 0,3202 | 0,1816 |
| `8` | Hidrato Prod. (Ativo) | **0,8548** | 0,8497 | 0,8006 | 0,7944 |
| `9` | Hidrato Serv. (Ativo) | **0,9909** | 0,9895 | 0,9544 | 0,9404 |
| `101` | BSW (Trans.) | **0,9492** | 0,9289 | 0,6961 | 0,6848 |
| `102` | DHSV (Trans.) | 0,7864 | **0,8285** | 0,4809 | 0,3853 |
| `105` | Prod. Rápida (Trans.) | **0,8928** | 0,8899 | 0,5701 | 0,5929 |
| `106` | PCK Restr. (Trans.) | 0,9772 | **0,9775** | 0,4545 | 0,4515 |
| `107` | PCK Incrust. (Trans.) | **0,9073** | 0,9047 | 0,7061 | 0,6071 |
| `108` | Hidrato Prod. (Trans.) | 0,8204 | **0,8724** | 0,7544 | 0,7638 |
| `109` | Hidrato Serv. (Trans.) | 0,9616 | **0,9628** | 0,8170 | 0,8165 |

**Destaque crítico — Classe 7 (Incrustação no PCK Ativo, 914 janelas / 0,20%):**
- RF colapsa para **F1 = 0,0086** (~180 janelas por fold não sobrevivem bem à amostragem bootstrap do bagging).
- XGBoost atinge **F1 = 0,5712** graças ao *boosting* sequencial focado nos erros residuais.

### 5.3 Impacto dos Regimes de Filtragem de Sinal (Tabelas 5.3 a 5.6)

**Métricas Globais:**
| Modelo | Regime | F1-macro | F1-weighted | Acurácia |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | Sem Filtro | 0,9065 | 0,9339 | 0,9345 |
| **XGBoost** | Estatístico ($\sigma = 0{,}5$) | 0,9067 | **0,9401** | **0,9402** |
| **XGBoost** | Gaussiano ($\sigma = 2{,}0$) | **0,9082** | 0,9361 | 0,9364 |
| **CNN-LSTM** | Sem Filtro | 0,6778 | 0,7398 | 0,7344 |
| **CNN-LSTM** | Estatístico ($\sigma = 0{,}5$) | 0,6802 | 0,7369 | 0,7316 |
| **CNN-LSTM** | Gaussiano ($\sigma = 2{,}0$) | **0,7058** | **0,7607** | **0,7557** |

**F1-Score por Classe nos 3 Regimes (XGBoost e CNN-LSTM):**
| Cl. | Evento | XGB Gauss. | XGB Sem Filtro | XGB Estat. | CNN-LSTM Sem Filtro | CNN-LSTM Estat. | CNN-LSTM Gauss. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | Normal | 0,9145 | 0,9091 | **0,9168** | 0,7020 | 0,6903 | **0,7459** |
| `1` | BSW (Ativo) | 0,9389 | **0,9407** | 0,9403 | 0,6646 | 0,6666 | **0,6768** |
| `2` | DHSV (Ativo) | 0,9729 | **0,9733** | 0,9648 | 0,8825 | 0,9074 | **0,9318** |
| `3` | Golfadas (Ativo) | 0,9674 | **0,9757** | 0,9588 | 0,8917 | 0,9043 | **0,9095** |
| `4` | Inst. Fluxo (Ativo) | 0,8988 | **0,9063** | 0,8894 | 0,6322 | 0,6452 | **0,6869** |
| `5` | Prod. Rápida (Ativo) | 0,9819 | **0,9853** | 0,9804 | 0,8775 | 0,8875 | **0,8992** |
| `6` | PCK Restr. (Ativo) | 0,9901 | **0,9917** | 0,9911 | **0,6103** | 0,6027 | 0,5940 |
| `7` | PCK Incrust. (Ativo) | 0,5712 | 0,5260 | **0,5761** | 0,2014 | 0,2170 | **0,3202** |
| `8` | Hidrato Prod. (Ativo) | 0,8497 | **0,8508** | 0,8443 | 0,7612 | 0,7867 | **0,8006** |
| `9` | Hidrato Serv. (Ativo) | 0,9895 | **0,9899** | 0,9879 | 0,9469 | 0,9454 | **0,9544** |
| `101` | BSW (Trans.) | 0,9289 | 0,9281 | **0,9544** | 0,6877 | 0,6582 | **0,6961** |
| `102` | DHSV (Trans.) | 0,8285 | **0,8646** | 0,7718 | 0,3944 | 0,4180 | **0,4809** |
| `105` | Prod. Rápida (Trans.) | 0,8899 | **0,8955** | 0,8869 | 0,5581 | 0,5522 | **0,5701** |
| `106` | PCK Restr. (Trans.) | 0,9775 | **0,9794** | 0,9786 | 0,4449 | 0,4471 | **0,4545** |
| `107` | PCK Incrust. (Trans.) | 0,9047 | 0,9074 | **0,9210** | 0,6706 | 0,6908 | **0,7061** |
| `108` | Hidrato Prod. (Trans.) | 0,8724 | 0,8278 | **0,8914** | **0,7732** | 0,7443 | 0,7544 |
| `109` | Hidrato Serv. (Trans.) | **0,9628** | 0,9586 | 0,9605 | **0,8234** | 0,7991 | 0,8170 |

- **Síntese sobre filtragem:** no XGBoost, o impacto em F1-macro é pequeno ($\Delta \le 0{,}0017$), porém **o filtro estatístico melhora classes lentas/transientes** (`101`, `107`, `108`, `7`) enquanto **sem filtro preserva eventos rápidos/abruptos** (`102`: 0,8646 vs 0,7718 estatístico; `3`, `4`, `5`, `6`). Na CNN-LSTM, o filtro Gaussiano melhora em +2,8 p.p. de F1-macro sobre os outros regimes.

### 5.4 Importância Global por Sensor e Features (SHAP vs. MDI)
- **Ranking Global SHAP por sensor:** `T-TPT` é o #1 tanto no RF quanto no XGBoost, seguido por `P-PDG` e `P-TPT` (invertidos entre os dois), depois `P-MON-CKP` e `T-JUS-CKP` (todos com cobertura > 70%). Os 3 últimos são os de menor cobertura: `P-JUS-CKGL` (37,3%), `QGL` (32,4%) e `T-PDG` (24,4%).
- **Ranking Global MDI:**
  - *RF:* `T-TPT_std` (#1), `T-TPT_diff2_std` (#2), `T-TPT_iqr` (#3), `T-TPT_diff1_std` (#4), importância bem distribuída.
  - *XGBoost:* `QGL_max` ($\approx 0{,}14$) e `QGL_iqr` ($\approx 0{,}07$) dominam amplamente (todos os outros $< 0{,}04$) porque as primeiras árvores do boosting separam com alto ganho a assinatura limpa de bloqueio de gás lift (`9`/`109`).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Armadilhas e Limitações Metodológicas Identificadas
1. **Leakage sutil na normalização Z-score por instância:** a Seção 4.2.3 calcula $\mu_j$ e $\sigma_j$ sobre **toda a instância** (`offline`), o que usa informação futura da série temporal. Em um sistema de replay ou produção em tempo real (1 Hz), não há acesso ao $\mu_j, \sigma_j$ futuro da falha — é necessário normalizar com janela móvel causal / baseline histórico do poço ou trabalhar com estatísticas invariantes a escala/derivadas.
2. **Leakage residual de poço físico no `GroupKFold` por `instance_id`:** apesar de evitar vazamento temporal intra-episódio, episódios diferentes de um mesmo poço físico (ex.: `WELL-00002` com 326 episódios) podem cair em treino e teste simultaneamente, podendo inflar métricas em relação a um poço completamente inédito.
3. **Mistura de `SIMULATED` + `DRAWN` com `WELL` reais na avaliação:** instâncias simuladas/desenhadas são mais suaves e regulares; métricas agregadas sobre as 1.409 instâncias superestimam o desempenho esperado exclusivamente em campo real (especialmente nas classes `1`, `5`, `6`, que têm apenas 4, 11 e 6 instâncias reais respectivamente).
4. **Remoção de variáveis binárias de válvula (`ABER-CKP`, `ESTADO-DHSV`, etc.) e `P-TPT > 50% NaN`:** descarta 819 das 2.228 instâncias (de 2.228 para 1.409) e abre mão de sinais diretos como `ABER-CKP` na Classe 6.
5. **Inconsistências menores no texto original:** (i) na Seção 6.1 (p. 85), o texto menciona "F1-macro de 0,8812 (XGBoost, filtro Gaussiano)", enquanto a Tabela 5.1 e o segundo parágrafo da própria Seção 6.1 reportam **0,9082**; (ii) Tabela 4.5 lista batch size = 256 para CNN-1D (FCN), enquanto Tabela A.3 lista 512.

### Lições Acionáveis por Camada do 3W Well Copilot
- **Camada 1 — `replay` (Streaming 1 Hz):**
  - Reproduzir `ffill(limit=60)` fielmente para emular retenção de SCADA em 1 Hz sem mascarar falhas prolongadas de telemetria.
  - Em replay causal, **substituir** Z-score global da instância por normalização causal (ex.: média/desvio de janela histórica de referência inicial ou estatísticas relativas/derivadas `diff1`, `diff2`), evitando o *look-ahead bias* do TCC.
  - Tratar `P-TPT` ausente (>50% NaN) e sensores congelados (~9,8%) com flags explícitas de qualidade de dado no stream.
- **Camada 2 — `detection` (Motor LightGBM / TreeSHAP / ISA-18.2):**
  - **Validação empírica de GBDT + features tabulares:** árvores com gradient boosting superam Deep Learning bruto em ~20 p.p. de F1-macro no 3W (0,9082 vs 0,7058), reforçando fortemente nossa escolha por **LightGBM** com features estatísticas e derivadas temporais.
  - **Features críticas obrigatórias:** `diff1_std`, `diff2_std` e `max_zscore` em janela de 300 s foram determinantes para separar estados **transientes (`+100`)** de **ativos**; incluí-las no extrator do LightGBM.
  - **Classe 7 (Incrustação no PCK):** GBDT sequencial lida melhor que bagging (0,571 vs 0,009), mas ainda sofre severamente com apenas 0,20% das janelas. Exige calibração cuidadosa de limiar/priorização e eventual agrupamento ou foco em `107` (transiente, F1 = 0,905) no racional ISA-18.2.
  - **Filtragem diferenciada / sem filtro:** para detecção de eventos rápidos (como `102` DHSV transiente), evitar filtro Gaussiano pesado, pois suavização excessiva derruba recall de transientes rápidos; `diff1_std` / `diff2_std` em sinal bruto ou filtro estatístico leve preservam melhor a rampa inicial.
  - **Label noise nos transientes + ISA-18.2:** como os sensores mostram desvio minutos antes do rótulo `10X`, disparos precoces do modelo durante a Classe 0 não devem ser tratados ingenuamente como falsos alarmes — o módulo de persistência/histerese ISA-18.2 e o acompanhamento de tendência resolvem a transição suave até confirmação.
- **Camada 3 — `agent_rag` (Agente RAG de SOPs):**
  - O dicionário de assinaturas físicas validadas por **TreeSHAP** no Capítulo 5 e Apêndice C fornece base direta para prompts e regras de diagnóstico causal do agente:
    - *Hidrato Linha de Produção (`8`/`108`):* queda uniforme de `T-JUS-CKP` e baixa variância de `T-TPT` no transiente; diferencial $\Delta P$ entre `P-TPT` alto (montante) e `P-MON-CKP` baixo (jusante) no ativo.
    - *Hidrato Linha de Serviço (`9`/`109`):* `QGL` em queda e `P-JUS-CKGL` elevado, **sem** impacto primário em `T-TPT`/`P-MON-CKP` — permite ao agente RAG diferenciar instantaneamente obstrução de produção vs. obstrução de gás lift e acionar o SOP correto.
  - Alertar o agente quando sensores de baixa cobertura (`T-PDG` 24,4%, `QGL` 32,4%) estiverem `NaN`, evitando interpretações errôneas.
- **Camada 4 — `ui` (UI de Sala de Controle):**
  - Exibir TreeSHAP agrupado por **sensor físico** (agregando as estatísticas do sensor, como na Fig. 5.5) em vez de apenas nomes técnicos como `T-JUS-CKP_diff2_std`, facilitando leitura imediata pelo operador.
  - Destacar visualmente os 3 regimes na linha do tempo (Normal = verde, Transiente = amarelo, Ativo = vermelho, como na Fig. 2.3) e sinalizar qualidade de telemetria (`NaN` / sensor congelado) nos gráficos de `P-TPT`, `P-PDG`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP` e `QGL`.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: numeração de página do documento difere em +1 da numeração física do PDF a partir da p. 17 devido às páginas pré-textuais; abaixo constam as páginas físicas do PDF e entre parênteses a numeração impressa quando aplicável).*

- **Págs. 1–17 (Pré-textuais):** Capa, folha de rosto, ficha catalográfica, banca, dedicatória, agradecimentos, Resumo (p. 8), Abstract (p. 9), Lista de Figuras (pp. 10–12), Lista de Tabelas (p. 13), Siglas (p. 14), Sumário (pp. 15–17).
- **Capítulo 1 — Introdução (PDF pp. 18–22 / impr. pp. 17–21):** Contexto Indústria 4.0, GARESC pré-sal, objetivos e revisão de relacionados (Rosa 2020, Machado 2024, Benedito 2025).
- **Capítulo 2 — Base de Dados 3W (PDF pp. 23–44 / impr. pp. 22–43):** Esquema submarino (Fig. 2.1, p. 23), Tabelas 2.1–2.4 com as 27 variáveis (pp. 25–26), Tabela 2.5 de distribuição por origem (p. 27), Análise Exploratória (duração Fig. 2.7, NaNs Fig. 2.8–2.9, episódios por poço Tabela 2.6 na p. 36, correlações Fig. 2.10–2.11, Pairplot Fig. 2.12, PCA Fig. 2.13–2.15), Desafios e *label noise* (Seção 2.4, Fig. 2.16, pp. 42–44).
- **Capítulo 3 — Fundamentação Teórica (PDF pp. 45–58 / impr. pp. 44–57):** Árvores/Gini, Bagging/RF/MDI, XGBoost, CNN-1D/BN/GAP/FCN, RNN/LSTM/CNN-LSTM, GroupKFold/Nested CV, Filtro Gaussiano e Filtro Estatístico Adaptativo (Eqs. 3.15–3.16), Métricas.
- **Capítulo 4 — Metodologia (PDF pp. 59–69 / impr. pp. 58–68):** Fluxograma (Fig. 4.1), pré-processamento e 8 sensores (Tabela 4.1, p. 62), 88 features (Tabela 4.2, p. 63), 17 classes (Tabela 4.3, p. 64), Nested CV e hiperparâmetros (Tabelas 4.4–4.5, p. 67), SHAP (Seção 4.6), comparação de filtragem (Tabela 4.6, Fig. 4.2, pp. 68–69).
- **Capítulo 5 — Resultados e Análises (PDF pp. 70–85 / impr. pp. 69–84):**
  - Métricas globais e por classe (Tabelas 5.1–5.2, pp. 70–71) e matrizes de confusão (Figs. 5.1–5.4, pp. 72–75).
  - Análise da Classe 7 e Features Artesanais vs. Deep Learning (pp. 75–76).
  - Comparação de filtragem XGBoost e CNN-LSTM (Tabelas 5.3–5.6, pp. 77–78).
  - Interpretabilidade SHAP & MDI: importância por sensor (Fig. 5.5, p. 79), Top-20 MDI (Fig. 5.6, p. 80), estudos de caso de Hidratos Classes 8/108 e 9/109 (Figs. 5.7–5.10, pp. 81–85).
- **Capítulo 6 — Conclusões (PDF pp. 86–88 / impr. pp. 85–87):** Síntese, contribuições, limitações e trabalhos futuros (Transformers/TimesNet, PELT/BOCPD, Confident Learning).
- **Referências (PDF pp. 89–93 / impr. pp. 88–92).**
- **Apêndices (PDF pp. 94–110 / impr. pp. 93–109):**
  - Apêndice A (pp. 95–96): Espaços de busca e hiperparâmetros finais (Tabelas A.1–A.3).
  - Apêndice B (p. 97): Distribuição exata das 449.397 janelas nas 17 classes (Tabela B.1).
  - Apêndice C (pp. 98–103): Gráficos SHAP (RF vs XGBoost) para todas as 17 classes (Figs. C.1–C.17).
  - Apêndice D (pp. 104–110): Matrizes de confusão completas de todos os modelos e regimes (Figs. D.1–D.7).
- **Pág. 111:** Contracapa / página sem texto extraível.
