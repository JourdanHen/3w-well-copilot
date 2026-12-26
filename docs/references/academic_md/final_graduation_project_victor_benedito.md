---
title: "Desenvolvimento de um sistema ensemble para a detecção e classificação de anomalias em poços de petróleo off-shore"
author: "Victor Hugo Lopes Benedito"
advisor: "Dr. Leandro Vitor Pavão"
year: 2025
institution: "Universidade Estadual de Maringá (UEM) — Centro de Tecnologia, Curso de Graduação em Engenharia Química"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 64
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_victor_benedito.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8, 9]
variables_3w_used: ["P-PDG", "T-TPT", "P-TPT", "T-JUS-CKP", "P-JUS-CKP", "T-MON-CKP", "P-MON-CKP", "ABER-CKGL", "ABER-CKP", "ESTADO-DHSV", "ESTADO-M1", "ESTADO-M2", "ESTADO-PXO", "ESTADO-SDV-GL", "ESTADO-SDV-P", "ESTADO-W1", "ESTADO-W2", "ESTADO-XO", "P-ANULAR", "P-JUS-BS", "P-JUS-CKGL", "P-MON-CKGL", "P-MON-SDV-P", "PT-P", "QBS", "QGL"]
models_evaluated: ["LightGBM (LGBM)", "Logistic Regression (LR)", "Two-Stage Event-Specific Ensemble + Multi-Class LGBM Classifier", "SHAP (TreeSHAP/Explainer)"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Desenvolvimento de um sistema ensemble para a detecção e classificação de anomalias em poços de petróleo off-shore

**Ficha Técnica Resumida**
- **Autor:** Victor Hugo Lopes Benedito (Trabalho de Conclusão de Curso — 2025).
- **Orientador:** Dr. Leandro Vitor Pavão.
- **Instituição:** Universidade Estadual de Maringá (UEM), Curso de Graduação em Engenharia Química.
- **Stack Utilizada:** Python (pacotes oficiais do repositório 3W + `lightgbm==4.5`, `optuna==4.1.0`, `shap==0.46.0`, `random_state=42`).
- **Contribuição Arquitetural:** Sistema supervisionado em **dois estágios**: (1) **7 detectores binários especialistas por evento** (selecionados via Optuna entre LightGBM e Regressão Logística); (2) **1 classificador multiclasse LightGBM** alimentado pelas janelas contínuas máximas de detecção sem oscilação extraídas da saída dos 7 detectores, usando apenas a **primeira metade do registro da anomalia** para classificação precoce.

---

## 1. Problema, Escopo e Contribuição Central

O trabalho propõe uma solução supervisionada escalável e interpretável para **detecção e classificação precoce de anomalias** no dataset **Petrobras 3W versão 2.0.0** (42 poços, 27 variáveis monitoradas), atacando dois gargalos práticos:
1. O forte desbalanceamento entre operação normal e anomalias (anomalias representam **< 2% dos registros**) e entre as próprias classes de eventos.
2. A tendência de modelos únicos multiclasse oscilarem ou confundirem assinaturas de eventos distintos.

Para contornar isso, o autor constrói uma arquitetura hierárquica (*ensemble* de dois estágios):
* **Estágio 1 (7 Modelos Binários Especialistas):** Um detector dedicado para cada evento $N \in \{1, 2, 5, 6, 7, 8, 9\}$ treinado contra a Classe 0 (`Normal`), otimizado via busca Bayesiana (Optuna, 100 iterações) escolhendo escalonador (`MinMax` vs. `Standard`), algoritmo (`LightGBM` vs. `Regressão Logística`) e hiperparâmetros.
* **Estágio 2 (Classificador Multiclasse por Votação Temporal):** Como um detector de evento $A$ frequentemente dispara com oscilações durante um evento $B$, o autor passa cada instância por todos os 7 detectores e extrai o tamanho máximo de janela de reconhecimento contínuo sem oscilação (até a metade da duração da anomalia), alimentando um **LightGBM multiclasse** final.

**Versão do 3W e Instâncias Utilizadas (Tabelas 3 e 4, p. 17 e 35):**
* Base **3W v2.0.0** (disponibilizada em julho/2024).
* **Exclusões explícitas:**
  - **Instâncias `DRAWN` (desenhadas à mão):** **Descartadas** (10 do evento 1 e 10 do evento 7).
  - **Eventos 3 (Intermitência Severa) e 4 (Instabilidade de Vazão):** **Excluídos** porque o autor descartou instâncias sem observações em estado transiente (`+100`), alegando ausência de transientes nesses eventos (nota: na Tabela 3 do 3W v2.0.0 constavam 106 instâncias para o evento 3 e 343 para o evento 4).
  - **Evento 5 (Perda Rápida de Produtividade):** Na Tabela 3 constam 450 instâncias (11 reais + 439 simuladas), porém na Tabela 4 (pós-filtro) restam **106 instâncias** (74 treino / 32 teste).
* **Combinação Final Utilizada (Tabela 4):** Mistura instâncias **reais (`WELL`) e simuladas (`OLGA`)**, totalizando: Classe 0 (594), Evento 1 (118), Evento 2 (38), Evento 5 (106), Evento 6 (221), Evento 7 (36), Evento 8 (95) e Evento 9 (207).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

O trabalho analisa a física dos 7 eventos selecionados e valida via **SHAP** e curvas temporais quais sensores governam cada detector:

* **Evento 1 — Aumento Repentino de BSW (Tempo médio de transiente: 682,44 min):**
  - Água e sedimentos extras aumentam massa específica e volume do escoamento bifásico/trifásico, elevando perdas por atrito/carga hidrostática e podendo causar depósitos na linha.
  - **SHAP (Fig. 26–29):** Destaque para `ESTADO-SDV-P` (poucos registros na anomalia, inconclusivo) e **`P-PDG`**, cujo aumento se correlaciona fisicamente com a elevação de carga hidrostática/entupimento na coluna.
* **Evento 2 — Fechamento Irregular de DHSV (Tempo médio de transiente: 64,33 min):**
  - Válvula *fail-safe closed* fecha inadvertidamente por falha de atuador/comunicação.
  - **SHAP (Fig. 30–33):** Alta relevância para `T-TPT`, `log_T-TPT` e `ESTADO-M1` (com ressalva de baixa amostragem em `ESTADO-M1`). Observa-se queda de `T-TPT` durante a interrupção de fluxo quente.
* **Evento 5 — Perda Rápida de Produtividade (Tempo médio de transiente: 89,75 min):**
  - Perda de energia do reservatório/surgência até interromper o escoamento à superfície.
  - **SHAP (Fig. 34–37):** Dominado por **`T-JUS-CKP`**, `log_T-JUS-CKP` e `log_P-MON-CKP`. Explicação física proposta: com a queda de pressão na linha, a passagem pelo *choke* de produção (`CKP`) acentua o **efeito Joule-Thomson**, reduzindo a temperatura a jusante (`T-JUS-CKP`).
* **Evento 6 — Restrição Rápida em CKP (Tempo médio de transiente: 117,5 min):**
  - Fechamento ou restrição abrupta na válvula `CKP` na superfície.
  - **SHAP (Fig. 38–41):** Dominado por **`log_P-MON-CKP`** e **`P-MON-CKP`** (aumento abrupto de pressão a montante da *choke*, padrão ausente na operação normal).
* **Evento 7 — Incrustação em CKP (Tempo médio de transiente: 3.088,23 min ≈ 51,5 h):**
  - Depósitos inorgânicos lentos restringindo a *choke*; dinâmica extremamente lenta (SHAP omitido pelo autor por necessidade de melhor engenharia de atributos).
* **Evento 8 — Hidratos na Linha de Produção (Tempo médio de transiente: 893,57 min):**
  - Formação de cristais água+gás em alta pressão e baixa temperatura (SHAP omitido pelo autor devido à oscilação elevada).
* **Evento 9 — Hidratos na Linha de Serviço (Tempo médio de transiente: 238,92 min):**
  - **SHAP (Fig. 42–45):** Dominado por **`P-PDG`**, **`QGL`**, **`P-JUS-CKGL`** e suas versões logarítmicas. Aumento de pressão atribuído à obstrução por cristais ou resposta de controle, e queda em `QGL` como possível ação operacional de mitigação.

**Tratamento de Transiente (`+100`) vs. Estacionário:**
* Os tempos médios de transiente (Tabela 6) variam de **64,33 min** (Evento 2) a **3.088,23 min** (Evento 7).
* Na etapa de extração de dados para o classificador (Seção 3.4 e 4.3), o treinamento utiliza **desde o início da instância até apenas a metade do registro da anomalia (transiente + metade da anomalia)**, visando forçar classificação precoce antes da consolidação total da falha.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Split Treino/Teste e Prevenção de *Data Leakage*
* **Divisão por Arquivo/Instância:** As instâncias foram divididas aleatoriamente na proporção **70% treino / 30% teste** *antes* do pré-processamento estatístico (Tabela 4).
* **Limpeza Instância por Instância:** O tratamento de ruídos e `NaN` foi executado **instância por instância** (evitando vazamento de estatísticas globais entre arquivos de treino e teste).
* **Validação Cruzada Interna:** **Stratified 5-Fold Cross-Validation** sobre os dados de treino durante a otimização Bayesiana.

### 3.2 Limpeza de `NaN`, Ruídos Físicos e Rótulos Ausentes (Tabela 5, p. 36)
A Tabela 5 quantifica o volume massivo de dados problemáticos no 3W v2.0.0 (centenas de milhões de células `NaN` e milhões de ruídos físicos):

| Evento | Contagem de Ruídos Físicos | Contagem de `NaN` | Não-Rotulados (`NaN` na classe) |
| :--- | :---: | :---: | :---: |
| 0 — Normal | 2.365.222 | 203.091.772 | 2.138.400 |
| 1 — BSW | 176.916 | 185.520.026 | 14.400 |
| 2 — DHSV | 0 | 15.796.915 | 79.200 |
| 5 — Perda Prod. | 0 | 261.187.181 | 39.600 |
| 6 — Restrição CKP | 0 | 123.481.257 | 21.600 |
| 7 — Incrustação CKP | 651.311 | 113.972.498 | 129.600 |
| 8 — Hidratos Prod. | 1.760.248 | 96.072.564 | 50.400 |
| 9 — Hidratos Serv. | 274.148 | 172.509.344 | 205.200 |

**Regras de Sanitização Aplicadas:**
1. **Descarte de Colunas Mortas por Evento:** Colunas que não possuem *nenhum* registro válido nas instâncias da anomalia $N$ são descartadas tanto na anomalia $N$ quanto na operação normal (`0`) para aquele detector específico.
2. **Outliers Físicos (Ruídos):** Temperaturas $< -273\,^\circ\text{C}$, pressões $< 0$ e vazões $< 0$ são tratadas como falhas de leitura/ruído e **substituídas pela média** da instância.
3. **`NaN` em Variáveis Binárias (`ESTADO-*`):** Substituídos por **`0`** (abordagem conservadora).
4. **`NaN` em Variáveis Contínuas:** Substituídos pela **mediana** da instância (para robustez a extremos).
5. **Registros sem rótulo (`class = NaN`):** Descartados.

### 3.3 Normalização e Desbalanceamento
* **Escalonadores testados pelo Optuna:** `StandardScaler` vs. `MinMaxScaler`. Vencedores: `StandardScaler` para Eventos 1, 6, 7, 8, 9 e para o classificador final; `MinMaxScaler` para Eventos 2 e 5.
* **Balanceamento por Peso de Classe:**
  $$\text{Peso}(c) = \frac{N_{\text{total}}}{N_{\text{classes}} \cdot N_c}$$
  (com ajuste fino via Optuna nas Tabelas 10 e 11; ex.: no Evento 2, Peso classe 0 = 0,523 e Peso classe 1 = 11,29). No classificador multiclasse final, **não** foi usado peso de balanceamento.

### 3.4 Janelamento e *Shift*
* **Diferenciação (*Differencing*) de 3 minutos:** $Y'_t = Y_t - Y_{t - 180\text{s}}$ (passo/shift de 3 minutos escolhido com base nos tempos médios de transiente da Tabela 6, onde o menor transiente médio é 64,33 min).
* **Extração para o Estágio 2 (Seção 3.4 e 4.3):** Soma intermitente e **tamanho máximo de janela contínua de detecção de anomalia sem oscilação** produzida por cada um dos 7 modelos binários ao longo da primeira metade do registro de anomalia.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Features Geradas
1. **Variáveis brutas limpas** (subconjunto válido por evento dentre as 27 variáveis do 3W v2.0.0).
2. **Diferenciação temporal (*Differencing*):** $Y'_t = Y_t - Y_{t-1}$ com *shift* de **3 minutos**.
3. **Transformação Logarítmica (`log_*`):** Aplicada para estabilizar variância e reduzir assimetria (exigindo deslocamento positivo quando há valores nulos/negativos pré-filtro).
4. **Features Estatísticas Agregadas (Seção 2.3.2.3):** Média ($\mu_X$) e desvio padrão ($\sigma_X$) calculados sobre a **soma das pressões e soma das temperaturas**.

### 4.2 Hiperparâmetros Otimizados (Optuna — 100 iterações, `random_state=42`)

#### Modelos de Detecção Binária (Tabelas 7, 10 e 11)
| Evento | Modelo / Escalador | Hiperparâmetros Principais |
| :---: | :--- | :--- |
| **1 (BSW)** | `LightGBM` (`gbdt`) / `Standard` | `num_leaves=25`, `max_depth=10`, `lr=0.00217`, `n_estimators=62`, `colsample=1`, `L1=0.04471`, `L2=2.23285`, `w0=0.859`, `w1=1.1956` |
| **2 (DHSV)** | `Regressão Logística` / `MinMax` | `C=1.076`, `solver=liblinear`, `max_iter=133`, `penalty=L2`, `w0=0.523`, `w1=11.29` |
| **5 (Produtiv.)** | `Regressão Logística` / `MinMax` | `C=453.96`, `solver=liblinear`, `max_iter=186`, `penalty=L2`, `w0=1.143`, `w1=0.888` |
| **6 (Restr. CKP)** | `Regressão Logística` / `Standard` | `C=0.0086`, `solver=liblinear`, `max_iter=156`, `penalty=L2`, `w0=0.764`, `w1=1.444` |
| **7 (Incrust. CKP)** | `LightGBM` (`gbdt`) / `Standard` | `num_leaves=95`, `max_depth=17`, `lr=1.393`, `n_estimators=100`, `colsample=0.92`, `L1=3.924`, `L2=0.206`, `w0=0.782`, `w1=1.3843` *(Atenção: `lr=1.393` extremamente alto!)* |
| **8 (Hidratos Prod.)** | `LightGBM` (`gbdt`) / `Standard` | `num_leaves=45`, `max_depth=6`, `lr=0.00097`, `n_estimators=100`, `colsample=1`, `L1=0.00035`, `L2=2.0937`, `w0=0.758`, `w1=1.468` |
| **9 (Hidratos Serv.)** | `LightGBM` (`gbdt`) / `Standard` | `num_leaves=56`, `max_depth=18`, `lr=0.0418`, `n_estimators=100`, `colsample=1`, `L1=9.8258`, `L2=0.800`, `w0=0.721`, `w1=1.630` |

#### Modelo Classificador Multiclasse Final (Tabela 12)
* **Algoritmo:** `LightGBM` (`gbdt`) + `StandardScaler`, otimizado para `Multi-Logloss`.
* **Hiperparâmetros:** `num_leaves=178`, `max_depth=22`, `learning_rate=0.01222`, `min_child_samples=63`, `subsample=0.6509`, `colsample_bytree=0.8193`, `n_estimators=949`, `feature_fraction=1`, `L1=2.60187`, `L2=0.03128`.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Desempenho dos 7 Detectores Binários Especialistas (Tabela 7, p. 42)
| Evento | Escalador | Modelo | Média F1 | Média Recall | Média Precisão | Acurácia |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1 — BSW** | Standard | LightGBM | 0.987 | 0.99 | 0.99 | 0.99 |
| **2 — DHSV** | MinMax | Reg. Logística | 0.980 | 0.98 | 0.98 | 1.00 |
| **5 — Perda Produtividade** | MinMax | Reg. Logística | **0.990** | **0.99** | **0.99** | **0.99** |
| **6 — Restrição CKP** | Standard | Reg. Logística | **0.990** | **0.99** | **0.99** | **0.99** |
| **7 — Incrustação CKP** | Standard | LightGBM | 0.940 | 0.95 | 0.94 | 0.94 |
| **8 — Hidratos Produção** | Standard | LightGBM | 0.943 | 0.96 | 0.95 | 0.96 |
| **9 — Hidratos Serviço** | Standard | LightGBM | 0.980 | 0.98 | 0.98 | 0.98 |

### 5.2 Estabilidade Operacional e Oscilação de Alarmes (Tabela 8, p. 47)
| Modelo | % Testes com Oscilações | Testes c/ FP > 30 min | Testes c/ FN > 30 min | Maior Duração de FP (min) | Maior Duração de FN (min) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1.65% (11) | 2 | 1 | 325 | 133 |
| **2** | 1.65% (11) | 2 | 2 | 54 | 54 |
| **5** | 6.45% (43) | 2 | 2 | 125 | 104 |
| **6** | 9.15% (61) | 1 | 0 | 70 | 20 |
| **7** | **12.74% (85)** | 8 | 1 | **417** | 121 |
| **8** | 2.55% (17) | 1 | 1 | 348 | 89 |
| **9** | 3.15% (21) | **10** | **3** | 100 | **380** |

*(Observação: No Modelo 5 [104 min vs. 89,75 min] e Modelo 9 [380 min vs. 238,92 min], o pior falso negativo excedeu o tempo médio de transiente, indicando casos ocasionais de subajuste.)*

### 5.3 Desempenho do Classificador Multiclasse Final (Tabela 9, p. 58)
* **Modelo / Escalador:** `LightGBM` / `StandardScaler`
* **Multi-Logloss:** `0.979`
* **Média Precisão:** `0.96`
* **Média F1-Score:** `0.98`
* **Média Recall:** `0.97`

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Para a Camada `replay` (Streaming 1 Hz)
* **Sanitização física obrigatória no replay:** O 3W v2.0.0 contém milhões de valores fisicamente impossíveis ($T < -273\,^\circ\text{C}$, $P < 0$, $Q < 0$) e centenas de milhões de `NaN`s (Tabela 5). Se o módulo de replay enviar esses valores crus ao detector ou ao gráfico, quebrará escalonadores e causará falsos alarmes.
* **Cuidado com imputação por média/mediana da instância completa:** O TCC imputa `NaN` usando a mediana *da instância inteira* e substitui ruídos pela média *da instância inteira* — o que **não é causal para tempo real (streaming 1 Hz)**, pois depende de pontos futuros da mesma instância! No nosso pipeline causal, devemos usar *forward-fill* limitado + mediana/estatística estritamente causal da janela passada (ou imputação nativa do LightGBM para `NaN`).

### Para a Camada `detection` (LightGBM / TreeSHAP / ISA-18.2)
* **Armadilha de *Data Leakage* em arquivos do mesmo poço:** O split 70/30 foi aleatório por instância (não *group split* por poço), e misturou instâncias `REAL` e `SIMULATED` no mesmo treino/teste. Para o 3W Well Copilot evitar otimismo artificial, **devemos validar com *GroupKFold* por `well_id` e reportar métricas separadas para `WELL` real vs. `SIMULATED`**.
* **Armadilha de imputação de `NaN` em `ESTADO-*` por `0`:** Substituir `NaN` de válvulas por `0` (fechada) pode confundir o modelo! O próprio autor notou no SHAP do Evento 1 (`ESTADO-SDV-P`) e do Evento 2 (`ESTADO-M1`) que a escassez de registros reais válidos dessas variáveis distorce a atribuição causal. Além disso, o LightGBM lida nativamente com `NaN` sem forçar `0`.
* **Armadilha do SHAP em dados escalados (p. 48–49):** O autor relata que passar features escaladas ou com baixa cobertura para o SHAP gerou inversão aparente de sinal no `P-PDG` do Evento 1 em comparação com a série temporal bruta. **Lição direta:** no TreeSHAP do nosso copiloto, calcular e exibir valores originais das variáveis em unidades físicas (bar/Pa, °C, m³/h) no `feature_value` do tooltip para não confundir o operador!
* **Métricas de oscilação de alarme (Tabela 8):** Medir **% de testes com oscilações** e **duração máxima de FP/FN em minutos** é ouro para o nosso módulo **ISA-18.2 (histerese / deadband / on-off delay)**. Eventos lentos (7, 8, 9) têm oscilações de até 12,74% ponto a ponto — um filtro de persistência (debounce) no motor ISA-18.2 elimina essas oscilações curtas.
* **Regressão Logística brilhou nos eventos abruptos (2, 5, 6):** Eventos rápidos e de assinatura monotônica clara (DHSV, Perda de Produtividade, Restrição em CKP) atingiram F1 = 0,98–0,99 com modelos lineares simples + `differencing` de 3 min. Já eventos multivariados/lentos (1, 7, 8, 9) exigiram LightGBM.
* **Anomalia de hiperparâmetro no Evento 7:** `learning_rate = 1.393` na Tabela 10 sugere busca descalibrada do Optuna para incrustação em CKP (justificando por que o Evento 7 teve a maior taxa de oscilação: 12,74%).

### Para a Camada `agent_rag` e `ui`
* **Explicabilidade física no RAG + UI:** Os achados SHAP por evento dão excelentes *prompts* de verificação física para os SOPs do RAG:
  - Evento 2 (DHSV): checar `T-TPT` e status de válvulas;
  - Evento 5 (Perda de Produtividade): checar queda térmica `T-JUS-CKP` (Joule-Thomson) e `P-MON-CKP`;
  - Evento 6 (Restrição CKP): checar salto abrupto de `P-MON-CKP`;
  - Evento 9 (Hidratos Linha de Serviço): checar `P-PDG`, `QGL` e `P-JUS-CKGL`.
* **Classificação precoce na metade do evento:** A estratégia de treinar o classificador usando até metade do registro da anomalia valida a meta de emitir diagnóstico acionável durante o regime transiente (`+100`).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*Nota: A numeração impressa começa na p. 10 (p. 11 do PDF, offset de +1 a partir da Introdução).*

- **Páginas 1–10:** Pré-textuais (Capa, Folha de Rosto, Agradecimentos, Resumo/Abstract, Listas de Figuras/Tabelas, Sumário).
- **Páginas 11–14:** **Capítulo 1 — Introdução** (Contextualização, Ciência de Dados, ML, Iniciativa 3W, Objetivos e Justificativa).
- **Páginas 14–34:** **Capítulo 2 — Fundamentação Teórica** (Poços offshore e ANM Fig. 2–3 p. 14–16; 3W v1.0 vs. v2.0.0 Tab. 1–3 e Fig. 4 p. 15–18; Descrição dos eventos p. 18–20; Regressão Logística e LightGBM p. 22–24; Engenharia de Features: *differencing*, log, média/DP, SHAP p. 25–30; Validação cruzada estratificada e Grid/Bayesian Search p. 30–33).
- **Páginas 34–40:** **Capítulo 3 — Metodologia** (Arquitetura de 2 estágios Fig. 16–17 p. 34; Split 70/30 Tab. 4 p. 35; Contagem de ruídos/`NaN` Tab. 5 p. 36; Regras de limpeza e extração de features p. 36–40).
- **Páginas 41–61:** **Capítulo 4 — Resultados** (Desbalanceamento Fig. 18 e tempo médio de transiente Tab. 6 p. 41–42; Resultados dos 7 detectores Tab. 7 e matrizes de confusão Fig. 19 p. 42–43; Curvas de oscilação Fig. 20–25 e Tab. 8 p. 44–47; Análise SHAP e séries temporais Modelos 1, 2, 5, 6, 9 Fig. 26–45 p. 48–57; Classificador Multiclasse Tab. 9 e Fig. 46 p. 58; Hiperparâmetros completos Tab. 10–12 p. 59–60).
- **Páginas 61–62:** **Capítulo 5 — Conclusão**.
- **Páginas 63–64:** **Capítulo 6 — Referências**.
