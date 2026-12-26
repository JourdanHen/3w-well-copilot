---
title: "Sensores Virtuais Baseados em Aprendizado de Máquina para Poços de Petróleo"
author: "Arthur Victor dos Santos Alves"
advisor: "Prof. Dr. Adriano Todorovic Fabro"
year: 2023
institution: "Universidade de Brasília (UnB) — Departamento de Engenharia Mecânica"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 106
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_arthur_alves.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["Random Forest", "XGBoost", "Isolation Forest", "Local Outlier Factor (LOF)", "Elliptic Envelope", "One-Class SVM (LINEAR, RBF, POLY, SIGMOID)", "LSTM"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Sensores Virtuais Baseados em Aprendizado de Máquina para Poços de Petróleo

**Ficha Técnica Resumida**
- **Autor:** Arthur Victor dos Santos Alves
- **Orientador:** Prof. Dr. Adriano Todorovic Fabro (ENM/UnB)
- **Banca:** Prof. Dr. Adriano Todorovic Fabro, Prof. Dr. Alberto Carlos Guimarães Castro Diniz, Prof. Dr. Marcela Rodrigues Machado
- **Data da Defesa:** 16 de fevereiro de 2023
- **Tipo:** Projeto de Graduação em Engenharia Mecânica (UnB)
- **Código-fonte associado:** `<https://github.com/ArthurAlves7/PG_ArthurAlves>` (referenciado no Apêndice)
- **Observação de paginação:** O arquivo PDF possui 106 páginas físicas (páginas pré-textuais i–xii + texto principal 1–90).

---

## 1. Problema, Escopo e Contribuição Central

O trabalho propõe o desenvolvimento de **sensores virtuais** no contexto de um **Gêmeo Digital** (*Digital Twin*, na categoria de *instância* conectada continuamente ao ativo físico) voltados ao acompanhamento da produção e garantia do escoamento em poços produtores *offshore* de petróleo e gás com elevação natural (surgentes) e eventual operação por *Gas Lift*.

A contribuição central divide-se em duas frentes complementares:
1. **Abordagem de Classificação/Detecção (Sensor Virtual de Detecção):** Reprodução do *benchmark* de Vargas (2019) e adaptação da abordagem de Júnior (2022) sobre o **Petrobras 3W Dataset** (versão original de Vargas et al., 2019, com **classes 0 a 8**), avaliando algoritmos não supervisionados (*Local Outlier Factor*, *Isolation Forest*, *Elliptic Envelope*, *One-Class SVM* com 4 *kernels*) e supervisionados (*Random Forest* e *XGBoost*), além de otimização por tamanhos de janela específicos por evento e seleção de atributos por importância relativa.
2. **Abordagem de Previsão e Mesclagem (Sensor Virtual de Prognóstico):** Uso de redes **LSTM** (*Long Short-Term Memory*) para prever a próxima janela de $180\text{ s}$ de cada variável de processo e acoplamento (*mesclagem*) dessa saída prevista ao classificador treinado, formando um sensor virtual capaz de antecipar anomalias na janela futura.

### Versão do 3W Dataset e Composição das Instâncias
O trabalho utiliza a versão clássica do **3W Dataset** (Vargas et al., 2019), amostrada a **$1\text{ Hz}$**, cobrindo operação normal (classe `0`) e 8 tipos de eventos indesejados (`1` a `8`), oriundos de três fontes:
- **Reais (`WELL`):** Dados históricos de poços da Petrobras sem pré-processamento prévio (sujeitos a variáveis ausentes, congeladas e observações sem rótulo).
- **Simuladas (`SIMULATED`):** Geradas no simulador dinâmico multifásico **OLGA**.
- **Desenhadas (`DRAWN`):** Criadas por especialistas via ferramenta gráfica e processamento de imagem para mitigar o desbalanceamento de eventos raros.

| Evento | # Instâncias reais | # Instâncias desenhadas | # Instâncias simuladas | Total |
| :--- | :---: | :---: | :---: | :---: |
| `0` (Normal) | 597 | 0 | 0 | 597 |
| `1` (Aumento Abrupto de BSW) | 5 | 10 | 114 | 129 |
| `2` (Fechamento Espúrio da DHSV) | 22 | 0 | 16 | 38 |
| `3` (Intermitência Severa) | 32 | 0 | 74 | 106 |
| `4` (Instabilidade no Fluxo) | 344 | 0 | 0 | 344 |
| `5` (Perda Rápida de Produtividade) | 12 | 0 | 439 | 451 |
| `6` (Restrição Rápida em CKP) | 6 | 0 | 215 | 221 |
| `7` (Incrustação em CKP) | 4 | 10 | 0 | 14 |
| `8` (Hidrato em Linha de Produção) | 3 | 0 | 81 | 84 |
| **Total (impresso na Tab. 2.1)** | **1025** | **20** | **939** | **1934** *(soma das linhas = 1984)* |

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

O poço produtor *offshore* conecta o reservatório (meio poroso) à plataforma através de quatro estágios: **Recuperação** (meio poroso), **Elevação** (escoamento vertical na coluna de produção, natural ou artificial via *Gas Lift*), **Coleta** (escoamento no leito marinho até a plataforma) e **Exportação**. O 3W foca nas três primeiras etapas.

### Variáveis de Processo e Confiabilidade dos Sensores
As séries temporais multivariadas (STMs) contêm 8 variáveis de processo (unidades: $\text{Pa}$, $^\circ\text{C}$ e $\text{sm}^3/\text{s}$):
1. `P-PDG` (*Permanent Downhole Gauge*): Pressão próxima ao reservatório. Ambiente hostil com alta taxa de falha; substituição cara/arriscada (exige troca da coluna).
2. `P-TPT` (*Temperature/Pressure Transducer*): Pressão interna à Árvore de Natal Molhada (ANM); boa confiabilidade.
3. `T-TPT`: Temperatura interna à ANM; boa confiabilidade.
4. `P-MON-CKP`: Pressão a montante da válvula *choke* de produção; boa confiabilidade quando presente.
5. `T-JUS-CKP`: Temperatura a jusante da *choke* de produção; pode receber mistura de múltiplos poços, mas é relevante por geralmente inexistir sensor de temperatura a montante da *choke*.
6. `P-JUS-CKGL`: Pressão a jusante da válvula *choke* de *Gas Lift* (linha de serviço).
7. `T-JUS-CKGL`: Temperatura a jusante da *choke* de *Gas Lift*. **Apresenta $100\%$ de valores ausentes** em todas as instâncias analisadas, sendo descartada.
8. `QGL`: Vazão de *Gas Lift*. Embora associada à elevação artificial, está presente no dataset pois poços surgentes podem alternar com *Gas Lift* sem registro histórico explícito.

### Regime Transiente (`10x`) vs. Estacionário (`x`) e Problemas de Sensores
A rotulagem por observação distingue:
- `0`: Período normal.
- `10x` ($x \in \{1..8\}$): **Período transiente** — as consequências do evento já estão ocorrendo antes da estabilização; tratado como janela pré-anomalia para viabilizar detecção/prognóstico online.
- `x` ($x \in \{1..8\}$): **Período estável de anomalia**.

| Evento | % Normal | % Estável de anomalia | % Transiente (`10x`) | % Sem rótulo | # Observações |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | 100,0 | 0,0 | 0,0 | 0,0 | 9.956.791 |
| `1` | 8,94 | 32,33 | 58,72 | 0,01 | 8.988.607 |
| `2` | 17,8 | 58,47 | 23,57 | 0,17 | 619.464 |
| `3` | 0,0 | 100,0 | 0,0 | 0,0 | 4.834.079 |
| `4` | 0,0 | 100,0 | 0,0 | 0,0 | 2.462.076 |
| `5` | 1,9 | 79,78 | 18,31 | 0,01 | 13.224.267 |
| `6` | 7,19 | 66,2 | 26,6 | 0,01 | 5.859.002 |
| `7` | 10,41 | 4,04 | 85,53 | 0,02 | 2.690.918 |
| `8` | 6,78 | 26,6 | 66,6 | 0,02 | 2.278.011 |

**Nota física sobre os eventos:**
- **Evento 1 (Aumento abrupto de BSW):** Elevação brusca da fração de água produzida; gera aumento de temperatura nos equipamentos, aumento de pressão em pontos profundos e queda de pressão próximo à superfície.
- **Evento 2 (Fechamento espúrio de DHSV):** Fechamento indevido da válvula de segurança subsuperficial (mantida aberta hidraulicamente).
- **Evento 3 (Intermitência severa):** Escoamento bifásico/trifásico com bolhas de gás alternadas por golfadas de líquido, com **periodicidade bem definida** e alta intensidade perceptível em todos os sensores.
- **Evento 4 (Instabilidade no fluxo):** Oscilações de amplitude relevantes **sem periodicidade definida**; frequentemente antecede a intermitência severa.
- **Evento 5 (Perda rápida de produtividade):** Mudança na pressão estática/viscosidade tornando a energia do reservatório insuficiente para vencer forças gravitacionais/atrito, podendo cessar a surgência.
- **Evento 6 (Restrição rápida em CKP):** Restrição operacional acima de referência por período restrito na *choke* de produção.
- **Evento 7 (Incrustação em CKP):** Deposição de inorgânicos obstruindo gradualmente a *choke* de produção.
- **Evento 8 (Hidrato em linha de produção):** Formação de cristais (água + gás natural + baixa temperatura + alta pressão) obstruindo o escoamento.

**Falhas de qualidade no 3W:** Além de `T-JUS-CKGL` ($100\%$ ausente), o dataset apresenta alta incidência de variáveis congeladas (ex.: `P-PDG` congelada em $82{,}57\%$ das instâncias do evento 1 segundo leitura da matriz de calor da Fig. 2.16) e `QGL` com número insuficiente de séries válidas para modelagem LSTM.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

O trabalho evoluiu por quatro estágios metodológicos:

### Estágio 1 — Reprodução de Vargas (2019) e Júnior (2022) (por instância)
- Uso exclusivo de instâncias reais com evento que possuíssem período normal e outro período, com mínimo de $1200$ observações no período normal.
- Janela deslizante de **$180\text{ observações}$ ($180\text{ s}$)**, máximo de 15 amostras por período.
- Filtros por variável: máximo de $10\%$ de valores ausentes e desvio padrão mínimo de $0{,}01$.
- *Split*: primeiros $60\%$ das amostras normais para treino; $40\%$ restantes + amostras de períodos transiente (`10x`) e estável (`x`) para teste.
- Padronização Z-score calculada com $\mu$ e $\sigma$ do treino e aplicada ao teste:
  $$z = \frac{x - \mu}{\sigma}$$

### Estágio 2 — Adaptação Global (agrupamento de instâncias)
- Inclusão das instâncias reais normais (`0`) nos conjuntos de treino e teste; remoção de `T-JUS-CKGL` ($100\%$ `NaN`) e descarte de observações sem rótulo.
- Extração de janelas de $180\text{ s}$ sem limite máximo de amostras e sem exigência mínima de $1200$ pontos normais.
- **Não supervisionados:** Treino apenas com amostras normais (reais); $20\%$ amostrados para compor o teste juntamente com períodos transientes e estáveis de eventos reais. Criação de 8 *datasets* por evento para avaliação isolada.
- **Supervisionados:** Dataset único unindo todas as amostras normais e anômalas ($70\%$ treino / $30\%$ teste).
- **Validação externa:** Instâncias **desenhadas** (e, na etapa seguinte, **simuladas**) padronizadas usando os parâmetros $\mu, \sigma$ dos dados de treino.
- Pós-normalização: remoção residual de amostras com erro numérico remanescente.

### Estágio 3 — Otimização de Janelas e Balanceamento via Programação Linear
- Para tornar as comparações justas entre janelas diferentes, fixou-se a proporção padrão via otimização linear: **$80\%$ treino / $20\%$ teste**, mantendo **$90\%$ dados sem anomalia e $10\%$ dados com anomalia**.
- Testaram-se janelas baseadas nas referências operacionais da Petrobras (Fig. 2.5 de Vargas, 2019) versus a janela padrão de $180\text{ s}$:
  - Evento 1: $7200, 3600, 1800, 900, 600, 180\text{ s}$
  - Evento 2: $1200, 900, 600, 300, 180\text{ s}$
  - Evento 3: $16200, 14400, 10800, 7200, 3600, 180\text{ s}$
  - Evento 4: $900, 720, 600, 420, 300, 180\text{ s}$
  - Evento 5: $16200, 10800, 7200, 3600, 1800, 180\text{ s}$
  - Evento 6: $900, 720, 600, 420, 300, 180\text{ s}$
  - Evento 7: $16200, 14400, 7200, 3600, 180\text{ s}$
  - Evento 8: $7200, 3600, 1800, 900, 180\text{ s}$

### Estágio 4 — Previsão (LSTM) e Mesclagem
- Seleção de instâncias reais por variável com **zero valores faltantes** e **desvio padrão $> 0{,}01$**. Como `QGL` não teve instâncias suficientes, foi excluída da etapa de previsão.
- Estratégia *window-to-window*: uma janela atual de $180\text{ s}$ serve de entrada para prever os próximos $180\text{ s}$ de cada sensor individualmente (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`).
- Devido a custo computacional, o treino utilizou amostragem de $40$ instâncias normais (cenário 1) ou $40$ normais + até $5$ anômalas por evento (cenário 2). No treinamento conjunto de `P-PDG`, o **evento 8 foi removido** por impedir a convergência da rede.
- **Risco de data leakage observado:** A divisão aleatória de janelas deslizantes sobrepostas no Estágio 2 ($70/30$ ou $80/20$ no nível de janela, e não por poço/instância) contribui para os F1 próximos de $0{,}99$ no teste real em contraste com a queda ao validar em instâncias desenhadas/simuladas inéditas (ex.: Tab. 5.13 vs. Tab. 5.14).

---

## 4. Engenharia de Atributos (Features) e Modelos

### Extração de Atributos (`tsfresh`)
Para cada janela deslizante e para cada variável de processo mantida, foram extraídas **7 estatísticas** via biblioteca Python `tsfresh`:
- `median` (mediana)
- `mean` (média)
- `standard_deviation` (desvio padrão)
- `variance` (variância)
- `root_mean_square` (RMS)
- `maximum` (máximo)
- `minimum` (mínimo)

Após remoção de `T-JUS-CKGL` e ajuste pós-normalização, restaram **41 variáveis** de entrada nos experimentos de seleção de atributos (Seção 5.3.2).

### Seleção de Atributos (Importância Relativa)
Usou-se a importância de Gini/árvore dos modelos genéricos (*Random Forest* e *XGBoost*):
- **Principais variáveis na Random Forest:** `T-TPT__maximum` (~$12\%$), além de variáveis de `T-TPT`, `T-JUS-CKP` e `P-TPT` no Top 10 (Fig. 5.1). Variáveis com importância zero na RF: `T-JUS-CKP__variance`, `T-JUS-CKP__standard_deviation` e todas as 6 estatísticas de `P-PDG` (`mean`, `minimum`, `maximum`, `root_mean_square`, `variance`, `standard_deviation`, refletindo o alto congelamento desse sensor).
- **Principais variáveis no XGBoost:** `T-JUS-CKP__median` (~$18\%$, Fig. 5.2).
- **Critérios avaliados:** importância $> 0\%$, importância $> 1\%$, Top 10, Top 15, Top 20 e Top 25.
  - **Melhor para LOF (não supervisionado):** **Top 20 variáveis**.
  - **Melhor para Random Forest (supervisionado):** **Importância $> 1\%$** (remove 10 variáveis, restando **31 atributos**).

### Modelos, Hiperparâmetros e Arquiteturas
- **Não supervisionados (`scikit-learn`):**
  - *Isolation Forest*
  - *Elliptic Envelope*
  - *Local Outlier Factor (LOF)* com `novelty=True`
  - *One-Class SVM* com *kernels* `LINEAR`, `RBF`, `POLY` e `SIGMOID`
- **Supervisionados (`scikit-learn` / `xgboost`):**
  - *Random Forest* (sem ajuste e com ajuste de `max_depth`)
  - *XGBoost* (sem ajuste e com ajuste de `max_depth`)
  - Comparação entre **modelos customizados** (1 modelo binário por evento) e **modelo genérico** (1 modelo para todos os eventos com janela de $180\text{ s}$).
- **Previsão de Séries Temporais (LSTM univariada por sensor):**
  - Arquitetura: 1 camada `LSTM(64)` $\rightarrow$ 2 camadas densas `Dense(32, activation='relu')` $\rightarrow$ saída da janela seguinte ($180$ passos).
  - Perda: `MSE` (Eq. 3.2); Otimizador: `Adam`; Épocas: `20`; `batch_size`: `500`.
- **Sensor Virtual Completo de Prognóstico (Fig. 5.10):**
  1. Normalização Z-score da janela de entrada de cada um dos 6 sensores (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`).
  2. Previsão dos próximos $180\text{ s}$ por sensor via LSTM.
  3. Reversão da normalização das séries previstas.
  4. Extração das features (`tsfresh`) sobre os $180\text{ s}$ previstos.
  5. Normalização das features e seleção de variáveis.
  6. Classificação binária (normal vs. anomalia) na janela futura.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

As métricas adotadas seguem as equações padrão:
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
Na regressão/previsão LSTM foram usados MAE, MSE, RMSE e **erro percentual absoluto** por janela previsto vs. real (avaliando o % de janelas abaixo de limiares de erro de $5\%, 10\%, 15\%, 20\%, 25\%$).

### 5.1 Reprodução (Estágio 1 — Vargas 2019 / Júnior 2022) e Adaptação Global Não Supervisionada (Estágio 2)

| Algoritmo Não Supervisionado | Estágio 1 ($F_1$) | Estágio 2 $F_1$ micro | Estágio 2 $F_1$ macro | Estágio 2 $F_1$ normal | Estágio 2 $F_1$ anomalia | Tempo Exec. (Est. 2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local Outlier Factor (LOF)** | **0,83** | **0,93** | **0,93** | **0,91** | **0,95** | $17\text{ s}$ |
| One-Class SVM - RBF | 0,53 | 0,73 | 0,68 | 0,56 | 0,81 | $4\text{ min}$ |
| One-Class SVM - LINEAR | 0,40 | 0,67 | 0,64 | 0,53 | 0,74 | $1\text{ h } 28\text{ min}$ |
| One-Class SVM - POLY | 0,42 | 0,58 | 0,56 | 0,45 | 0,66 | $2\text{ min}$ |
| One-Class SVM - SIGMOID | 0,48 | 0,55 | 0,54 | 0,45 | 0,62 | $5\text{ min}$ |
| Isolation Forest | 0,72 | 0,52 | 0,49 | 0,60 | 0,39 | $17\text{ s}$ |
| Elliptic Envelope | 0,50 | 0,38 | 0,29 | 0,54 | 0,03 | $17\text{ s}$ |

**Melhores modelos não supervisionados por evento no Estágio 2 (antes do rebalanceamento 90/10):**
- Evento 1: One-Class SVM - POLY ($F_1$ anomalia $= 0{,}50$, $F_1$ macro $= 0{,}36$)
- Evento 2: One-Class SVM - LINEAR ($F_1$ anomalia $= 0{,}78$, $F_1$ macro $= 0{,}78$)
- Evento 3: One-Class SVM - SIGMOID ($F_1$ anomalia $= 0{,}92$, $F_1$ macro $= 0{,}77$)
- Evento 4: One-Class SVM - LINEAR ($F_1$ anomalia $= 0{,}82$, $F_1$ macro $= 0{,}51$; LOF teve $F_1$ anomalia $= 0{,}93$ mas $F_1$ normal $= 0{,}00$)
- Evento 5: One-Class SVM - LINEAR ($F_1$ anomalia $= 0{,}92$, $F_1$ macro $= 0{,}84$)
- Evento 6: One-Class SVM - SIGMOID ($F_1$ anomalia $= 0{,}29$, $F_1$ macro $= 0{,}47$ — maior dificuldade)
- Evento 7: One-Class SVM - SIGMOID ($F_1$ anomalia $= 0{,}64$, $F_1$ macro $= 0{,}65$)
- Evento 8: Elliptic Envelope ($F_1$ anomalia $= 0{,}75$, $F_1$ macro $= 0{,}82$)

### 5.2 Supervisionados no Estágio 2 — Teste (Reais) vs. Validação (Desenhadas)

| Algoritmo | Teste (Reais) $F_1$ micro / macro / norm / anom | Validação (Desenhadas) $F_1$ micro / macro / norm / anom | Validação Ev. 1 ($F_1$ norm / anom) | Validação Ev. 7 ($F_1$ norm / anom) |
| :--- | :---: | :---: | :---: | :---: |
| **Floresta Aleatória** | $0{,}99 / 0{,}99 / 0{,}99 / 0{,}99$ | $0{,}67 / 0{,}49 / 0{,}18 / 0{,}80$ | $0{,}24 / 0{,}17$ | $0{,}27 / 0{,}86$ |
| **Floresta Aleatória ajustada (`max_depth`)** | $0{,}90 / 0{,}86 / 0{,}93 / 0{,}80$ | $0{,}67 / 0{,}49 / 0{,}19 / 0{,}80$ | $0{,}24 / 0{,}17$ | $0{,}29 / 0{,}87$ |
| **XGBoost** | $0{,}98 / 0{,}98 / 0{,}99 / 0{,}97$ | $0{,}60 / 0{,}47 / 0{,}20 / 0{,}73$ | $0{,}32 / 0{,}09$ | $0{,}28 / 0{,}81$ |
| **XGBoost ajustado (`max_depth`)** | $0{,}97 / 0{,}96 / 0{,}98 / 0{,}95$ | $0{,}67 / 0{,}49 / 0{,}18 / 0{,}80$ | $0{,}25 / 0{,}09$ | $0{,}27 / 0{,}87$ |

### 5.3 Otimização por Janelas e Seleção de Variáveis (Proporção Fixa 80/20 e 90/10)

#### Melhores Resultados Não Supervisionados (Tabela 5.42)
Aumentar a janela reduziu drasticamente a quantidade de amostras disponíveis (ex.: de $18.400$ para $320$ pontos de treino no evento 1), favorecendo a janela padrão de **$180\text{ s}$** com **LOF** para os eventos 1–7:

| Evento | Melhor Algoritmo + Janela | $F_1$ micro | $F_1$ macro | $F_1$ normal | $F_1$ anomalia |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `1` | LOF ($180\text{ s}$) | $0{,}94$ | $0{,}86$ | $0{,}96$ | $0{,}76$ |
| `2` | LOF ($180\text{ s}$) | $0{,}93$ | $0{,}85$ | $0{,}96$ | $0{,}74$ |
| `3` | LOF ($180\text{ s}$) | $0{,}98$ | $0{,}95$ | $0{,}99$ | $0{,}91$ |
| `4` | LOF ($180\text{ s}$) | $0{,}97$ | $0{,}92$ | $0{,}98$ | $0{,}87$ |
| `5` | LOF ($180\text{ s}$) | $0{,}97$ | $0{,}92$ | $0{,}98$ | $0{,}85$ |
| `6` | LOF ($180\text{ s}$) | $0{,}77$ | $0{,}66$ | $0{,}85$ | $0{,}46$ |
| `7` | LOF ($180\text{ s}$) *(Env. Elíptico $3600\text{ s}$: $0{,}88$)* | $0{,}97$ | $0{,}94$ | $0{,}99$ | $0{,}89$ |
| `8` | Envelope Elíptico ($3600\text{ s}$) *(LOF $180\text{ s}$: $0{,}85$)* | $1{,}00$ | $0{,}99$ | $1{,}00$ | $0{,}98$ |

#### Supervisionados: Customizado por Evento vs. Genérico ($180\text{ s}$)
O modelo **genérico de Floresta Aleatória** superou os customizados e o XGBoost, especialmente no Evento 6 ($F_1$ anomalia subiu de $0{,}00$ no customizado para $0{,}986$ no genérico):

| Evento | RF Customizado ($F_1$ macro / anomalia) | RF Genérico ($F_1$ micro / macro / norm / anom) | XGBoost Genérico ($F_1$ micro / macro / norm / anom) |
| :---: | :---: | :---: | :---: |
| `1` | $0{,}78 / 0{,}93$ | $0{,}997 / 0{,}991 / 0{,}983 / 0{,}998$ | $0{,}972 / 0{,}910 / 0{,}837 / 0{,}984$ |
| `2` | $0{,}92 / 0{,}98$ | $0{,}999 / 0{,}998 / 0{,}997 / 1{,}000$ | $0{,}990 / 0{,}971 / 0{,}948 / 0{,}994$ |
| `3` | $1{,}00 / 1{,}00$ | $1{,}000 / 0{,}999 / 0{,}999 / 1{,}000$ | $0{,}998 / 0{,}995 / 0{,}991 / 0{,}999$ |
| `4` | $1{,}00 / 1{,}00$ | $0{,}999 / 0{,}997 / 0{,}994 / 0{,}999$ | $0{,}995 / 0{,}985 / 0{,}973 / 0{,}997$ |
| `5` | $0{,}89 / 0{,}97$ | $0{,}998 / 0{,}994 / 0{,}989 / 0{,}999$ | $0{,}990 / 0{,}973 / 0{,}950 / 0{,}995$ |
| `6` | $0{,}09 / 0{,}00$ | $0{,}974 / 0{,}921 / 0{,}857 / 0{,}986$ | $0{,}911 / 0{,}623 / 0{,}294 / 0{,}953$ |
| `7` | $0{,}94 / 0{,}99$ | $0{,}999 / 0{,}996 / 0{,}993 / 0{,}999$ | $0{,}983 / 0{,}950 / 0{,}910 / 0{,}991$ |
| `8` | $0{,}88 / 0{,}97$ | $0{,}999 / 0{,}996 / 0{,}994 / 0{,}999$ | $0{,}998 / 0{,}995 / 0{,}991 / 0{,}999$ |
| **Todos** | — | **$0{,}998 / 0{,}995 / 0{,}991 / 0{,}999$** | **$0{,}989 / 0{,}969 / 0{,}944 / 0{,}994$** |

#### Impacto da Seleção de Variáveis em Instâncias Desenhadas e Simuladas (Tabelas 5.46 e 5.47)
- **LOF (Todos os eventos):**
  - *Desenhadas:* Todas (41 vars) $= 0{,}951 / 0{,}931 / 0{,}969 / 0{,}893$ vs. **Top 20** $= 0{,}953 / 0{,}933 / 0{,}970 / 0{,}896$ ($F_1$ micro / macro / normal / anomalia).
  - *Simuladas:* Todas (41 vars) $= 0{,}962 / 0{,}948 / 0{,}921 / 0{,}975$ vs. **Top 20** $= 0{,}963 / 0{,}949 / 0{,}922 / 0{,}975$.
- **Floresta Aleatória (Todos os eventos):**
  - *Desenhadas:* Todas $= 0{,}923 / 0{,}872 / 0{,}791 / 0{,}953$ vs. **Importância $>1\%$ (31 vars)** $= 0{,}923 / 0{,}872 / 0{,}791 / 0{,}953$.
  - *Simuladas:* Todas $= 0{,}800 / 0{,}773 / 0{,}851 / 0{,}696$ vs. **Importância $>1\%$ (31 vars)** $= 0{,}819 / 0{,}792 / 0{,}867 / 0{,}716$ (ganho de $+0{,}02$ em $F_1$ anomalia e $F_1$ macro).

### 5.4 Previsão de Dados Futuros (LSTM) e Mesclagem para Prognóstico

#### Porcentagem de janelas futuras previstas com erro $\le$ limiar
- **LSTM treinada apenas com instâncias normais, avaliada em normais (Tab. 5.48):**
  - `T-TPT`: $95{,}9\%$ ($\le 5\%$), $100\%$ ($\le 10\%$)
  - `P-PDG`: $81{,}1\%$ ($\le 5\%$), $92{,}8\%$ ($\le 20\%$)
  - `T-JUS-CKP`: $65{,}2\%$ ($\le 5\%$), $85{,}8\%$ ($\le 10\%$), $100\%$ ($\le 20\%$)
  - `P-TPT`: $30{,}1\%$ ($\le 5\%$), $38{,}9\%$ ($\le 25\%$)
  - `P-MON-CKP`: $5{,}6\%$ ($\le 5\%$), $61{,}8\%$ ($\le 25\%$)
  - `P-JUS-CKGL`: $7{,}6\%$ ($\le 5\%$), $14{,}3\%$ ($\le 25\%$)
- **LSTM treinada apenas com normais, avaliada em anômalas (Tab. 5.49):** degrada fortemente (ex.: `P-PDG` cai para $2\%$ com erro $\le 5\%$, subindo para $82{,}1\%$ com erro $\le 25\%$; `T-TPT` cai para $30{,}9\%$ com erro $\le 5\%$).
- **LSTM treinada com normais + anômalas (Tabs. 5.50 e 5.51):** colapsa `P-PDG` ($0\%$ nas normais; $38{,}7\%$ em $\le 5\%$ nas anômalas) e `P-JUS-CKGL` ($0\%$), mas melhora `P-MON-CKP` nas anômalas ($31{,}9\%$ em $\le 5\%$, $79{,}4\%$ em $\le 25\%$).

#### Resultados da Mesclagem (LSTM + Classificador)
A mesclagem **LSTM + LOF (não supervisionado)** falhou completamente. A mesclagem **LSTM + Floresta Aleatória (supervisionado)** revelou um **dilema extremo de sensibilidade vs. especificidade**:

| Configuração de Treino da LSTM + RF | Conjunto Avaliado | % Evento detectado | % Não evento detectado |
| :--- | :--- | :---: | :---: |
| LSTM só normais (Tab. 5.52) | Reais — Normais | — | **$100\%$** |
| LSTM só normais (Tab. 5.52) | Reais — Com anomalia | **$1{,}37\%$** | $100\%$ |
| LSTM normais + anômalas (Tab. 5.53) | Reais — Normais | — | **$0{,}13\%$** |
| LSTM normais + anômalas (Tab. 5.53) | Reais — Com anomalia | **$98\%$** | $55\%$ |
| LSTM só normais (Tab. 5.54) | Simuladas e desenhadas (anomalia) | **$12\%$** | $81\%$ |
| LSTM normais + anômalas (Tab. 5.55) | Simuladas e desenhadas (anomalia) | **$92\%$** | $0{,}42\%$ |

Conclusão do autor: quando a LSTM só vê dados normais, ela prevê continuações normais e acerta $100\%$ dos períodos normais, mas quase nunca dispara evento ($1{,}37\%$); quando vê anomalias, mistura padrões de diferentes falhas, dispara eventos com $98\%$ de acerto, mas perde quase toda capacidade de reconhecer operação normal ($0{,}13\%$), inviabilizando o uso direto em produção sem evolução do bloco de previsão.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha do *Window-Level Split* (Data Leakage):** No Estágio 2 e 3, o *split* $70/30$ ou $80/20$ é aplicado após extrair janelas deslizantes de $180\text{ s}$ sobrepostas/contíguas. Isso explica o $F_1 = 0{,}998$ na Floresta Aleatória em teste real seguido de queda para $F_1$ macro $= 0{,}49$ (normal $= 0{,}18$) em dados desenhados inéditos. **Lição para `detection`:** nosso *split* treino/validação/teste **precisa** ser estritamente agrupado por arquivo/instância (`well_id` / `instance_id`), nunca por janelas aleatórias.
2. **Qualidade Real dos Sensores no 3W (`replay` e `detection`):**
   - `T-JUS-CKGL` é $100\%$ `NaN` no dataset clássico — deve ser ignorada ou tratada como ausente por padrão.
   - `P-PDG` está congelada em $>80\%$ das instâncias de certos eventos (ex.: evento 1), levando modelos baseados em árvores sem imputação/flag de sensor congelado a atribuírem importância zero a `P-PDG`.
   - `QGL` possui pouquíssimas instâncias válidas não congeladas.
   - **Lição para `detection` + `ui`:** incluir *flags* explícitas de qualidade de sensor (congelado / `NaN`) no motor LightGBM + TreeSHAP e exibi-las na UI de Sala de Controle para que o operador não confie cegamente em sensor morto.
3. **Janela de $180\text{ s}$ vs. Janelas Longas de Confirmação:** Embora especialistas usem janelas longas (até $16.200\text{ s}$ = $4{,}5\text{ h}$ na Fig. 2.5) para confirmar eventos lentos como incrustação (`7`) ou perda de produtividade (`5`), as séries do 3W são curtas demais para alimentar modelos com janelas grandes sem colapsar o número de amostras. **Lição para `detection`:** manter janelas operacionais curtas (ex.: $180\text{ s}$) no classificador e delegar a persistência temporal/anti-chattering ao gerenciamento de alarmes **ISA-18.2** (atraso de alarme / *deadband* / confirmação por $N$ janelas consecutivas).
4. **Modelo Genérico Multiclasse/Global supera Modelos Isolados:** Treinar um único modelo genérico com todos os eventos reduziu *overfitting* e salvou a detecção do Evento 6 (`Restrição Rápida em CKP`), onde modelos customizados falharam ($F_1$ anomalia $= 0{,}00$ vs. $0{,}986$).
5. **Previsão Futura (LSTM) acoplada a Classificador é Frágil:** Prever sinais brutos de 6 sensores separadamente e injetá-los em um classificador estático introduz viés catastrófico (ou só prevê normalidade, ou gera falsos alarmes constantes). **Lição:** para prognóstico antecipado no 3W Well Copilot, é mais seguro classificar diretamente os **períodos transientes (`10x`)** com *features* de derivada/tendência e probabilidade calibrada em tempo real (1 Hz), em vez de encadear um *forecaster* autoregressivo univariado antes do LightGBM.
6. **Importância de Atributos e Interpretabilidade:** `T-TPT`, `T-JUS-CKP` e `P-TPT` dominaram a importância na RF/XGBoost (enquanto `P-PDG` foi zerada por congelamento). A remoção de atributos redundantes (Top 20 ou Importância $>1\%$) simplificou o modelo e melhorou a generalização em dados simulados — alinhado com nossa arquitetura **LightGBM + TreeSHAP**.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: numeração de página do documento entre parênteses; página física do PDF entre colchetes.)*

- **Elementos Pré-Textuais** [PDF p. 1–16]: Capa, Folha de Aprovação, Ficha Catalógica, Resumo/Abstract, Sumário (p. iv–v), Listas de Figuras/Tabelas/Abreviações (p. vi–xii).
- **Capítulo 1 — Introdução** (p. 1–8) [PDF p. 17–24]: Conceitos de Sensor Virtual e Gêmeo Digital (1.1.1), Etapas de Poços Offshore (1.1.2, Fig. 1.2), Distinção Detecção vs. Classificação vs. Prognóstico (1.1.3), Trabalhos Relacionados — Vargas 2019, Júnior 2022, Marins et al. 2021, Andrianov 2018 (1.1.4).
- **Capítulo 2 — Base de Dados 3W Dataset** (p. 9–26) [PDF p. 25–42]: Estrutura STM, fontes real/simulada/desenhada (2.1, Fig. 2.1–2.4), Descrição física e séries das 8 anomalias e janelas da Petrobras Fig. 2.5 (2.2, Fig. 2.6–2.14), Quantitativos, % `NaN` e matriz de sensores congelados (2.3, Tabs. 2.1–2.2, Figs. 2.15–2.17), Convenção de arquivos e rótulos `0`/`10x`/`x` (2.4).
- **Capítulo 3 — Aprendizado de Máquina** (p. 27–45) [PDF p. 43–61]: Fundamentos, aprendizado *batch* vs. *online*, *pipeline* de *feature selection* (filtro, *wrapper*, *embedded*), métricas (Eqs. 3.1–3.7, Regra de ouro $F_1$ Tab. 3.1) e revisão teórica de RF, XGBoost, MLP/RNN/LSTM, Isolation Forest, One-Class SVM, LOF e Elliptic Envelope.
- **Capítulo 4 — Metodologia** (p. 46–53) [PDF p. 62–69]: Reprodução (4.1, Fig. 4.1 janela $180\text{ s}$), Adaptação global (4.2), Otimização de janelas/modelos customizados e seleção de variáveis (4.3), Treinamento LSTM (4.4) e Mesclagem de modelos (4.5).
- **Capítulo 5 — Resultados e Discussão** (p. 54–83) [PDF p. 70–99]:
  - Resultados não supervisionados globais e por evento (5.1, Tabs. 5.1–5.12).
  - Resultados supervisionados, ajuste de `max_depth` e *feature importance* (5.2, Tabs. 5.13–5.16, Figs. 5.1–5.2).
  - Otimização de janelas, customizado vs. genérico e seleção de variáveis (5.3, Tabs. 5.17–5.47).
  - Desempenho da LSTM (5.4, Tabs. 5.48–5.51, Figs. 5.3–5.8).
  - Resultados da mesclagem LSTM + Classificador (5.5, Tabs. 5.52–5.55).
  - Arquiteturas finais dos 2 sensores virtuais propostos (5.6, Figs. 5.9–5.10).
- **Capítulo 6 — Conclusão e Trabalhos Futuros** (p. 84–86) [PDF p. 100–102].
- **Referências Bibliográficas e Apêndice** (p. 87–90) [PDF p. 103–106]: Link para repositório GitHub com os códigos em Python.
