---
title: "ANÁLISE EXPLORATÓRIA DO CONJUNTO DE DADOS 3W PARA DETECÇÃO DE FALHAS DE OPERAÇÃO DE POÇOS DE PETRÓLEO, USANDO TÉCNICAS DE APRENDIZADO DE MÁQUINA"
author: "Antonio Alberto Moreira de Azevêdo"
advisor: "Sergio Lima Netto; Ricardo Emanuel Vaz Vargas"
year: 2024
institution: "Universidade Federal do Rio de Janeiro (UFRJ) / COPPE / Programa de Engenharia Elétrica (PEE)"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 102
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_antonio_azevedo.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-CKGL", "T-CKGL", "QGL"]
models_evaluated: ["LightGBM (LGBM)", "PCA", "k-means com DTW (DBA)"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# ANÁLISE EXPLORATÓRIA DO CONJUNTO DE DADOS 3W PARA DETECÇÃO DE FALHAS DE OPERAÇÃO DE POÇOS DE PETRÓLEO, USANDO TÉCNICAS DE APRENDIZADO DE MÁQUINA

**Ficha Técnica Resumida**
- **Autor:** Antonio Alberto Moreira de Azevêdo
- **Orientadores:** Prof. Sergio Lima Netto, Ph.D.; Eng. Ricardo Emanuel Vaz Vargas, D.Sc.
- **Banca Examinadora:** Prof. Sergio Lima Netto, Ph.D.; Eng. Ricardo Emanuel Vaz Vargas, D.Sc.; Prof. Eduardo Antônio Barros da Silva, Ph.D.; Eng. Afranio José de Melo Junior, D.Sc.
- **Instituição / Programa:** UFRJ / COPPE / Programa de Engenharia Elétrica (PEE), Laboratório SMT (Processamento de Sinais, Multimídia e Telecomunicações)
- **Data de Defesa / Publicação:** Dezembro de 2024
- **Extensão:** XVI + 86 p. numeradas (102 páginas no PDF)
- **Ferramenta Principal:** Plataforma **MAIS** (*Modular Artificial Intelligence System*) + **MLflow** + código em Python 3 (LightGBM, *wavelets*, estatísticas, PCA, `tslearn`/DTW)

---

## 1. Problema, Escopo e Contribuição Central

### Contexto Industrial e Problema Abordado
Em poços offshore de alta vazão (que segundo a ANP podem superar 40.000 bpd), falhas operacionais críticas causam paradas não planejadas, perdas financeiras expressivas e riscos ambientais e de segurança. Segundo Vargas et al. (2019), poucos tipos de eventos indesejados foram responsáveis pela maior parte da perda de produção da Unidade de Operação Espírito Santo (UO-ES) da Petrobras em 2016 — estimada em **1.514.000 barris** (aprox. **US$ 75,7 milhões** a US$ 50,00/barril).

A dissertação investiga o uso de técnicas de aprendizado de máquina para **Monitoramento Baseado na Condição (CBM)** e detecção precoce de falhas em poços de petróleo utilizando o conjunto de dados público **Petrobras 3W**, concentrando-se nas etapas de processamento de dados e suporte à decisão de manutenção (diagnóstico e detecção na fase transiente).

### Versão do Dataset 3W e Composição das Instâncias
O trabalho utiliza a **versão 1.0.0 do 3W** (publicada em 01/07/2019; o estudo já estava em curso quando do lançamento da v2.0.0). Os dados são séries temporais multivariadas (MTS) amostradas a **1 Hz** em arquivos CSV separados por evento, provenientes de três fontes:
- **Reais (`WELL-*`):** 1.025 instâncias extraídas sem pré-processamento do sistema de informações da planta (UO-ES), preservando `NaN`, sensores congelados, comprimentos variados e *outliers*.
- **Simuladas (`SIMULATED-*`):** 939 instâncias geradas pelo simulador dinâmico de escoamento multifásico **OLGA** (Schlumberger), sem problemas de qualidade de sensor.
- **Desenhadas à mão (`DRAWN-*`):** 20 instâncias construídas com apoio de especialistas.

**Total da v1.0.0:** 1.984 instâncias distribuídas nas classes 0 a 8:
- **Classe 0 — Normal:** 597 reais (total: 597)
- **Classe 1 — Aumento Abrupto de BSW:** 5 reais, 114 simuladas, 10 desenhadas (total: 129; % simuladas = 88%)
- **Classe 2 — Fechamento Espúrio de DHSV:** 22 reais, 16 simuladas (total: 38; % simuladas = 42%)
- **Classe 3 — Golfada Severa:** 32 reais, 74 simuladas (total: 106; % simuladas = 70%)
- **Classe 4 — Instabilidade de Fluxo:** 344 reais (total: 344; % simuladas = 0%)
- **Classe 5 — Perda Rápida de Produtividade:** 12 reais, 439 simuladas (total: 451; % simuladas = 97%)
- **Classe 6 — Restrição Rápida no CKP:** 6 reais, 215 simuladas (total: 221; % simuladas = 97%)
- **Classe 7 — Incrustação no CKP:** 4 reais, 10 desenhadas (total: 14)
- **Classe 8 — Hidrato na Linha de Produção:** 3 reais, 81 simuladas (total: 84; % simuladas = 96%)

**Recorte adotado nos experimentos supervisionados (Experimento de Referência e Experimentos 1–5):**
- Todas as **20 instâncias desenhadas** foram ignoradas.
- A **Classe 7** (Incrustação no CKP) foi excluída por sub-representação (apenas 4 reais e nenhuma simulada).
- Total utilizado no benchmark padrão: **1.960 instâncias** (780 reais + 710 simuladas em treinamento/validação = 1.490; 241 reais + 229 simuladas em teste = 470). *(Nota: na Tabela 3.2 do PDF, a coluna "Total" da Classe 3 grafa `135`, embora `22 + 55 + 10 + 19 = 106`, consistente com a Tabela 2.1 e com o total geral `1960`.)*

### Contribuições Centrais da Dissertação
1. **Correção e auditoria do benchmark MAIS (Dias et al., 2024):** Identificação de que o Experimento 1 original omitira as **3 instâncias reais da Classe 8** no conjunto de teste; sua reinclusão reduz o desempenho de teste de `BalAcc = 0,989 / macro-F1 = 0,988` para `BalAcc = 0,976 / macro-F1 = 0,975`, expondo confusão entre Classe 8 e Classe 5 (8,7%).
2. **Análise da dinâmica temporal (Experimentos 1 e 2):** Investigação da separação das amostras normais iniciais de eventos com falha (rotuladas como **Classe 9**) versus amostras da Classe 0, e do impacto de excluir o regime permanente de falha do treino e do teste.
3. **Análise de métrica-alvo sob desbalanceamento (Experimento 3):** Comparação entre otimização de hiperparâmetros via TPE usando **Acurácia Balanceada (BalAcc)** vs. **F1-ponderada (*weighted F1*)**.
4. **Avaliação crítica da representatividade das instâncias simuladas (Experimento 4):** Teste de modelo treinado apenas com instâncias reais e teste do modelo misto (reais + simuladas) avaliado exclusivamente sobre instâncias reais — revelando colapso de generalização em classes dominadas por simulação OLGA (ex.: Classe 1 cai para `0,117` e Classe 8 para `0,449`).
5. **Viabilização de treinamento rápido para produção (Experimento 5):** Demonstração de que **20 rodadas (experiências) de busca TPE** bastam para atingir desempenho equivalente a 100 experiências (`BalAcc = 0,977`, `macro-F1 = 0,977`), reduzindo o tempo de treinamento de **17,5 h para 3,7 h**.
6. **Investigação de *clusters* na Classe 1 — Aumento Abrupto de BSW (Experimento 6):** Uso de `k-means` com *Dynamic Time Warping* (DTW / DBA) e Coeficiente de Silhueta, demonstrando que `T-TPT` possui forte bimodalidade (`Silhueta = 0,90` para 2 *clusters*: aquecimento vs. resfriamento), sem correlação com origem real/simulada e associada à física de entrada de água (conificação em poços horizontais vs. efeito geotérmico/termal).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### Variáveis Monitoradas (Sensores 3W)
O conjunto 3W reúne as 8 variáveis mais comuns em poços offshore da Petrobras (as 3 variáveis de *gas lift* aplicam-se a poços com elevação artificial; as outras 5 são comuns também a poços surgentes/fluxo natural):

| Variável | Descrição Física | Unidade |
| :--- | :--- | :--- |
| `P-PDG` | Pressão no medidor permanente de fundo de poço (*Permanent Downhole Gauge*) | Pa |
| `P-TPT` | Pressão no transdutor de pressão e temperatura de cabeça/árvore de natal (*TPT*) | Pa |
| `T-TPT` | Temperatura no transdutor *TPT* | °C |
| `P-MON-CKP` | Pressão à montante do *choke* de produção (*CKP*) | Pa |
| `T-JUS-CKP` | Temperatura à jusante do *choke* de produção (*CKP*) | °C |
| `P-CKGL` | Pressão à jusante do *choke* de *gas lift* (*CKGL*) | Pa |
| `T-CKGL` | Temperatura à jusante do *choke* de *gas lift* (*CKGL*) | °C |
| `QGL` | Taxa de fluxo de *gas lift* | m³/s |

### Regimes Temporais e Dinâmica das Classes
Cada instância de falha no 3W é anotada em até três estágios:
1. **Regime Normal inicial ($n_N$):** operação regular antes do início do defeito (rótulo `0`).
2. **Regime Transiente de falha (código `+100`, ex.: `101..108`):** período inicial de degradação/transição antes da consolidação em estado estacionário. Sua duração varia drasticamente: de **poucos minutos (Classe 2 — Fechamento Espúrio de DHSV)** até **várias horas (Classe 8 — Hidrato na Linha de Produção)**.
3. **Regime Permanente de falha:** estado estacionário consolidado da falha.

**Peculiaridades críticas por classe documentadas na dissertação:**
- **Classes 3 (Golfada Severa) e 4 (Instabilidade de Fluxo):** suas instâncias no 3W contêm **exclusivamente amostras em regime permanente de falha** (não possuem período normal inicial nem regime transiente anotado), razão pela qual foram excluídas do Experimento 2.
- **Sobreposição física Classe 0 vs. Classe 4:** há forte similaridade entre determinadas séries normais da Classe 0 e eventos de Instabilidade de Fluxo (Classe 4). Ao auditar todos os eventos de teste, o autor verificou que os erros de Classe 0 preditos como Classe 4 se concentram em apenas **5 dos 129 eventos** de teste da Classe 0 (**3,87%**, ex.: `WELL-00001_20170421100251.csv`), e os erros de Classe 4 preditos como Classe 0 se concentram em **10 dos 84 eventos** de teste da Classe 4 (**11,90%**).
- **Sobreposição Classe 0 ($n_0$) vs. Normal pré-falha ($n_N$) e Classe 5:** no Experimento 1, ao separar o pré-falha em Classe 9, observou-se taxa de falso alarme de `0,023` da Classe 9 predita como Classe 5 (Perda Rápida de Produtividade), sugerindo imprecisão na fronteira de anotação entre o fim do estado normal e o início do transiente da Classe 5.
- **Física do Aumento Abrupto de BSW (Classe 1) e Bipartição Térmica:**
  - *BSW (Base Sediments and Water)* é a razão entre a vazão de água + sedimentos e a vazão total de líquidos e sedimentos produzidos nas condições padrão.
  - Causas principais: condições do reservatório (variações de permeabilidade, pressões, **conificação de água**, migração de fluidos de injeção), problemas operacionais (fissuras no *casing*, falhas no controle de água, degradação de materiais), erosão e corrosão.
  - Com base em Yoshioka et al. (2007), a entrada de água altera a temperatura do escoamento: em **poços horizontais** não há variação geotérmica ao longo do trecho produtor, e a entrada de água de um aquífero subjacente (conificação) pode causar **aquecimento** da corrente produzida, enquanto em outros cenários a água produzida é **mais fria** que o óleo devido às propriedades térmicas dos fluidos; em **poços verticais**, o perfil térmico sofre influência geotérmica. Essa dualidade física explica os **2 *clusters* bem definidos em `T-TPT`** (um de resfriamento e outro de aquecimento, confirmados inclusive nas instâncias reais `WELL-00006_20180618060245.csv`, `WELL-00002_20140126200050.csv`, `WELL-00006_20170802123000.csv`, `WELL-00001_20140124213136.csv` e `WELL-00006_20170801063614.csv`).
- **Desafios estruturais de sensores no 3W:**
  - Valores `NaN`, sensores congelados e *outliers* em instâncias `WELL-*`.
  - Alguns sensores estão sistematicamente ausentes em certas classes (Desafio ii), podendo gerar "atalho trivial" (*shortcut learning*) se o modelo detectar a falha apenas pela atividade/ausência do sensor.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

O estudo opera majoritariamente sobre a arquitetura modular da plataforma **MAIS** (UFRJ/COPPE/PEE):

1. **Seleção e Rotulagem de Fases:**
   - Ignora instâncias desenhadas (`DRAWN-*`) e a Classe 7.
   - No Experimento de Referência e Experimentos 1, 3, 4 e 5, usa amostras normais, transientes e permanentes de falha.
   - Para cada janela deslizante, o rótulo atribuído à janela é o **rótulo (`Classe`) da última amostra da janela**, garantindo que a classificação reflita o estado mais recente do poço.
   - No **Experimento 1**, o estágio normal inicial das instâncias de falha ($n_N$) teve seu rótulo alterado de `0` para `9`.
   - No **Experimento 2**, as amostras de regime permanente de falha foram removidas (juntamente com as Classes 3 e 4).

2. **Pré-processamento de Dados Faltantes e Padronização:**
   - Substituição de valores faltantes ou `NaN` pelos **valores médios do sensor** (no código do MAIS). *(Nota: na revisão bibliográfica, autores como Turan & Jaschke excluíram `P-CKGL` e `T-CKGL`, Gatta et al. excluíram `T-CKGL` e Machado et al. 2022 cortaram variáveis com >18% de nulos; o MAIS mantém as 8 variáveis com imputação pela média).*
   - Padronização **z-score** ajustada nos dados de treinamento (remoção da média e escalonamento para variância unitária).

3. **Balanceamento Intra-Classe 0 (`normal_balance`, parâmetro $b$):**
   - Como o número de amostras da Classe 0 ($n_0$) excede amplamente o das amostras normais que antecedem falhas ($n_N$), $n_0$ é subamostrado tal que:
     $$n_0 = b \times n_N \implies n_{\text{normal}} = n_{\text{defeituoso}} = (b + 1) n_N$$
   - O parâmetro $b \in \{1, 2, \dots, 10\}$ (inteiro) é otimizado via busca de hiperparâmetros (exceto no Experimento 1 "sem balanceamento", onde todas as amostras da Classe 0 são mantidas).

4. **Janelamento Deslizante (*Sliding Window*):**
   - Se extração apenas **estatística**: `window_size` buscado entre `100` e `1.000` amostras (segundos a 1 Hz). O melhor encontrado foi **600 s**.
   - Se extração baseada em **wavelets** ou **combinada**: o tamanho da janela é determinado pelo número de escalas wavelet $K \in \{4, \dots, 10\}$ segundo $N = 2^K$. Em todos os melhores modelos combinados e wavelet, a busca convergiu para $K = 10$, isto é, **`window_size = 1024` amostras (1024 s $\approx$ 17 min)** — com exceção apenas da comparação combinada com/sem PCA onde 1024 prevaleceu.

5. **Estratégia de Particionamento (Split) e Prevenção de Data Leakage:**
   - Separação estratificada **por instância/evento** (todas as janelas de uma mesma instância pertencem ao mesmo conjunto ou *fold*, evitando vazamento temporal entre treino, validação e teste).
   - Proporção: **70% treinamento+validação** (subdivididos efetivamente em **50% treino / 20% validação** ou *5-fold* estratificado por grupo de eventos) e **30% teste** retido.
   - Em cada *fold* do LightGBM, usa-se **Early Stopping** com taxa `0,2 : 0,8` (20% da partição do *fold* reservada para parada antecipada).
   - Após encontrar o melhor conjunto de hiperparâmetros pela média dos 5 *folds*, o classificador é retreinado em todo o conjunto de treinamento (70%) e avaliado nos 30% de teste.

6. **Pipeline do Experimento 6 (Agrupamento Não Supervisionado — Classe 1):**
   - Utiliza o código de Machado et al. (2024) sobre as **5 variáveis** principais (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`) nas **81 instâncias de treinamento** (3 reais + 78 simuladas) e **38 de teste** (2 reais + 36 simuladas) da Classe 1.

---

## 4. Engenharia de Atributos (Features) e Modelos

### Extração de Atributos (*Features*)
O arcabouço MAIS compara três configurações de extração sobre cada janela:
1. **Estatísticas (herdadas de Marins et al., 2021):** 9 indicadores estatísticos extraídos dos sinais normalizados na janela.
2. **Baseadas em *Wavelets* (Dias et al., 2024):** análise multiescala tempo-frequência utilizando decomposição *wavelet* com $K$ escalas ($N = 2^K$).
3. **Combinadas:** concatenação dos atributos estatísticos e dos atributos baseados em *wavelets*.

### Redução de Dimensionalidade e Seleção
- **PCA (*Principal Component Analysis*):** fração de variância explicada `n_components` ($s \in [0,9, 1,0)$) tratada como hiperparâmetro contínuo. Nos experimentos combinados, o otimizador tendeu a valores próximos de 1 (`0,999` na referência; `0,968` a `0,998` nos demais).
- **Alternativa sem PCA no MAIS:** comparação direta sem redução prévia ou seleção por importância de Gini via *Random Forest* (100 árvores), além da redução intrínseca do LightGBM via **EFB** (`feature_fraction`) e **GOSS** (`subsample`).

### Classificador Principal: LightGBM (LGBM)
- **Tipo:** *Gradient Boosted Decision Trees* multiclasse configurado com **500 árvores**, empregando **GOSS** (*Gradient-based One-Side Sampling*) e **EFB** (*Exclusive Feature Bundling*).
- **Otimização de Hiperparâmetros:** **TPE** (*Tree-structured Parzen Estimators*) com **100 experiências** (rodadas) $\times$ 5 *folds* = **5.000 modelos avaliados** por experimento (reduzido progressivamente de 60 até 10 experiências no Experimento 5).
- **Espaço de Busca e Hiperparâmetros do Modelo de Referência (Combinado + PCA):**
  - `window_size`: `1024` (busca $2^K$, $K \in [4, 10]$)
  - `normal_balance` ($b$): `2` (busca $[1, 10]$)
  - `n_components` (PCA): `0,999` (busca $[0,9, 1,0)$)
  - `subsample` (GOSS): `0,1` (busca $[0,1, 1,0]$)
  - `feature_fraction` (EFB): `0,95` (busca $[0,1, 1,0]$)
  - `num_leaves` ($M_l$): `58` (busca $\{4, 8, \dots, 128\}$)
  - `lambda_l1` ($\lambda_1$): $1,854 \times 10^{-5}$ (busca $[10^{-5}, 10]$)
  - `lambda_l2` ($\lambda_2$): `1,313` (busca $[10^{-5}, 10]$)
  - **Métrica-alvo padrão do TPE:** **Acurácia Balanceada (`BalAcc`)** (substituída por **`F1-ponderada`** no Experimento 3).

### Modelo Não Supervisionado (Experimento 6)
- **`k-means` sobre séries temporais com métrica DTW (*Dynamic Time Warping*)** e cálculo de baricentro via **DBA (*DTW Barycenter Average*)** implementado com `tslearn`.
- Avaliação do número ótimo de *clusters* ($k$) por variável via **Coeficiente de Silhueta**:
  $$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}, \quad S = \frac{1}{n}\sum_{i=1}^{n} s(i)$$

### Fórmulas das Métricas de Avaliação Utilizadas
- **Acurácia Balanceada (`BalAcc` / macro-recall):**
  $$\text{BalAcc} = \frac{1}{C}\sum_{c=1}^{C} S_c, \quad S_c = \frac{VP_c}{VP_c + FN_c}$$
- **Macro-F1:**
  $$\text{Macro-F1} = \frac{1}{C}\sum_{c=1}^{C} \frac{2 \cdot P_c \cdot S_c}{P_c + S_c}, \quad P_c = \frac{VP_c}{VP_c + FP_c}$$
- **F1-Ponderada (*Weighted F1*):**
  $$\text{F1}_{\text{ponderada}} = \frac{\sum_{c=1}^{n} w_c \cdot F1_c}{\sum_{c=1}^{n} w_c}, \quad w_c = \frac{\text{amostras da classe } c}{\text{total de amostras}}$$

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Reprodução e Correção de Dias et al. (2024) (Tabela 3.3)
Ao reproduzir o Experimento 1 de Dias et al. (2024), verificou-se a ausência das **3 instâncias reais da Classe 8** no conjunto de teste original:

| Cenário (Combinadas + PCA) | Validação `BalAcc` | Validação `macro-F1` | Teste `BalAcc` | Teste `macro-F1` |
| :--- | :---: | :---: | :---: | :---: |
| Sem as 3 instâncias reais da Classe 8 | $0,953 \pm 0,018$ | $0,956 \pm 0,017$ | **0,989** | **0,988** |
| Com as 3 instâncias reais da Classe 8 | $0,955 \pm 0,020$ | $0,958 \pm 0,015$ | **0,976** | **0,975** |

*Impacto na matriz de confusão:* a acurácia na Classe 8 cai de `0,998` para `0,909`, com **8,7% (`0,087`)** das janelas reais da Classe 8 sendo classificadas erroneamente como Classe 5 (Perda Rápida de Produtividade).

### 5.2 Comparação de Extração de Características e PCA (100 experiências TPE, Tabela 3.4)

| Configuração | Redução PCA | Tempo (h) | Validação `BalAcc` | Validação `macro-F1` | Teste `BalAcc` | Teste `macro-F1` | Taxa Alarmes Perdidos (Anom. Agrup.) | Taxa Falsos Alarmes (Anom. Agrup.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Estatística | Sim | 14,3 | $0,962 \pm 0,014$ | $0,970 \pm 0,009$ | 0,964 | 0,965 | 0,018 | 0,017 |
| Baseada em *wavelets* | Sim | 14,4 | $0,983 \pm 0,005$ | $0,984 \pm 0,004$ | **0,979** | **0,981** | 0,020 | 0,015 |
| **Combinada (Referência)** | **Sim** | **17,5** | $0,955 \pm 0,020$ | $0,958 \pm 0,015$ | **0,976** | **0,975** | **0,007** | 0,017 |
| Estatística | Não | **8,3** | $0,974 \pm 0,005$ | $0,974 \pm 0,006$ | 0,972 | 0,972 | — | — |
| Baseada em *wavelets* | Não | 13,2 | $0,982 \pm 0,007$ | $0,980 \pm 0,008$ | 0,975 | 0,954 | — | — |
| Combinada | Não | 15,1 | $0,954 \pm 0,034$ | $0,952 \pm 0,040$ | 0,975 | 0,964 | — | — |

**Por que a Combinada + PCA foi escolhida como Modelo de Referência?** Embora *wavelets* + PCA tenha obtido `BalAcc` e `macro-F1` ligeiramente maiores, apresentou falsos negativos elevados em classes críticas (Classe 1: `0,025`, Classe 2: `0,011`, Classe 5: `0,010`, Classe 8: `0,084`). O modelo **Combinado + PCA** obteve a menor taxa média de alarmes perdidos (**`0,007`**, i.e., `0,993` de detecção quando todas as falhas são agrupadas vs. `0,980` de *wavelets* e `0,982` de estatísticas).

### 5.3 Síntese dos Experimentos 1, 2, 3 e 4 (Tabelas 4.2, 4.4, 4.6 e 4.9)

| Experimento / Cenário | Tempo (h) | Validação `BalAcc` | Validação `macro-F1` | Teste `BalAcc` | Teste `macro-F1` | Alarmes Perdidos (Anom. Agrup.) | Falsos Alarmes (Anom. Agrup.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Experimento de Referência** (Reais+Sim., todas fases, alvo BalAcc) | 17,5 | $0,955 \pm 0,020$ | $0,958 \pm 0,015$ | **0,976** | **0,975** | **0,007** | 0,017 |
| **Exp. 1 (Classe 9)** com balanceamento ($b=5$) | 17,1 | $0,954 \pm 0,022$ | $0,942 \pm 0,028$ | 0,974 | 0,969 | — | — |
| **Exp. 1 (Classe 9)** sem balanceamento | 22,6 | $0,956 \pm 0,018$ | $0,955 \pm 0,018$ | 0,975 | 0,975 | 0,011 | 0,018 |
| **Exp. 2** sem regime perm. (sem Classes 3 e 4) | 11,7 | $0,970 \pm 0,019$ | $0,975 \pm 0,014$ | 0,964 | 0,972 | 0,035 | **0,005** |
| **Exp. 3** alvo `F1-ponderada` | 18,0 | $0,943 \pm 0,032$ | $0,967 \pm 0,024$ | **0,980** | **0,978** | 0,010 | **0,014** |
| **Exp. 4 — Exclusão de Simuladas** (apenas Classes 0, 2, 3, 4, 5 reais) | — | $0,828 \pm 0,100$ | $0,825 \pm 0,073$ | 0,966 | 0,968 | — | — |
| **Exp. 4 — Inclusão de Simuladas, teste apenas com Reais** | — | $0,955 \pm 0,020$ | $0,958 \pm 0,015$ | **0,770** | **0,770** | — | — |

**Destaques das Matrizes de Confusão por Classe (Testes):**
- **Experimento 1 (sem balanceamento, com Classe 9):** acurácia da Classe 5 sobe de `0,988` para `0,996`, mas Classe 4 cai de `0,982` para `0,970` (alarmes perdidos para Classe 0 sobem de `0,017` para `0,029`) e `0,023` da Classe 9 é predita como Classe 5.
- **Experimento 2 (sem regime permanente, sem Classes 3 e 4):** falsos alarmes da Classe 0 despencam para `0,005` (pois a confusão 0 vs. 4 foi removida), mas a acurácia da Classe 8 cai de `0,909` para `0,847` (com `0,134` classificada como Classe 0 — p.ex. falha da Classe 8 não detectada na instância `WELL-00020_20120410192326.csv`).
- **Experimento 3 (`F1-ponderada`):** melhora Classe 0 (`0,986`), Classe 1 (`0,984`), Classe 5 (`0,994`) e Classe 8 (`0,958`, reduzindo confusão com Classe 5 de `0,087` para `0,008`!), porém reduz acurácia das Classes 2 (`0,962`), 3 (`0,985`) e 4 (`0,971`), elevando alarmes perdidos globais de `0,007` para `0,010`. Na instância real `WELL-00006_20170801063614.csv` (Classe 1), o Exp. 3 disparou alarme consistente aos **~1.600 s** (início do transiente), contra **~3.200 s** no modelo de referência.
- **Experimento 4 — Exclusão de Simuladas (apenas reais nas Classes 0, 2, 3, 4, 5):** acurácia de teste cai nas Classes 2 (`0,958`), 4 (`0,954`, com `0,046` indo para Classe 0) e 5 (`0,941`, com `0,054` indo para Classe 0).
- **Experimento 4 — Inclusão de Simuladas no Treino, Teste Apenas com Reais (Fig. 4.14b):** queda severa nas classes majoritariamente simuladas:
  - **Classe 1 (Aumento de BSW):** cai de `0,978` para **`0,117`** (`0,866` classificada como Classe 0 — Normal!).
  - **Classe 6 (Restrição no CKP):** cai de `0,997` para **`0,778`** (`0,141` como Classe 0; `0,081` como Classe 3).
  - **Classe 8 (Hidrato):** cai de `0,909` para **`0,449`** (`0,174` como Classe 2; `0,187` como Classe 3; `0,176` como Classe 5).
  - **Classe 2 (DHSV):** cai de `0,980` para **`0,891`** (`0,094` como Classe 8).
  - Classes bem representadas por dados reais mantêm desempenho alto: Classe 0 (`0,983`), Classe 3 (`0,991`), Classe 4 (`0,966`), Classe 5 (`0,988`).

### 5.4 Experimento 5 — Redução do Orçamento de Busca TPE (Tabela 4.11)

| Nº de Experiências TPE | Tempo (h) | Validação `BalAcc` | Validação `macro-F1` | Teste `BalAcc` | Teste `macro-F1` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | **1,6** | $0,931 \pm 0,024$ | $0,928 \pm 0,016$ | 0,969 | 0,966 |
| **20** | **3,7** | $0,946 \pm 0,021$ | $0,950 \pm 0,019$ | **0,977** | **0,977** |
| 30 | 5,1 | $0,948 \pm 0,015$ | $0,946 \pm 0,020$ | 0,976 | 0,973 |
| 40 | 8,1 | $0,952 \pm 0,021$ | $0,944 \pm 0,018$ | 0,976 | 0,977 |
| 50 | 10,1 | $0,964 \pm 0,016$ | $0,968 \pm 0,012$ | 0,970 | 0,976 |
| 60 | 11,5 | $0,953 \pm 0,021$ | $0,955 \pm 0,022$ | 0,974 | 0,975 |
| 100 (Referência) | 17,5 | $0,955 \pm 0,020$ | $0,958 \pm 0,015$ | 0,976 | 0,975 |

*Comparação de medianas entre múltiplas execuções:* com 20 experiências (4 execuções), mediana de `BalAcc = 0,974` e `macro-F1 = 0,974`, superando ligeiramente a mediana das 2 execuções com 100 experiências (`0,972` e `0,972`), com redução de **78,9% no tempo de treinamento** (3,7 h vs. 17,5 h). No teste em `WELL-00006_20170801063614.csv` (Classe 1), o modelo de 20 experiências estabilizou o alarme um pouco depois (~4.200 s vs. ~3.200 s), mas ainda dentro da fase transiente.

### 5.5 Experimento 6 — Coeficiente de Silhueta por Variável na Classe 1 (k-means + DTW)

| Variável Avaliada | Nº Ótimo de *Clusters* ($k$) | Melhor Coeficiente de Silhueta |
| :--- | :---: | :---: |
| `P-PDG` | 3 | 0,53 |
| `P-TPT` | 2 | 0,70 |
| **`T-TPT`** | **2** | **0,90** |
| `P-MON-CKP` | 2 | 0,69 |
| `T-JUS-CKP` | 2 | 0,84 |

Com `T-TPT` ($k=2$, Silhueta `0,90`), os dois *clusters* exibem assinaturas térmicas opostas (resfriamento vs. aquecimento) sem correlação com a origem (real vs. simulada).

*(Ressalva de extração: gráficos de evolução temporal dos sinais/alarmes nas Figs. 3.12, 4.3, 4.6, 4.7, 4.10, 4.12, 4.13, 4.15, 4.21, 4.22, 4.26, 4.27 e 4.28, bem como boxplots/curvas das Figs. 3.13, 4.19, 4.20 e 4.23–4.25, estão renderizados como imagens vetoriais/raster no PDF; seus valores numéricos principais e instâncias citadas foram extraídos fielmente das legendas, textos e tabelas.)*

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Armadilhas e Limitações Identificadas na Dissertação
1. **Ilusão de Métrica Causada por Instâncias Simuladas (Armadilha Crítica):** Métricas globais (`BalAcc = 0,976`) sobre o conjunto de teste padrão (misto real + simulado) **mascaram um desempenho ruim em instâncias reais** das classes com escassez de dados reais. Quando avaliado exclusivamente em instâncias reais (Exp. 4), o mesmo modelo obteve `BalAcc = 0,770` e falhou severamente na **Classe 1 (`0,117`)** e na **Classe 8 (`0,449`)**. Confiar em benchmarks agregados sem estratificar a avaliação por origem (`WELL` vs. `SIMULATED`) é uma armadilha grave em produção.
2. **Viés de Rótulo de Janela com Regime Permanente no Treino/Teste:** O MAIS não permitia facilmente treinar com regime permanente e testar *apenas* sem ele (cenário mais próximo da operação real, onde se busca o alarme *antes* da consolidação da falha). Excluir o regime permanente de todo o pipeline derrubou a detecção da Classe 8 e forçou a exclusão das Classes 3 e 4 (que só têm regime permanente no 3W v1.0.0).
3. **Confusão Sistemática entre Classe 0 (Normal) e Classe 4 (Instabilidade de Fluxo):** Concentrada em subconjuntos específicos de poços/eventos (3,87% dos eventos da Classe 0 e 11,90% dos eventos da Classe 4).
4. **Imprecisão na Fronteira Normal → Transiente na Classe 5:** Separar $n_N$ como Classe 9 expôs confusão (`2,3%`) entre a suposta faixa normal pré-falha e a Perda Rápida de Produtividade, indicando que os sinais já apresentam deriva precursora antes do *timestamp* anotado como início do transiente.
5. **Ausência de `T-TPT` / Heterogeneidade Intra-Classe na Classe 1:** A Classe 1 não é unimodal; tem pelo menos duas assinaturas térmicas opostas (`aquecimento` vs. `resfriamento` em `T-TPT`) ligadas à geometria do poço (horizontal/conificação vs. vertical/propriedades térmicas).
6. **Dependência do Repositório/Versão:** A pesquisa usou a v1.0.0 (que não contém eventos reais suficientes nas Classes 1, 6, 7 e 8) e excluiu completamente a Classe 7 e instâncias `DRAWN`.

### Lições Acionáveis para as 4 Camadas do *3W Well Copilot*
- **Camada 1 — Replay (1 Hz):**
  - Preservar metadados de origem (`WELL`, `SIMULATED`, `DRAWN`) e fases (`normal`, `transiente +100`, `falha permanente`) durante o *replay* para que o *benchmark* e a UI exibam separadamente a performance em dados reais vs. simulados.
  - Garantir que o *buffer* de *replay* suporte janelas de até **1.024 amostras (~17 min a 1 Hz)** para extração estatística + *wavelet* (ou 600 s para *baseline* puramente estatístico), e que respeite o particionamento estrito por **instância/poço** em qualquer validação offline.
- **Camada 2 — Motor de Detecção (LightGBM / TreeSHAP / ISA-18.2):**
  - **LightGBM + atributos combinados (estatísticos + *wavelets*):** validado como arquitetura de melhor compromisso entre baixa taxa de alarmes perdidos (`0,007` no conjunto misto) e velocidade de treino; usar **20 rodadas de otimização TPE** é suficiente (3,7 h vs. 17,5 h no MAIS), agilizando ciclos de retreinamento.
  - **Atenção ao critério de otimização e ISA-18.2:** otimizar por `BalAcc` minimiza **alarmes perdidos** (crítico de segurança), enquanto `F1-ponderada` reduz **falsos alarmes** (`0,014` vs. `0,017`) e antecipa a Classe 1, mas eleva alarmes perdidos nas Classes 2, 3 e 4. Um sistema aderente à **ISA-18.2** deve combinar a detecção sensível do modelo com lógica de persistência/histerese (como a "margem de predição" em janelas sucessivas observada pelo autor) para conter *chattering* especialmente entre Classe 0 e Classe 4, e entre Classe 5 e Classe 8.
  - **TreeSHAP + Bimodalidade da Classe 1:** ao explicar alertas de **Aumento Abrupto de BSW (Classe 1)** via TreeSHAP, esperar contribuições de `T-TPT` tanto em sentido positivo (aquecimento por conificação em poços horizontais) quanto negativo (resfriamento).
  - **Avaliação obrigatória segregada:** nunca liberar modelo em produção sem relatório separado `WELL-only` vs. `SIMULATED` e matriz de confusão de anomalias agrupadas (foco em FNR/alarmes perdidos).
- **Camada 3 — Agente RAG de SOPs:**
  - Enriquecer os *playbooks* e SOPs do agente com conhecimento físico documentado na dissertação:
    - Para **Classe 1 (BSW)**, orientar o operador a diferenciar poços horizontais (conificação de água aquecida de aquífero inferior $\rightarrow$ elevação de `T-TPT`) de cenários de resfriamento térmico, além de verificar causas (reservatório, integridade de *casing*, erosão/corrosão).
    - Para alertas alternando entre **Classe 5 e Classe 8** (8,7% de confusão no modelo referência) ou **Classe 0 e Classe 4**, instruir verificação cruzada de variáveis de pressão/temperatura ao longo do tempo e histórico recente do poço antes de intervenção drástica.
- **Camada 4 — UI de Sala de Controle:**
  - Adotar a visualização em **três faixas sincronizadas** utilizada nos "gráficos de alarme de evento" da dissertação: (1) evolução temporal dos sensores com sombreamento de fundo por regime (normal/verde, transiente/amarelo, falha/vermelho), (2) classe predita por janela ao longo do tempo e (3) **margem/confiança de predição** contínua (0 a 1), permitindo ao operador distinguir oscilações pontuais de alarmes consolidados na fase transiente.
  - Indicar explicitamente na UI quando o evento em *replay* for `SIMULATED` vs. `WELL` (real), evitando falsa percepção de robustez operacional.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: o PDF possui numeração pré-textual em algarismos romanos até a página 16 do PDF; a numeração arábica `1..86` inicia na página 17 do PDF. Abaixo listam-se as páginas reais do PDF e, entre parênteses, a numeração impressa.)*

- **Páginas 1–16 (Capa a xvi):** Capa, Folha de Rosto, Ficha Catalográfica, Agradecimentos, Resumo, Abstract, Sumário, Lista de Figuras, Lista de Tabelas e Lista de Abreviaturas.
- **Capítulo 1 — Introdução | Páginas 17–21 (p. 1–5):**
  - 1.1 Contextualização e Motivação (Tabela 1.1 com as 8 variáveis do 3W na p. 19 / p. 3; lista das 8 falhas)
  - 1.2 Objetivos e Contribuições; 1.3 Organização da Dissertação.
- **Capítulo 2 — Monitoramento de Poços de Petróleo | Páginas 22–43 (p. 6–27):**
  - 2.1 Monitoramento de Processo; 2.2 CBM (Processamento e Suporte à Decisão)
  - 2.3 O Conjunto de Dados 3W (Figura 2.1 de estágios, Tabela 2.1 de composição da v1.0.0 na p. 28 / p. 12, Desafios i–iv)
  - 2.4 Medidas de Desempenho (Acurácia, BalAcc, F1, Macro-F1, F1-ponderada, Coeficiente de Silhueta)
  - 2.5 Revisão Bibliográfica sobre 3W (Marins et al., Turan & Jaschke, Gatta et al., Machado-2022, Aranha et al., Machado-2024, Dias et al.)
  - 2.6 Plataforma MAIS (Figura 2.2 na p. 38 / p. 22; módulos, LGBM, GOSS/EFB, TPE)
  - 2.7 Revisão Bibliográfica sobre BSW (Yoshioka et al., efeitos térmicos); 2.8 Conclusões (Tabela 2.2 na p. 42 / p. 26).
- **Capítulo 3 — Análise Crítica da Base de Dados 3W | Páginas 44–62 (p. 28–46):**
  - 3.1 Organização do Experimento de Referência (Tabela 3.1–3.5, Figs. 3.1–3.3: reprodução de Dias et al., comparação Estatística vs. Wavelets vs. Combinada com e sem PCA, matrizes de confusão e anomalias agrupadas)
  - 3.2 Questões Orientadoras da Pesquisa e desenho dos Experimentos 1 a 6 (Tabelas 3.6–3.12, Figs. 3.4–3.14); 3.3 Conclusões.
- **Capítulo 4 — Resultados e Discussões | Páginas 63–93 (p. 47–77):**
  - 4.1 Experimento 1 — Separação de amostras normais pré-falha como Classe 9 (Tabelas 4.1–4.2, Figs. 4.1–4.3)
  - 4.2 Experimento 2 — Exclusão de amostras em regime permanente de falha (Tabelas 4.3–4.4, Figs. 4.4–4.7; análise de similaridade Classe 0 vs. Classe 4)
  - 4.3 Experimento 3 — Busca de hiperparâmetros com `F1-ponderada` (Tabelas 4.5–4.6, Figs. 4.8–4.10)
  - 4.4 Experimento 4 — Influência de instâncias simuladas (Tabelas 4.7–4.9, Figs. 4.11–4.15)
  - 4.5 Experimento 5 — Quantidade mínima de experiências TPE (Tabelas 4.10–4.11, Figs. 4.16–4.22)
  - 4.6 Experimento 6 — Agrupamento (`k-means` + DTW) e Silhueta na Classe 1 (Tabela 4.12, Figs. 4.23–4.28)
  - 4.7 Conclusões dos Resultados.
- **Capítulo 5 — Conclusões | Páginas 94–96 (p. 78–80):** Síntese das conclusões e recomendações para trabalhos futuros.
- **Referências Bibliográficas | Páginas 97–102 (p. 81–86):** 53 referências citadas.
