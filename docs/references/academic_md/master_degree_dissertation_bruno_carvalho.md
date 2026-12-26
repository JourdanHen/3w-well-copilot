---
title: "Evaluating machine learning techniques for detection of flow instability events in offshore oil wells"
author: "Bruno Guilherme Carvalho"
advisor: "Prof. Dr. Flávio M. Varejão (Supervisor); Dr. Ricardo E. V. Vargas (Co-supervisor)"
year: 2021
institution: "Universidade Federal do Espírito Santo (UFES) – Postgraduate Program in Computer Science"
degree_type: "master_dissertation"
original_language: "en"
page_count: 59
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_bruno_carvalho.pdf"
classes_3w_covered: [0, 4]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
models_evaluated: ["Random Forest (RF)", "Support Vector Machine (SVM)", "Multilayer Perceptron (MLP)", "k-Nearest Neighbors (kNN / 1NN)", "Linear Discriminant Analysis (LDA)", "Quadratic Discriminant Analysis (QDA)", "Gaussian Naive Bayes (GNB)", "Adaptive Boosting (AdaBoost)", "Extreme Learning Machine (ELM)", "Zero Rule (ZR)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Evaluating machine learning techniques for detection of flow instability events in offshore oil wells

- **Autor:** Bruno Guilherme Carvalho (engenheiro da Petrobras)
- **Orientação:** Prof. Dr. Flávio M. Varejão (UFES) e Dr. Ricardo E. V. Vargas (Petrobras) — banca com Prof. Dr. Celso J. Munaro e Prof. Dr. Ricardo M. Salgado
- **Instituição / Grau:** Dissertação de Mestrado em Ciência da Computação — UFES (aprovada em 04/10/2021)
- **Extensão:** 59 páginas (idioma original: inglês)
- **Repositório citado:** `https://github.com/bgcarvalho/ufes-masters-degree-experiments`

---

## 1. Problema, Escopo e Contribuição Central

A dissertação foca exclusivamente na detecção e classificação do evento **Classe 4 (*Flow Instability* — Instabilidade de Fluxo / golfadas)** no **Petrobras 3W Dataset (v1.0, Vargas et al., 2019)**, utilizando **apenas instâncias reais (`WELL`)**.

**Contribuição Metodológica Central — Eliminação do Viés de Similaridade (*Well Split*):**
O autor demonstra que os trabalhos anteriores sobre o 3W (como Marins et al., 2021; Turan & Jäschke, 2021) dividiam janelas/padrões aleatoriamente em *k-fold* tradicional (*equal split*), fazendo com que amostras do **mesmo poço** aparecessem simultaneamente no treino e no teste. Isso inflava artificialmente a acurácia e o F1-macro para $>0{,}99$. Ao propor o **split por poço (*well split*)** e **validação cruzada aninhada (*nested cross-validation*) por poço**, o autor obtém uma estimativa realista de generalização para um poço inédito e mostra que:
1. O *grid search* isolado não resolve a queda de generalização entre poços distintos.
2. A **seleção de atributos via Algoritmo Genético (GA)** mitiga o fenômeno de Hughes (*curse of dimensionality*), reduzindo em $>70\%$ o número de features e elevando o F1-macro realista para $>0{,}74$–$0{,}78$ mesmo sem vazamento de dados entre poços.

**Formulações binárias avaliadas:**
- **Caso A:** Operação normal (`0`) vs. Instabilidade de fluxo (`4`).
- **Caso B:** Operação normal (`0`) + **todos os outros eventos anômalos** (`1, 2, 3, 5, 6, 7`, incluindo períodos normal, transiente e estacionário) vs. Instabilidade de fluxo (`4`). *(A Classe 8 foi eliminada na limpeza por ter 100% de `T-JUS-CKP` ausente nas 91.091 observações reais).*

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Origem física da instabilidade de fluxo:** Em instalações *offshore* com longas linhas submarinas horizontais, lâmina d'água profunda, gradientes térmicos e batimetria descendente, a perda de carga ao longo da linha de produção provoca mudança de fase (líquido $\to$ gás). O aumento da razão gás-líquido gera oscilações hidrodinâmicas (**fluxo em golfadas / *plug flow***), que tendem a evoluir para **intermitência severa (*slug flow*, Classe 3)** caso não sejam mitigadas.
- **Sinais nos sensores:** A Classe 4 não apresenta saltos abruptos fora da faixa operacional nem periodicidade rígida (diferente da Classe 3). Caracteriza-se por oscilações não periódicas de maior amplitude em torno de valores operacionais toleráveis (ilustrado na Fig. 3 para o `WELL-00001` comparando `P-MON-CKP` e `T-JUS-CKP` entre `2017-02-19` normal e `2017-03-16` instável).
- **Particularidade no 3W:** Todas as **344 instâncias** da Classe 4 são **reais** e **contêm apenas amostras em regime permanente de falha** (sem segmento inicial normal nem segmento transiente `+100` rotulado), pois a transição suave dificulta demarcação manual ou simulação confiável no OLGA.
- **Sensores utilizados (5 de 8):** `P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP` e `T-JUS-CKP`. As três variáveis de *gas-lift* (`P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`) foram descartadas pela alta taxa de valores ausentes.
- **Descoberta física de relevância de sensores (Seção 5.3.2.2):** Embora 60% das 55 features originais fossem de pressão (3 de 5 sensores), após seleção de atributos **71% das features selecionadas são baseadas em pressão**. O sensor de plataforma **`P-MON-CKP`** foi o mais selecionado (165 aparições em 589 totais), seguido por `P-PDG`. Já `T-JUS-CKP` (embora fisicamente próxima a `P-MON-CKP`) foi a menos selecionada (80 aparições). Isso confirma que a instabilidade de fluxo é governada predominantemente pela **dinâmica de pressão na cabeça/choke de produção**.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

1. **Remoção de colunas e linhas com `NaN`:**
   - Descarte das 3 colunas de *gas-lift*.
   - Descarte linha a linha (*row-wise*) de qualquer observação com valor ausente (evitando ruído de imputação *forward-fill* ou média).
   - Impacto nas instâncias reais: removeu **14,8%** (1.472.177 obs.) da Classe 0; apenas **0,07%** (1.806 de 2.462.076 obs.) da Classe 4; **86,7%** da Classe 2; **100%** da Classe 8 (91.091 obs., por `T-JUS-CKP` totalmente ausente); 0% das Classes 1, 5 e 6; 719 obs. da Classe 3; 362 obs. da Classe 7.
2. **Distribuição real por poço (Tabela 3 — 21 poços `00001` a `00021`):**
   - Os poços com maior volume de Classe 0 e Classe 4 usados nos 5 folds do *well split* são **`#1`, `#2`, `#4`, `#5` e `#7`** (além de poços `#6`, `#8`, `#10`, `#14` etc. distribuídos nos folds).
3. **Janelamento deslizante:** Janela fixa de **900 amostras (15 minutos a 1 Hz)**, adotada a partir da referência empírica de Vargas et al. (2019) para a Classe 4.
4. **Embaralhamento e Normalização Z-score:**
   - *Shuffling* aplicado **após** a extração de características das janelas.
   - Padronização $x^z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$ ajustada **exclusivamente nos dados de treino** de cada fold e aplicada ao teste.
5. **Estratégias de Validação Cruzada (Tabela 4):**
   - **Traditional Split (5-fold igual):** Padrões misturados entre poços (baseline com viés de similaridade).
   - **Well Split (5-fold por poço):** Cada fold de teste contém padrões de um poço específico (ex.: Teste Fold 1: 1.874 neg / 289 pos no Caso A; Fold 2: 4.064 / 896; Fold 3: 94 / 339; Fold 4: 1.087 / 300; Fold 5: 14 / 78).
   - **Nested Cross-Validation por poço:** Loop externo de 5 folds por poço (teste) + loop interno de 4 folds por poço (seleção de hiperparâmetros / features), evitando otimismo na seleção de atributos.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Conjuntos de Features Extraídas por Janela (900 s)
- **Conjunto Base (30 features = 6 × 5 sensores):** `max`, `min`, `mean`, `median`, `std` (desvio padrão), `var` (variância).
- **Conjunto Estendido (55 features = 11 × 5 sensores):** os 6 anteriores + `percentile 25%`, `percentile 75%`, `skewness`, `kurtosis`, `sample entropy` (implementados com `numpy` e `Cython`).

### 4.2 Classificadores Avaliados e Hiperparâmetros (Grid Search, Tabela 5)
- **Experimento inicial (sem tuning):** `1NN`, `LDA`, `QDA`, `GNB`, `RF` (default) e `ZR` (*Zero Rule*).
- **Grid Search (Nested CV):**
  - `AdaBoost`: `n_estimators` $[5, 25, 50, 75, 100, 250, 500]$, `algorithm` `[SAMME, SAMME.R]`.
  - `ELM`: `neurons` `[null, 50, 100, 250, 500, 1000, 2500]`, `activation` `[tanh, sigmoid]`.
  - `KNN`: `n_neighbors` $[1, 3, 5, 7, 10, 15]$.
  - `MLP`: `hidden_layer_size` $[64, 100, 256, 512]$, `max_iter` $[100, 200, 500]$.
  - `RF`: `max_features` `[auto, 1, 2, 4, 6, 8]`, `n_estimators` $[100, 25, 50, 250]$.
  - `SVM`: `gamma` $[0.001, 0.01, 0.1]$, `C` $[0.001, 0.01, 0.1, 1.0]$.

### 4.3 Algoritmos de Seleção de Atributos (sobre RF nas 55 features)
1. **SFS-F e SFS-B:** *Sequential Feature Selection* Forward e Backward (`sklearn`, varrendo de 1 a 55 features sem critério de parada precoce).
2. **HRW (*Hybrid Ranking Wrapper* — Boldt et al., 2015):** Ordena features por **ANOVA**, **Mutual Information (MI)** ou **RF univariado**; adiciona sequencialmente usando fator de exploração `0.99`; se ultrapassar `max_features = 11` (20% de 55), aplica SFS-Backward.
3. **Algoritmo Genético (GA customizado):** População = `100`, cromossomo binário de tamanho `55`, `200` gerações, *crossover* em ponto único (`99%` da população), mutação *bit-flip* (`1%`), elitismo (`2` melhores indivíduos), função *fitness* $f(s) = 1 - F_1^s$ (F1-macro médio dos folds internos).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

A métrica principal é o **F1-Macro**: $F_1 = \frac{F_{1P} + F_{1N}}{2}$ (trata classe positiva e negativa com igual peso, mitigando desbalanceamento).

### 5.1 Experimento Inicial: Traditional Split vs. Well Split (30 features, Tabela 6)

| CV Strategy | Classificador | Caso A: F1-Macro | Caso A: Acurácia | Caso B: F1-Macro | Caso B: Acurácia |
|---|---|---:|---:|---:|---:|
| 5-fold igual | `RF` | **0,9928 ± 0,0017** | **0,9950 ± 0,0012** | **0,9929 ± 0,0024** | **0,9954 ± 0,0015** |
| 5-fold igual | `1NN` | 0,9864 ± 0,0026 | 0,9905 ± 0,0018 | 0,9848 ± 0,0047 | 0,9902 ± 0,0030 |
| 5-fold igual | `QDA` | 0,9480 ± 0,0463 | 0,9608 ± 0,0384 | 0,8680 ± 0,0554 | 0,9000 ± 0,0483 |
| 5-fold igual | `LDA` | 0,9351 ± 0,0048 | 0,9568 ± 0,0031 | 0,8657 ± 0,0134 | 0,9226 ± 0,0069 |
| 5-fold igual | `GNB` | 0,8518 ± 0,0293 | 0,9001 ± 0,0372 | 0,8033 ± 0,0721 | 0,8536 ± 0,0814 |
| **5-fold por poço** | `QDA` | **0,6716 ± 0,2644** | 0,8665 ± 0,1266 | 0,2896 ± 0,1957 | 0,4771 ± 0,3567 |
| **5-fold por poço** | `RF` | 0,6434 ± 0,2326 | **0,8742 ± 0,0785** | 0,5219 ± 0,3108 | 0,7290 ± 0,3312 |
| **5-fold por poço** | `LDA` | 0,5069 ± 0,2966 | 0,7399 ± 0,3020 | **0,6806 ± 0,3385** | 0,7909 ± 0,3152 |
| **5-fold por poço** | `1NN` | 0,5669 ± 0,2533 | 0,7728 ± 0,2300 | 0,5747 ± 0,2368 | **0,8186 ± 0,1601** |
| **5-fold por poço** | `ZR` | 0,3329 ± 0,1632 | 0,5677 ± 0,3517 | 0,3350 ± 0,1617 | 0,5718 ± 0,3502 |

### 5.2 Grid Search com Nested CV por Poço (30 features, Tabela 7)
- **Caso A (F1 médio):** `SVM` (**0,6720**), `RF` (0,6516), `MLP` (0,6237), `KNN` (0,5446), `ADA` (0,4400), `ELM` (0,3575).
- **Caso B (F1 médio):** `SVM` (**0,6664**), `MLP` (0,6250), `KNN` (0,5811), `RF` (0,5435), `ELM` (0,5086), `ADA` (0,4024).
- Forte heterogeneidade entre poços: no Poço `#5`, vários modelos atingiram `F1 > 0,97`, enquanto no Poço `#7` quase todos ficaram estagnados em `F1 = 0,4588` (Caso A) ou `0,1321` (Caso B).

### 5.3 Seleção de Atributos: CV Simples vs. Nested CV por Poço (55 features $\to$ subconjunto, RF, Tabelas 9–11)

| Método | Caso A: NoF (CV) | Caso A: F1 (CV) | Caso A: NoF (Nested) | Caso A: F1 (Nested) | Caso B: NoF (CV) | Caso B: F1 (CV) | Caso B: NoF (Nested) | Caso B: F1 (Nested) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref. (30 feat, RF default) | 30 | 0,6434 | 30 | 0,6434 | 30 | 0,5219 | 30 | 0,5219 |
| Grid Search (30 feat) | 30 | 0,6516 | 30 | 0,6516 | 30 | 0,5435 | 30 | 0,5435 |
| Todas as 55 features | 55 | 0,5878 | 55 | 0,5878 | 55 | 0,5204 | 55 | 0,5204 |
| HRW-ANOVA | 21 | 0,6294 | 11,0 | 0,4901 | 7 | 0,6139 | 9,6 | 0,4650 |
| HRW-MI | 12 | 0,7127 | 10,4 | 0,5139 | 12 | 0,5271 | 9,0 | 0,4073 |
| HRW-RF | 13 | 0,8485 | 9,0 | 0,6627 | 6 | 0,7571 | 6,6 | 0,5519 |
| SFS Forward | 15 | 0,8724 | 15,2 | 0,7070 | **5** | **0,7886** | 8,2 | 0,3947 |
| SFS Backward | **6** | 0,8644 | **5,6** | 0,6411 | 4 | 0,6932 | **5,0** | 0,3930 |
| **Genetic Algorithm (GA)** | **8** | **0,9117** | **14,8** | **0,7860** | 11 | 0,7576 | **12,2** | **0,7429** |

*Desempenho por poço do GA em Nested CV (Tabela 9):*
- Caso A: Poço `#1 = 0,8210`, `#2 = 0,7118`, `#4 = 0,8195`, `#5 = 0,7345`, `#7 = 0,8433` (**Média = 0,7860**).
- Caso B: Poço `#1 = 0,7696`, `#2 = 0,7654`, `#4 = 0,6873`, `#5 = 0,6391`, `#7 = 0,8530` (**Média = 0,7429**).

### 5.4 Importância de Atributos e Sensores (589 seleções em 3.300 possíveis no Nested CV, Tabela 12 & Figs. 11–12)
- **Frequência por função estatística:** `sample entropy` (83), `std` (73), `var` (67), `kurtosis` (58), `max` (51), `min` (50), `percentile 25%` (50), `median` (49), `skewness` (47), `percentile 75%` (35), `mean` (26).
- **Análise crítica:** Embora `sample entropy` tenha tido a maior contagem absoluta (puxada pelo HRW-ANOVA e casos específicos), **`std` e `var` (especialmente de `P-MON-CKP`) foram consistentes em todos os algoritmos e associados aos melhores F1** (ex.: em `P-MON-CKP`, `std` = 27, `var` = 33; no Caso B, algoritmos selecionaram `std` OU `var` exclusivamente em 19 de 30 folds, reconhecendo sua redundância). A **média (`mean`) foi a menos útil** (26 seleções).
- **Frequência por sensor:** `P-MON-CKP` (**165** — sensor de plataforma, fácil manutenção), seguido por `P-PDG`, `P-TPT`, `T-TPT`, e por último `T-JUS-CKP` (**80**).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Regra de Ouro Anti-Leakage (`detection`):** **NUNCA avaliar o LightGBM do Copilot com `KFold` aleatório por janela.** Como provado na Tabela 6, o `RF` cai de `0,9929` (split igual) para `0,5219` (split por poço no Caso B). Nosso protocolo de validação e relatório de métricas no Copilot deve usar **GroupKFold / Leave-One-Well-Out por `well_id`** (e Nested CV para *tuning*/seleção de atributos) para refletir a capacidade real de generalização em um poço novo durante o *replay*.
2. **Maldição da Dimensionalidade e Feature Selection (`detection`):** Passar cegamente de 30 para 55 features derrubou o F1 base do RF (de `0,6434` para `0,5878` no Caso A). O ganho veio apenas após seleção agressiva (redução de $>70\%$, ficando em ~12–15 features via GA). **Lição:** Ao expandir features de janela para LightGBM (especialmente adicionando entropia, curtose, assimetria), validar se a remoção de redundâncias (`var` vs `std`, `T-JUS-CKP`) melhora o F1 inter-poços via *feature importance* / TreeSHAP.
3. **Padrão Físico da Classe 4 (`detection` & `ui`):** Para *Flow Instability* (e falhas oscilatórias), **média (`mean`) é péssimo discriminador**, enquanto **variância / desvio padrão e entropia amostral da pressão a montante do choke (`P-MON-CKP`)** capturam a assinatura das golfadas. Na UI e no TreeSHAP, destacar explicitamente a variabilidade de `P-MON-CKP` em janelas de 15 min (900 s) ajuda o operador a enxergar oscilações antes que evoluam para *slug flow* (Classe 3).
4. **Cuidado com `NaN` em `T-JUS-CKP` (`replay`):** Descartar linhas com qualquer `NaN` eliminou **100% da Classe 8** e **86,7% da Classe 2**. Em um classificador multiclasse (Classes 0–9), **não devemos fazer dropna() row-wise cego**, pois apagaríamos classes inteiras! O Copilot deve usar tratamento nativo de `NaN` do LightGBM e indicadores de qualidade/disponibilidade de sensor por janela.
5. **Limitação de Escopo:** Apenas uma semente (*single seed*) foi usada nos algoritmos estocásticos e não foram executados testes de hipótese estatística entre algoritmos; ademais, apenas dados reais foram usados (o que explica a ausência de classe 8 e o baixo volume em algumas classes).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Páginas (PDF) | Conteúdo Principal |
|---|---:|---|
| Pré-textuais (Resumo, Abstract, Listas, Sumário) | 1–12 | Aprovação, resumos PT/EN, 12 figuras, 12 tabelas e siglas |
| **Cap. 1 – Introduction** | 13–15 | Motivação econômica offshore (Jubarte 15.453 bbl/d, custo de sonda USD 136k–160k/dia), metodologia e 3 contribuições principais |
| **Cap. 2 – Flow instability in offshore oil wells** | 16–21 | Sistema submarino (Fig. 1), padrões multifásicos (Fig. 2), 3W dataset (Tabelas 1–2, Fig. 3), crítica ao viés de trabalhos prévios |
| **Cap. 3 – Machine learning and fault detection** | 22–33 | Workflow ML (Fig. 4), fenômeno de Hughes (Fig. 5), F1-macro (Eq. 3.5), Nested CV (Fig. 6), 9 classificadores, SFS/HRW/GA (Fig. 8) |
| **Cap. 4 – Flow instability detection based on ML** | 34–40 | Limpeza de `NaN`, janela 900 s, 30 vs 55 features, z-score (Eq. 4.1), contagem por poço (Tabela 3), well split (Tabela 4), grid (Tabela 5), pseudocódigos HRW e GA |
| **Cap. 5 – Experimental results** | 41–50 | Resultados iniciais (Tabela 6), Grid Search (Tabela 7), SFS/HRW/GA em CV e Nested CV (Tabelas 8–11, Figs. 9–10), importância de features e sensores (Tabela 12, Figs. 11–12) |
| **Cap. 6 – Conclusion & Bibliography** | 51–59 | Síntese, direções futuras (Bayesian optimization, Deep Learning) e 49 referências |
