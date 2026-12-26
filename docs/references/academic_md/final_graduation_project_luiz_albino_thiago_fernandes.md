---
title: "Detecção de falhas em poços de petróleo: algoritmos para aprimorar a análise em sistema de elevação."
author: "Luiz Henrique Silva Albino; Thiago Ferrazin Fernandes"
advisor: "Prof. Dr. Flávio Vasconcelos da Silva"
year: 2023
institution: "Universidade Estadual de Campinas (UNICAMP) - Faculdade de Engenharia Química"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 77
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_luiz_albino_thiago_fernandes.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8, 101, 102, 105, 106, 107, 108]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["Regressão Logística Múltipla (Multinomial)", "K Vizinhos Mais Próximos (KNN)", "Floresta Aleatória (Random Forest)", "Máquinas de Vetores de Suporte (SVM - RBF)", "Perceptron Multicamadas (MLP)"]
relevant_project_layers: ["detection", "ui"]
---

# Detecção de falhas em poços de petróleo: algoritmos para aprimorar a análise em sistema de elevação.

**Ficha Técnica Resumida:**
- **Autores:** Luiz Henrique Silva Albino e Thiago Ferrazin Fernandes (TCC em Engenharia Química, FEQ/UNICAMP, 2023).
- **Orientador:** Prof. Dr. Flávio Vasconcelos da Silva.
- **Escopo:** Comparação empírica de 5 classificadores supervisionados aplicados à detecção multiclasse (normal `0`, transiente `10x`, falha `x`) por evento individual no **Petrobras 3W Dataset**, acompanhada do protótipo de aplicação web **DFPSE** (*Detecção de Falhas em Poços e Sistemas de Elevação*) em Python/Flask.

---

## 1. Problema, Escopo e Contribuição Central

O trabalho busca democratizar técnicas de Aprendizado de Máquina para Engenheiros de Processos e Segurança no monitoramento de sistemas de elevação artificial e escoamento de petróleo offshore (onde paradas não planejadas e sondas de intervenção custam até US$ 500.000/dia). Para isso:
1. Compara 5 modelos clássicos de classificação supervisionada (**Regressão Logística Múltipla**, **KNN**, **Random Forest**, **SVM** e **MLP**) em termos de acurácia, sensibilidade (*recall*), F1-Score, tempo de processamento e ocorrência de **falhas críticas** (confusão direta entre estado Normal `0` e Falha `x`, sem passar pelo transiente `10x`).
2. Desenvolve a interface web **DFPSE** em **Flask** (Python + HTML/JS) para seleção de evento, análise exploratória automatizada (*boxplots* e histogramas) e comparação visual de métricas e matrizes de confusão.

### Versão e Instâncias do 3W Utilizadas
- **Versão:** 3W Dataset v1 (repositório GitHub de Vargas, 2019 — UO-ES Petrobras, pastas `0` a `8`, dados a partir de 2017 em formato `.csv` lidos via `polars`).
- **Instâncias:** Concatena todos os arquivos presentes dentro da pasta de cada falha avaliada (não discrimina no treinamento entre instâncias reais `WELL`, `SIMULATED` e `DRAWN`).
- **Classes cobertas:** Avalia separadamente os **Eventos 1, 2, 5, 6, 7 e 8** em formulação ternária por pasta: `{0 (Normal), 10x (Transiente de Falha), x (Falha)}`. As falhas **tipo 3 e 4 foram excluídas** (p. 36) por não possuírem estados Normal e Transiente de Falha na mesma série para classificação supervisionada ternária.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Etapas e métodos de elevação (Seção 1.2, p. 15–18):** Descreve o transporte em 4 etapas (recuperação, elevação, coleta via *flowline* + *riser* e exportação) e os métodos de elevação artificial (Bombeamento Mecânico, *Gas Lift*, Bombeio por Cavidades Progressivas e *Plunger Lift*).
- **Instrumentação mapeada no 3W (Seção 3.1, p. 35):**
  - `P-PDG` [$\text{Pa}$]: Pressão do fluido no *Permanent Downhole Gauge* (fundo do poço, próximo ao reservatório).
  - `P-TPT` [$\text{Pa}$] e `T-TPT` [$^\circ\text{C}$]: Pressão e temperatura na Árvore de Natal Molhada (TPT).
  - `P-MON-CKP` [$\text{Pa}$] e `T-JUS-CKP` [$^\circ\text{C}$]: Pressão a montante e temperatura a jusante da válvula *Choke* de Produção (`CKP`, responsável pelo controle/isolamento na superfície).
  - `P-JUS-CKGL` [$\text{Pa}$], `T-JUS-CKGL` [$^\circ\text{C}$] e `QGL` [$\text{sm}^3/\text{s}$]: Pressão e temperatura a jusante da *Choke* de *Gas Lift* (`CKGL`) e vazão do gás de injeção.
- **Eventos de falha analisados:**
  - `1`: Aumento de BSW (razão água+sedimentos / líquido total).
  - `2`: Fechamento espúrio da DHSV (*Downhole Safety Valve*, válvula de segurança de subsuperfície).
  - `5`: Perda rápida de produtividade (aumento de perda de carga impedindo o produto de atingir a superfície).
  - `6`: Restrição rápida na CKP.
  - `7`: Incrustação (*scaling*) inorgânica na CKP.
  - `8`: Formação de hidrato cristalino na linha de produção (custo de desobstrução estimado em ~US$ 500 mil/dia).
- **Regime transiente (`10x`) vs. falha estacionária (`x`):** Os autores utilizam explicitamente o rótulo `10x` como classe intermediária, analisando nas matrizes de confusão a distinção entre erros "aceitáveis" (Normal $\leftrightarrow$ Transiente ou Transiente $\leftrightarrow$ Falha) e **erros críticos** (Normal `0` $\leftrightarrow$ Falha `x`).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Leitura e Limpeza (`read_3w` e `concatena_dataset`, Apêndice A.2, p. 61–63)
1. Leitura dos CSVs da pasta da falha via `polars.read_csv(..., low_memory=False)` e conversão para `pandas.DataFrame` com cast das colunas numéricas para `float64`.
2. **Remoção de colunas totalmente vazias:** `df.dropna(axis='columns', how='all')` — descarta sensores inteiramente ausentes por arquivo.
3. **Concatenação e remoção de linhas com qualquer `NaN`:** `dataset_concatenado.dropna(axis=0, how='any')` após concatenar os arquivos da pasta.
4. Descarte de `timestamp` e uso de `class` (cast `int`) como alvo; **nenhuma normalização ou escala** foi aplicada nos scripts do Apêndice B (`StandardScaler` é importado na p. 64/70, mas não é invocado no pipeline de treino/teste).
5. **Ausência de tratamento explícito** para sensores congelados (*frozen*) ou *outliers* antes do treino.

### 3.2 Janelamento e Estratégia de *Split* (Ponto Crítico!)
- **Sem janelamento temporal:** O pipeline opera **ponto a ponto (1 amostra = 1 instante 1 Hz)** usando diretamente o vetor instantâneo de sensores disponíveis na pasta, ignorando dependência temporal, derivadas ou estatísticas móveis.
- **Estratégia de *split* (e inconsistência texto vs. código):**
  - Na Seção 3.2 (p. 36), o texto declara **30% para treino e 70% para teste**, com subamostragem aleatória de **10% dos dados** (com *seed* fixa) para **SVM** e **MLP** devido ao custo computacional proibitivo.
  - No código da aplicação DFPSE (Apêndice B.1, p. 67), o `train_test_split` utiliza `test_size = 0.2, random_state = 123459` (80% treino / 20% teste) sem estratificação nem agrupamento por poço/arquivo.
  - **Vazamento de Dados (*Data Leakage*):** Como o `train_test_split` sorteia linhas individuais aleatoriamente sobre a série temporal contínua a 1 Hz concatenada, amostras vizinhas separadas por apenas 1 segundo caem simultaneamente no treino e no teste, inflando artificialmente o desempenho de métodos baseados em proximidade/partição local (`KNN` e `Random Forest`).

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Features
- Apenas as leituras instantâneas das variáveis de sensor que sobreviveram ao `dropna(axis='columns', how='all')` (subconjunto de `P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`). Nenhuma *feature* temporal, espectral ou derivada foi gerada.

### 4.2 Modelos e Hiperparâmetros (Seção 4 e Apêndice A/B)
Todos os modelos foram implementados em **Python 3.11.5** com **Scikit-Learn**, avaliados com média ponderada (`average='weighted'` para F1 e métricas globais):

1. **Regressão Logística Múltipla (`LogisticRegression`):**
   - `multi_class='multinomial'`, `solver='newton-cg'`, `max_iter=10000`, `class_weight=None`.
2. **K Vizinhos Mais Próximos (`KNeighborsClassifier`):**
   - `n_neighbors=5`, `weights='uniform'`, `algorithm='auto'`, `leaf_size=40` (sem otimização via `GridSearchCV`).
3. **Floresta Aleatória (`RandomForestClassifier`):**
   - `criterion='gini'`, `oob_score=True` (`n_estimators` padrão `100` da biblioteca).
4. **Máquinas de Vetores de Suporte (`SVC` / `libsvm`):**
   - `C=10`, `kernel='rbf'`, `gamma=0.3`, `degree=3` (treinado em amostra aleatória de 10% dos dados).
5. **Perceptron Multicamadas (`MLPClassifier`):**
   - Seção 4.5 (p. 47): `hidden_layer_sizes=(20, 20)`, `activation='relu'`, `solver='adam'`, `alpha=0.0001`, `random_state=None`, `max_iter=1000` (selecionado via `GridSearchCV`, treinado em 10% dos dados). *(Nota: no Apêndice B.1 p. 68 do protótipo Flask consta `hidden_layer_sizes=100, max_iter=200`.)*

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

Os resultados por evento (Tabelas 4.1 a 4.5, p. 39–47) reportam Acurácia (%), Sensibilidade ponderada (%), F1-Score ponderado (%) e Tempo de Processamento (s):

### 5.1 Desempenho por Modelo e Evento (100% dos dados para RegLog, KNN e RF; 10% dos dados para SVM e MLP)

| Modelo | Métrica | Evento 1 | Evento 2 | Evento 5 | Evento 6 | Evento 7 | Evento 8 | Média (Conclusão p. 52) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** | Acurácia / Sensib. (%) | 31,0 | 91,0 | 81,5 | 98,1 | 61,5 | 89,1 | ~75% |
| | F1 (%) | 36,9 | 90,1 | 78,8 | 98,0 | 46,8 | 86,2 | ~67% |
| | Tempo (s) | 1,2 | 31,5 | 184 | 8,0 | 1,2 | 889 | — |
| **KNN ($k=5$)** | Acurácia / Sensib. (%) | 96,5 | 99,9 | 93,0 | **100** | 99,4 | 99,5 | ~98% |
| | F1 (%) | 96,5 | 99,9 | 93,1 | **100** | 99,4 | 99,5 | ~98% |
| | Tempo (s) | 13,9 | 0,5 | 4,3 | 0,4 | 16,2 | 36,8 | **12 s** |
| **Random Forest** | Acurácia / Sensib. (%) | 95,9 | **100** | **93,4** | **100** | **100** | **99,9** | ~98% |
| | F1 (%) | 95,9 | **100** | **93,4** | **100** | **100** | **99,9** | ~98% |
| | Tempo (s) | 23,6 | 1,2 | 120 | 6,6 | 66,9 | 789 | — |
| **SVM (RBF, 10%)** | Acurácia / Sensib. (%) | 79,6 | 99,0 | 85,2 | 95,5 | 86,3 | 89,8 | ~89% |
| | F1 (%) | 79,0 | 99,0 | 82,1 | 95,3 | 83,8 | 86,8 | ~87% |
| | Tempo (s) | 24.291,0 | 3,0 | 1.917,1 | 9,4 | 4.102,0 | 472,9 | — |
| **MLP (10%)** | Acurácia / Sensib. (%) | 90,5 | 99,3 | 93,0 | 96,8 | 93,7 | 90,9 | ~93% |
| | F1 (%) | 90,5 | 99,3 | 92,5 | 96,7 | 93,7 | 89,14 | ~93% |
| | Tempo (s) | 1.270,4 | 25,9 | 21.070,4 | 10,9 | 249,9 | 184,0 | — |

*(Observações de fidelidade ao texto original: (a) No Resumo/Abstract p. 6–7, as médias de Random Forest e MLP aparecem trocadas/subestimadas como 93%/93% e 89%/87%, enquanto a Conclusão p. 52 reporta os valores corretos alinhados às Tabelas 4.1–4.5: RF 98%/98%, MLP 93%/93%, SVM 89%/87%; (b) Na Seção 4.2 p. 41, o texto cita "93% para o Evento 3", tratando-se de erro tipográfico para o Evento 5.)*

### 5.2 Análise de Falhas Críticas (Matrizes de Confusão, Figs. 4.1–4.5)
- **Regressão Logística:** Incapaz de generalizar fronteiras não lineares — no Evento 1 previu **0** amostras da classe transiente `101` e gerou **33.688 erros críticos** ($31.144 + 2.544$ entre `0` e `1`); no Evento 7 colapsou prevendo apenas `107`.
- **KNN:** Apenas **5 erros críticos** no Evento 5 (2 normais como falha, 3 falhas como normal) e zero nos Eventos 1, 2, 6, 7 e 8; maioria dos erros ocorre na fronteira `0` $\leftrightarrow$ `10x` ou `10x` $\leftrightarrow$ `x`.
- **Random Forest:** **Zero erros críticos** (`0` $\leftrightarrow$ `x`) nos Eventos 1, 2, 5, 6 e 7 (e 0 para Normal $\leftrightarrow$ Falha no Evento 8, Fig. 4.3f), atingindo 100% nos Eventos 2, 6 e 7 e 99,96% no Evento 8.
- **SVM e MLP:** Apesar da redução amostral para 10%, ambos sofreram com tempos proibitivos em eventos volumosos (SVM: ~6,75 h no Evento 1; MLP: ~5,85 h no Evento 5) e apresentaram erros críticos concentrados principalmente no **Evento 5** (SVM: 1.309 falhas/normais confundidas na Fig. 4.4c; MLP: 4.608 + 32 na Fig. 4.5c). No Evento 8 (SVM, Fig. 4.4f), o modelo falhou em prever qualquer amostra da classe `0`.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha Crítica de *Data Leakage* (`detection`):**
   - **O que evitar:** O *split* aleatório linha a linha (`train_test_split`) em séries 1 Hz misturadas faz com que o teste contenha instantes separados por 1 s do treino. Isso explica por que `KNN` e `Random Forest` pontuais atingiram 99–100% sem nenhuma engenharia temporal. No `3W Well Copilot`, o *split* **tem que ser agrupado por arquivo/poço/evento** (*GroupKFold* ou separação temporal estrita por instância) para medir generalização real entre poços inéditos.
2. **Problema do Classificador Binário/Ternário "Por Pasta" (`detection` / `ui`):**
   - Como os próprios autores reconhecem nos "Próximos Passos" (p. 53), treinar um modelo separado dentro de cada pasta assume que o operador *já sabe a priori* qual evento está ocorrendo! Um sistema operacional real exige **classificação multiclasse unificada (0..9 + transientes)** ou arquitetura hierárquica (anomalia $\to$ diagnóstico do tipo de evento).
3. **Ausência de Escalonamento para SVM / MLP / RegLog (`detection`):**
   - `StandardScaler` foi importado no código (Apêndice B.1), mas não aplicado antes do ajuste do `SVC`, `MLPClassifier` e `LogisticRegression`, agravando a instabilidade numérica e a convergência lenta (dado que `P-PDG` está na ordem de $10^7\text{ Pa}$ enquanto `T-TPT` e `QGL` estão em $10^1$–$10^{-1}$). Modelos baseados em árvores (como **LightGBM** / Random Forest) são invariantes à escala monotônica — uma vantagem prática enorme quando sensores operam em ordens de grandeza distintas.
4. **Remoção Agressiva de Colunas/Linhas com `NaN` (`replay` / `detection`):**
   - `dropna(axis=0, how='any')` após concatenar instâncias descarta grandes blocos de operação se um único sensor secundário (ex.: `P-JUS-CKGL` ou `T-JUS-CKGL` ausente em poços sem *gas lift*) tiver `NaN`. Em produção no `3W Well Copilot`, árvores com suporte nativo a *missing values* (LightGBM) + imputação controlada por janela evitam perder visibilidade do poço.
5. **Bug de Hardcoding e Interface na UI (`ui`):**
   - No código do DFPSE (Apêndice A/B), os rótulos da matriz de confusão estão *hardcoded* como `['Actual 0', 'Actual 8', 'Actual 108']` independentemente do evento escolhido! Ainda assim, a concepção da UI **DFPSE** valida o valor prático de integrar **seleção de evento + análise exploratória + matriz de confusão + hiperparâmetros** em uma interface amigável para engenheiros de processo.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Capítulo / Seção | Conteúdo | Páginas no Documento / PDF |
| :--- | :--- | :---: |
| Capa, Folha de Rosto, Resumo, Abstract, Listas e Sumário | Metadados (FEQ/UNICAMP, 2023), lista de figuras/tabelas/símbolos | 1–12 |
| Cap. 1: Introdução | Indústria 4.0, CPS, falhas em poços, elevação/escoamento (Fig. 1.1–1.2) e objetivos | 13–19 |
| Cap. 2: Revisão Bibliográfica e Fundamentação Teórica | Regressão Logística, Matriz de Confusão, ROC/AUC, KNN, Árvores/RF, SVM, MLP | 20–33 |
| Cap. 3: Metodologia | Estrutura do 3W Dataset (pastas 0–8, 10 colunas, exclusão de 3 e 4), modelos e DFPSE | 34–37 |
| Cap. 4: Resultados e Discussão | Tabelas 4.1–4.5, Matrizes de Confusão (Figs. 4.1–4.5) e telas do DFPSE (Figs. 4.6–4.9) | 38–51 |
| Cap. 5: Conclusão | Comparação consolidada, tempo de execução, falhas críticas e próximos passos | 52–53 |
| Referências Bibliográficas | Bibliografia (incl. Vargas, 2019; Andreolli, 2016; Géron, 2022) | 54–56 |
| Apêndice A | Funções Python de ML e rotinas `read_3w` / `concatena_dataset` | 57–63 |
| Apêndice B | Código completo da aplicação web Flask `DFPSE` | 64–77 |
