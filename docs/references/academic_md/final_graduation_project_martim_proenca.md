---
title: "Modelos de Aprendizado de Máquina Aplicados à Detecção de Anomalias em Poços Produtores de Petróleo"
author: "Martim Gallo Proença"
advisor: "Prof. Dr. Leandro Coelho"
year: 2022
institution: "Universidade Federal do Paraná (UFPR) — Departamento de Engenharia Elétrica, Setor de Tecnologia"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 31
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_martim_proenca.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8]
variables_3w_used: ["Variáveis multivariadas de pressão e temperatura do 3W Dataset (sem listagem nominal explícita no corpo textual dos experimentos; apenas P-CKGL e T-CKGL são citadas nominalmente ao revisar Turan & Jaschke, 2021)"]
models_evaluated: ["Isolation Forest (IF)", "Local Outlier Factor (LOF / LOC)", "Feature Bagging Ensemble (IF)", "Feature Bagging Ensemble (LOC)"]
relevant_project_layers: ["detection", "replay"]
---

# Modelos de Aprendizado de Máquina Aplicados à Detecção de Anomalias em Poços Produtores de Petróleo

**Ficha Técnica Resumida:** Trabalho de Conclusão de Curso (Bacharelado em Engenharia Elétrica, UFPR, Curitiba, aprovado em 22 de setembro de 2022 por banca composta por Prof. Dr. Leandro Coelho, Prof. Dr. Luis Henrique Assumpção Lolis e Prof. Dr. Ândrei Camponogara). O trabalho investiga o segundo benchmark (detecção de anomalias por aprendizagem de classe única) proposto por Vargas (2019) no Petrobras 3W Dataset, comparando os classificadores base *Isolation Forest* (IF) e *Local Outlier Factor* (chamado de `LOC` pelo autor e `LOF` na literatura citada), uma estratégia alternativa de amostragem com `tsfresh.roll_time_series`, a inclusão de 100 colunas de atraso (*lags*) e *ensembles* por *Feature Bagging* (de 2 a 25 modelos base otimizados via *Grid Search*).

> **Nota de Fidelidade de Extração:** No PDF original (31 páginas), a página 3 não possui texto extraível, e as **Tabelas 1 a 7** (páginas 13, 27 e 28) estão embutidas como imagens, não sendo recuperadas na camada `page_text`. Todos os valores numéricos reportados abaixo refletem estritamente o que consta de forma explícita no texto corrido do trabalho, sem extrapolação das células não extraídas.

---

## 1. Problema, Escopo e Contribuição Central

- **Problema abordado:** Detecção não supervisionada (classe única / *one-class*) de anomalias em séries temporais multivariadas (MTS) de pressão e temperatura provenientes de poços produtores de petróleo, visando identificar padrões destoantes de forma antecipada para prevenir ou mitigar impactos operacionais.
- **Versão e estrutura do 3W Dataset utilizada:** Versão original disponibilizada por Vargas (2019) no repositório `ricardovvargas/3w_dataset` (citado com acesso em 25 de janeiro de 2022). As pastas são organizadas de `0` a `8` conforme o tipo de anomalia (sendo `0` a ausência de anomalia / operação normal), e os arquivos `.csv` identificam no nome o poço de origem e a natureza da série:
  - `real`: dados reais de sensores instalados nos poços petrolíferos;
  - `simulated`: séries geradas por simuladores computacionais;
  - `drawn`: séries desenhadas à mão por especialistas e digitalizadas.
- **Escopo do benchmark (Vargas, 2019):**
  - São utilizadas **apenas instâncias `real`** das classes de anomalia que possuem períodos normais $\ge 20\text{ minutos}$ (classes **`1, 2, 5, 6, 7 e 8`**). Instâncias `simulated` e `drawn`, bem como classes sem esse requisito (como `3` e `4` no protocolo de detecção citado), ficam fora da avaliação do benchmark.
  - Em cada rodada (número de rodadas igual ao número de instâncias elegíveis), treino e validação usam amostras extraídas de **apenas uma instância** (modelo específico por poço/instância).
- **Contribuições centrais do TCC:**
  1. Consolidação e categorização da literatura baseada em Vargas (2019) separando estudos que seguiram rigorosamente o benchmark oficial daqueles com protocolos próprios.
  2. Proposição de uma **amostragem alternativa** usando `roll_time_series` da biblioteca `tsfresh` para contornar redundâncias de checagem do código original de Vargas (2019) que descartavam parte dos dados úteis.
  3. Avaliação sistemática de **ensembles por *Feature Bagging*** (de $n = 1$ até $25$ modelos base com votação majoritária) sobre IF e LOC, com e sem **100 colunas de atraso** (*lags* inspirados em Nascimento, 2021).
  4. Demonstração de que a amostragem alternativa elevou o F1-Score do *Isolation Forest* em cerca de **13%** (eliminando a vantagem histórica do LOC sobre o IF), enquanto o *Feature Bagging* e os 100 atrasos combinados à nova amostragem não elevaram o F1-Score máximo atingível frente ao modelo base otimizado de Júnior et al. (2020).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

O trabalho aborda a física do processo sob a ótica de séries temporais multivariadas de sensores de **pressão e temperatura** distribuídos em diferentes pontos da coluna e plataforma de extração petrolífera:

- **Estrutura de rótulos por observação:** Cada MTS possui uma coluna univariada de rótulo que segmenta as observações em três regimes operacionais:
  1. **Normal** (classe 0 / estado saudável de referência);
  2. **Transiente** (período de transição entre operação normal e falha estabelecida; código `+100` no 3W);
  3. **Estado Estável de Anomalia** (*steady state* da falha).
- **Tratamento de regimes na amostragem (Seção 3.5):**
  - Cada janela amostrada contém **exclusivamente observações normais ou exclusivamente observações anômalas** (sem mistura de rótulos dentro da janela).
  - Nos **estados estáveis de anomalia**, as **primeiras observações** foram privilegiadas na amostragem para os conjuntos de validação, buscando refletir a detecção precoce no início da manifestação anômala.
- **Sensores e classes:**
  - A **Tabela 1** (p. 13, embutida como imagem) apresenta os códigos das anomalias 0–8 e suas descrições segundo Vargas (2019).
  - No texto corrido, não há detalhamento físico individual por classe de anomalia (1, 2, 5, 6, 7, 8) nem listagem nominal completa das variáveis de pressão/temperatura; apenas na revisão de literatura (Seção 2.5.2) mencionam-se explicitamente as variáveis `P-CKGL` e `T-CKGL` (eliminadas por Turan & Jaschke, 2021) e o foco exclusivo na classe `4` (instabilidade de fluxo) em Carvalho (2021).
  - Como critério de integridade de sensores no pré-processamento, janelas com variáveis estáticas (desvio padrão $< 1\%$) ou excesso de dados faltantes ($> 10\%$) são descartadas.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

O pipeline implementado em Python no Google Colaboratory (com dados no Google Drive e adaptações de compatibilidade para versões mais recentes de `scikit-learn` e `tsfresh` sobre o código base de Vargas, 2019) segue as etapas:

1. **Filtragem de instâncias (Regras do Benchmark, Seção 2.2):**
   - Seleção exclusiva de arquivos `.csv` de origem `real` nos diretórios das classes `1, 2, 5, 6, 7 e 8` que possuam $\ge 20\text{ minutos}$ de operação normal.
   - Treinamento e validação isolados **por instância** (uma rodada por instância qualificada).
2. **Amostragem por Janela Deslizante (Duas Abordagens):**
   - **Amostragem Padrão (Vargas, 2019):** Segue a lógica original do benchmark. Segundo o autor, devido a redundâncias na lógica de checagem das regras do código original, nem todos os dados disponíveis são aproveitados, gerando poucas amostras de treino. (Na revisão de Júnior et al., 2020, cita-se janela deslizante com geração de até 15 amostras de 180 observações cada).
   - **Amostragem Alternativa (Proposta do TCC):** Utiliza a função `roll_time_series` da biblioteca `tsfresh` sobre a janela deslizante para ampliar o número de amostras de treino e teste extraídas de cada instância, mantendo amostras puras (somente normais ou somente anômalas) e priorizando as primeiras observações nos estados estáveis de anomalia.
3. **Adição de Atrasos (*Lags*):**
   - Testada versão sem atrasos e versão com criação de **100 colunas de atraso** (*lags* $t-1, t-2, \dots, t-100$) sobre cada variável da série antes da extração estatística (inspirada em Nascimento, 2021).
4. **Limpeza de Dados Faltantes e Sensores Congelados:**
   - Amostras cujas variáveis apresentavam **mais de 10% de valores ausentes (`NaN`)** foram **descartadas**.
   - Amostras cujas variáveis estavam **estáticas/congeladas** (**desvio padrão menor que 1%**) foram **descartadas**.
   - Valores ausentes remanescentes (nos casos $\le 10\%$) foram **imputados com `0`**.
5. **Normalização:**
   - Após a extração das estatísticas por janela, os atributos foram padronizados (*Standard Scaling*) para **média zero ($\mu = 0$) e variância unitária ($\sigma^2 = 1$)**, reduzindo o efeito das diferenças de escala entre variáveis.
6. **Divisão Treino/Teste e Prevenção de *Data Leakage*:**
   - **Split:** **60% treino / 40% teste** (proporção `0.6`, conforme Vargas, 2019).
   - **Aprendizagem One-Class:** O conjunto de treinamento recebe **apenas amostras negativas (normais)**. O conjunto de validação/teste recebe o restante das amostras normais **balanceado** com o mesmo número de amostras positivas (anômalas) — todas as amostras positivas são alocadas exclusivamente para validação/teste.
   - **Isolamento por instância:** Como cada rodada treina e testa dentro de uma única instância, não há mistura entre poços distintos (embora o autor note na revisão de Carvalho, 2021 que *splits* por poço de origem derrubam drasticamente o F1 em cenários supervisionados).

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Features Extraídas por Janela
Sobre cada janela das séries temporais (e sobre suas respectivas colunas de atraso nos experimentos com *lags*), foram extraídas **7 estatísticas descritivas** por variável:
1. **Mediana**
2. **Média**
3. **Desvio padrão**
4. **Variância**
5. **Raiz quadrada média (RMS)**
6. **Máximo**
7. **Mínimo**

*(Com 100 atrasos por variável, o espaço de features cresce proporcionalmente em $101\times$ antes do cálculo das 7 estatísticas, aumentando fortemente a dimensionalidade.)*

### 4.2 Modelos e Técnicas Avaliadas
- **Isolation Forest (IF):** Algoritmo não supervisionado baseado em árvores de particionamento aleatório recursivo; observações anômalas tendem a ser isoladas com menor número de partições (caminhos mais curtos na árvore).
- **Local Outlier Factor (LOF / `LOC`):** Algoritmo baseado em densidade local; compara a distância de um ponto $A$ aos seus $k$-vizinhos com as densidades locais desses vizinhos, classificando como anomalia pontos em regiões de baixa densidade relativa.
- **Hiperparâmetros base:** Adotados os hiperparâmetros já otimizados por Júnior et al. (2020) via `ParameterGrid` do `scikit-learn` (os valores numéricos específicos dos hiperparâmetros internos de IF e LOC não são listados no texto).
- **Ensemble por *Feature Bagging*:**
  - *Bootstrapping* de atributos: amostragem aleatória **sem substituição** de $X$ colunas (*features*) repetida $N$ vezes, gerando $N$ subconjuntos distintos e $N$ classificadores base independentes.
  - *Aggregation*: cada amostra recebe $N$ predições e a decisão final é dada por **voto majoritário**.
  - **Grid Search do Ensemble:** Busca exaustiva variando o número de modelos base $n \in [1, 25]$.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

As métricas adotadas pelo benchmark de Vargas (2019) são calculadas por instância e agregadas em **média $\pm$ desvio padrão** entre todas as rodadas:

$$\text{Precisão } (P) = \frac{TP}{TP + FP}, \qquad \text{Sensibilidade } (S) = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot P \cdot S}{P + S}$$

### 5.1 Resultados da Literatura Reportados no Benchmark (Baseline de Comparação)

| Estudo / Referência | Abordagem / Pré-processamento | Modelo | F1-Score Médio $\pm$ DP |
| :--- | :--- | :--- | :--- |
| Vargas (2019) | Benchmark original (amostragem padrão) | Isolation Forest (IF) | $0{,}727 \pm 0{,}182$ |
| Júnior et al. (2020) | Até 15 amostras/instância, 180 obs/janela, `ParameterGrid` | Isolation Forest (IF) | $0{,}743 \pm 0{,}179$ |
| Júnior et al. (2020) | Até 15 amostras/instância, 180 obs/janela, `ParameterGrid` | Local Outlier Factor (LOF) | **$0{,}882 \pm 0{,}126$** |
| Nascimento (2021) | 100 atrasos por observação, sem redução de dimensionalidade | Isolation Forest (IF) | $0{,}8345 \pm 0{,}1329$ |

### 5.2 Resultados Obtidos neste Trabalho (Texto da Seção 4)

> **Aviso:** As Tabelas 2, 3, 4, 5, 6 e 7 (pp. 27–28) estão em imagem no PDF. Abaixo constam **exclusivamente** os valores numéricos explicitados no texto das Seções 4.1 e 4.2.

| Experimento | Amostragem | Modelo / Ensemble | F1-Score Médio | Desvio Padrão (DP) | Observação Principal |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Modelo base (Seção 4.1) | Padrão | IF (single, `sklearn` atual) | $0{,}699$ | $0{,}182$ | Abaixo de Vargas (2019) ($0{,}727$) por mudanças de comportamento de hiperparâmetros na versão mais nova do `scikit-learn`. |
| Modelo base (Seção 4.1) | Padrão | LOC (single) | *(igual a Júnior et al., 2020)* | — | Reproduziu o resultado esperado de Júnior et al. (2020) ($0{,}882 \pm 0{,}126$). |
| Feature Bagging — Tabela 2 | Padrão | IF Ensemble ($n = 2$, melhor) | $0{,}720$ | $\approx 0{,}19$ | Top 5 em torno de $0{,}715$ (DP $\approx 0{,}19$); pequena melhora sobre IF single ($0{,}699$), porém abaixo de Vargas ($0{,}727$). |
| Feature Bagging — Tabela 3 | Padrão | LOC Ensemble ($n = 2$, melhor) | $0{,}856$ | $0{,}185$ | Top 5 em torno de $0{,}850$; **piora** frente ao LOC com todas as features ($0{,}882$). |
| Modelo base / Ensemble — Tabela 5 | Alternativa (`tsfresh`) | IF (base / ensemble) | *(melhora de $+13\%$ sobre IF padrão)* | *(sem impacto significativo)* | A amostragem alternativa elevou o F1 do IF em **13%**, eliminando a diferença entre IF e LOC; o ensemble não superou o IF base na mesma amostragem. |
| Feature Bagging — Tabela 4 | Alternativa (`tsfresh`) | LOC Ensemble | *(pequena piora vs. padrão)* | *(pequena piora)* | Mais amostras da nova amostragem prejudicaram ligeiramente o LOC. |
| Feature Bagging + 100 Lags — Tabela 6 | Alternativa + 100 atrasos | LOC Ensemble ($n = 2$, melhor) | $0{,}856$ | $0{,}183$ | A adição de 100 atrasos causou piora geral na média de F1 e aumento de dispersão frente ao LOC sem atrasos. |
| Feature Bagging + 100 Lags — Tabela 7 | Alternativa + 100 atrasos | IF Ensemble + 100 atrasos | *(piora vs. sem atrasos)* | *(piora)* | Diferente de Nascimento (2021), combinar 100 atrasos com a amostragem alternativa piorou F1 médio e DP. |

### 5.3 Outros Benchmarks Citados na Revisão (Protocolo Não-Vargas, Seção 2.5.2)

- **Turan & Jaschke (2021):** Sem `drawn`, sem `P-CKGL`/`T-CKGL`, *downsample* para $0{,}1\text{ Hz}$ (1 obs/10 s), estatísticas + FFT + quantis + derivadas; **Random Forest atingiu F1 = 91%**; *feature selection* não trouxe ganho significativo.
- **Marins et al. (2020):** Média, DP, assimetria (*skewness*) e curtose por janela + PCA + Random Forest; acurácia de **~98%** (classe única), **> 97%** (binários por classe) e **97%** (multiclasse).
- **Figueiredo et al. (2021):** Não supervisionado em 5 instâncias selecionadas; **C-AMDATS obteve F1 médio = 98,9%**.
- **Carvalho (2021):** Apenas classe 4 (instabilidade de fluxo); **F1 = 99%** com RF no *split* padrão vs. queda para **F1 = 67%** (QDA como melhor) ao usar *split* estrito por poço de origem.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha de Versionamento de Bibliotecas (`detection`):**
   - A atualização do `scikit-learn` alterou o comportamento padrão/interno de hiperparâmetros do *Isolation Forest*, derrubando o baseline de `0.727` (Vargas, 2019) para `0.699` neste trabalho. **Lição:** fixar versões exatas de dependências (`scikit-learn`, `lightgbm`, `tsfresh`) e validar regressão de métricas após qualquer upgrade.
2. **Densidade de Amostragem vs. Dimensionalidade (`detection`):**
   - Modelos baseados em distância/densidade local (`LOF`/`LOC`) perdem desempenho quando se aumenta muito o número de amostras ou se subamostram colunas (*Feature Bagging*) ou se explode a dimensionalidade com 100 *lags*. Já modelos baseados em árvores/particionamento (`IF`) se beneficiam diretamente de maior volume de amostras (`roll_time_series`, ganho de $+13\%$).
   - Para o nosso motor **LightGBM**, isso reforça que *feature engineering* enxuto por janela + volume adequado de janelas supera a explosão cega de 100 *lags* brutos (que elevam custo e ruído em $101\times$).
3. **Subconjunto de Features vs. Conjunto Completo (`detection`):**
   - *Feature Bagging* piorou o `LOC` ($0{,}882 \to 0{,}856$) porque remover colunas aleatoriamente destrói interações multivariadas essenciais entre pressão e temperatura. Portanto, classificadores no 3W devem receber o conjunto completo de sensores relevantes e suas derivadas/estatísticas, usando explicabilidade (**TreeSHAP**) em vez de *feature bagging* aleatório.
4. **Higiene de Janelas e Sensores Congelados (`replay` & `detection`):**
   - A regra simples de descartar janelas com $>10\%$ de `NaN` ou $\sigma < 1\%$ (sensor congelado/*frozen*) e imputar `NaN` residuais antes da normalização é uma salvaguarda prática direta para o pipeline de *replay* 1 Hz, mas em produção/UI (`ISA-18.2`) sensores congelados devem gerar alerta de qualidade de sinal em vez de descarte silencioso.
5. **Generalização por Poço vs. Por Instância (`detection`):**
   - O benchmark de Vargas (2019) treina e avalia *dentro da mesma instância*, o que facilita o *one-class* mas não testa generalização *cross-well*. Como alerta o resultado citado de Carvalho (2021) (queda de $99\% \to 67\%$ ao separar poços no *split*), o **3W Well Copilot** deve validar explicitamente por *GroupKFold* por poço (`WELL`) para evitar otimismo artificial.
6. **Priorização do Início da Anomalia (`replay` & `ui`):**
   - Privilegiar as primeiras observações do estado estável de anomalia na validação é alinhado à operação de sala de controle: o valor operacional do alarme está no tempo de antecipação (*early detection*) antes da degradação completa.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Conteúdo | Páginas |
| :--- | :--- | :---: |
| Elementos pré-textuais | Capa, Folha de rosto, p. 3 sem texto extraível, Termo de aprovação, Agradecimentos, Resumo, Abstract, Sumário | 1–8 |
| **Capítulo 1 — Introdução** | Definição de anomalias/outliers, objetivos específicos, motivação (benchmark real 3W) | 9–10 |
| **Capítulo 2 — Revisão de Literatura** | Estrutura do 3W Dataset (Fig. 1), regras do benchmark (Vargas, 2019), códigos de anomalias (Tabela 1 — imagem), IF (Figs. 2–3), LOF (Fig. 4), Feature Bagging (Fig. 5), Grid Search, trabalhos prévios | 11–20 |
| **Capítulo 3 — Material e Métodos** | Fluxo metodológico (Fig. 6), ambiente Colab/Python, escolha de métricas e modelos, split 60/40 e overfitting (Fig. 7), amostragem padrão vs. `tsfresh.roll_time_series` (Fig. 8), 100 lags (Fig. 9), limpeza/normalização | 21–25 |
| **Capítulo 4 — Apresentação de Resultados** | Resultados com amostragem padrão (Seção 4.1; Tabelas 2 e 3 em imagem na p. 27) e amostragem alternativa com/sem 100 atrasos (Seção 4.2; Tabelas 4–7 em imagem na p. 28) | 26–28 |
| **Capítulo 5 — Conclusões e Recomendações** | Síntese comparativa IF vs. LOC, impacto da amostragem e dos atrasos, sugestão futura de *Stacking* | 29 |
| **Referências** | Bibliografia completa (12 referências, 2019–2021 + Chandola et al.) | 30–31 |
