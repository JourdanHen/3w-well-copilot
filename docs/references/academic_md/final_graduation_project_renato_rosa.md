---
title: "Classificação de Eventos Indesejáveis na Produção de Petróleo Offshore com Aplicação de Técnicas de Inteligência Artificial"
author: "Renato Lopes Rosa"
advisor: "Prof. Dr. Gilson Brito Alves Lima"
year: 2020
institution: "Universidade Federal Fluminense (UFF) — Departamento de Engenharia de Produção"
degree_type: "final_graduation_project"
original_language: "pt"
page_count: 48
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/final_graduation_project_renato_rosa.pdf"
classes_3w_covered: [0, 1, 2, 5, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT"]
models_evaluated: ["Random Forest (RF)", "Support Vector Machine (SVM - kernel RBF)"]
relevant_project_layers: ["detection"]
---

# Classificação de Eventos Indesejáveis na Produção de Petróleo Offshore com Aplicação de Técnicas de Inteligência Artificial

**Ficha Técnica Resumida**
- **Autor:** Renato Lopes Rosa
- **Orientador:** Prof. Dr. Gilson Brito Alves Lima (UFF)
- **Instituição / Curso:** UFF — Escola de Engenharia, Bacharelado em Engenharia de Produção (Niterói, RJ)
- **Tipo / Ano:** Trabalho de Conclusão de Curso (TCC), dezembro de 2020 (48 páginas no PDF)
- **Fomento:** CENPES/Petrobras — Projeto PD&I ANP 21354-6 e PIBIC-CNPq

---

## 1. Problema, Escopo e Contribuição Central

O TCC propõe uma modelagem binária (**Normal vs. Anormal**) para classificar eventos indesejáveis na produção *offshore* utilizando o *3W Dataset* (Vargas et al., 2019), restringindo-se a **4 tipos de anomalias** e **apenas 3 sensores de fundo / ANM** (`P-PDG`, `P-TPT` e `T-TPT`):
- Classe `1` (`1`/`101`): Aumento abrupto de BSW (*Basic Sediment and Water*)
- Classe `2` (`2`/`102`): Fechamento espúrio da válvula DHSV (*Down Hole Safety Valve*)
- Classe `5` (`5`/`105`): Perda rápida/repentina de produtividade
- Classe `8` (`8`/`108`): Formação de hidrato na linha de produção

O trabalho compara **Random Forest (RF)** e **Support Vector Machine (SVM com kernel RBF)** em dois experimentos em Python (`scikit-learn` / `pandas`):
- **Experimento 1:** treinamento e teste agrupando todos os poços selecionados de **um mesmo tipo de problema** por vez (4 modelos separados: BSW, DHSV, Perda de Produtividade e Hidrato).
- **Experimento 2:** treinamento e teste unificando **todos os poços e todos os 4 problemas em um único arquivo consolidado** (classificação binária geral Normal vs. Anormal).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

O estudo restringe-se à instrumentação localizada no fundo do poço e na Árvore de Natal Molhada (ANM), assumindo-a como representativa dos sensores de fundo para detecção de saída do regime normal:
- **`P-PDG`:** pressão no interior da coluna de produção (*Permanent Downhole Gauge*).
- **`P-TPT` e `T-TPT`:** pressão e temperatura no transdutor da ANM (no leito marinho). *(Nota: na Tabela 2, p. 29, o TCC contém um erro tipográfico descrevendo `T-TPT` como "Sensor de pressão", embora trate de temperatura).*

Na revisão física (Seção 1.2, pp. 15–17), são resumidos os mecanismos de:
- **Hidrato:** encapsulamento de moléculas leves de gás por retículo cristalino de água sob alta pressão e baixa temperatura (comuns no pré-sal), formando película água-óleo e *plug* na linha.
- **Fechamento espúrio de DHSV:** atuação falha-fecha sem indicação na superfície, interrompendo a produção.
- **BSW indesejado:** elevação abrupta da razão água+sedimentos/líquido, prejudicando escoamento, elevação e processamento.
- **Perda repentina de produtividade:** alteração de pressão estática, BSW, viscosidade ou diâmetro de linha reduzindo a vazão em poços de fluxo natural.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

Seguindo o arcabouço **CRISP-DM**, o autor realizou um mapeamento manual da qualidade dos arquivos por poço (Tabela 3 e Tabela 4, pp. 30–32) e selecionou **apenas 7 poços** classificados como `"OK"` por possuírem leituras completas para os 3 sensores escolhidos (`P-PDG`, `P-TPT`, `T-TPT`) e as classes de interesse:
- **Poços selecionados:** **Poço 3, Poço 6, Poço 10, Poço 11, Poço 16, Poço 20 e Poço 21** *(Nota: a Tabela 4 lista o Poço 6 como "Baixa qualidade... anomalia 7", mas ele também tem `0, 101, 1` na Tabela 3 e aparece entre os 7 listados na p. 32; os Poços 1, 2, 4, 9, 13 tinham apenas 2 dos 3 sensores; os Poços 5, 7, 14 eram de problemas 3 e 4; Poço 8 só normal; Poço 12 descartado; Poços 15, 17, 18, 19 com dados faltantes)*.

**Etapas de preparação de dados (Seção 3.3, pp. 33–35):**
1. **Remoção de colunas:** exclusão de todas as variáveis de superfície/*gas lift* (`P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`), mantendo apenas `P-PDG`, `P-TPT`, `T-TPT` e `class`.
2. **Normalização por poço:** divisão de cada variável pelo **valor médio da classe normal (`0`)** do poço correspondente (de modo que a condição normal oscile próxima de `1`).
3. **Limpeza de faltantes:** exclusão integral de todas as linhas (instantes de tempo) contendo qualquer `NaN` nos 3 sensores selecionados.
4. **Binarização do alvo:** agrupamento da classe transiente (`10X`) e da classe de falha (`X`) em uma **única classe anormal** contra a classe **normal (`0`)** *(obs.: na p. 33 há um lapso redacional "união das classificações normal e anormal", mas nas pp. 19 e 43 o autor confirma que a classificação é binária `normal` vs. `anormal`, agrupando a falha/transiente como anormal)*.
5. **Split Treino/Teste:** divisão **aleatória ponto-a-ponto** de **70% treino / 30% teste** via `train_test_split` do `scikit-learn` (Fig. 12, p. 35), **sem janelamento deslizante** e **sem agrupamento por poço ou evento**.

---

## 4. Engenharia de Atributos (Features) e Modelos

- **Features:** nenhuma engenharia de atributos temporal foi aplicada; os classificadores recebem diretamente o vetor instantâneo de 3 dimensões normalizadas `[P-PDG, P-TPT, T-TPT]`.
- **Modelos (`scikit-learn`):**
  - **Random Forest (`RandomForestClassifier`)**
  - **Support Vector Machine (`SVC` com kernel Gaussiano `RBF`)**
  - *(Hiperparâmetros exatos não são especificados no corpo do texto; o código completo é referenciado como estando em apêndice, porém o PDF termina na p. 48 nas Referências sem incluir o apêndice).*

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

As métricas adotadas foram **Precisão (*Precision*)**, **Sensibilidade (*Recall*)**, **Especificidade (*Specificity*)** e **$F_1$-Score**, além da **Matriz de Confusão**.

> **⚠️ Nota Crítica de Extração (Limitação do PDF Original):** No arquivo `final_graduation_project_renato_rosa.pdf`, as Tabelas 9, 10, 11, 12, 13 e 14 (pp. 38–43) e as Figuras 17–21 (Matrizes de Confusão) foram inseridas no documento como **imagens/capturas de tela sem texto extraível** via camada textual (`page_text`). Consequentemente, os valores numéricos exatos contidos dentro dessas tabelas não estão disponíveis na extração textual e não devem ser inferidos ou extrapolados.

**Síntese fiel dos resultados descritos textualmente (Seção 5, pp. 38–43):**

| Experimento / Escopo | Comparação RF vs. SVM (Relato Textual no PDF) |
|---|---|
| **Exp. 1 – BSW (`1`)** | **RF superior ao SVM** em número de acertos (Fig. 17) e em **todas as métricas avaliadas** (Precision, Recall, Specificity, $F_1$ — Tabela 10). |
| **Exp. 1 – Fechamento DHSV (`2`)** | **RF mais assertivo**, apresentando métricas ligeiramente superiores ao SVM (Fig. 18, Tabela 11). *(Nota: o texto na p. 40 contém lapso "superiores ao RF" referindo-se ao SVM).* |
| **Exp. 1 – Perda Repentina de Produtividade (`5`)** | **RF superior** em $F_1$, *Specificity* e *Precision*; **SVM superior** em *Sensitivity* (*Recall*) (Fig. 19, Tabela 12). |
| **Exp. 1 – Hidrato (`8`)** | **RF superior ou igual** ao SVM em todas as métricas avaliadas (Fig. 20, Tabela 13). |
| **Exp. 2 – Conjunto Unificado (todos os problemas)** | Ambos conseguiram classificar as classes normal/anormal, com **RF novamente superior ao SVM** (Fig. 21, Tabela 14). Contudo, o desempenho no conjunto aglutinado foi **inferior à média do desempenho obtido nos modelos treinados separadamente por problema**. |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

Este TCC oferece um excelente **catálogo de anti-padrões (armadilhas)** que o *3W Well Copilot* deve evitar explicitamente:

1. **Armadilha do *Data Leakage* via `train_test_split` aleatório em 1 Hz (`detection`):**
   - Ao aplicar split aleatório `70/30` sobre linhas individuais de séries a 1 Hz após concatenação, amostras separadas por poucos segundos ficam divididas entre treino e teste. Isso infla artificialmente todas as métricas e cria uma falsa sensação de facilidade do problema.
2. **Viés de Seleção e Suspeita Equivocada de "Dados Sintéticos" (`detection` / `replay`):**
   - Na p. 43, o autor comenta que *"o conjunto de dados utilizados se apresentaram muito comportados nos indicando que seriam dados sintéticos, pois dados reais dificilmente apresentam variáveis tão comportadas"*. Esse efeito ocorreu por dois motivos metodológicos: (i) descarte agressivo de todos os poços/linhas com `NaN` ou sensores ausentes, restando um subconjunto super-limpo de apenas 7 arquivos (inclusive possivelmente incluindo arquivos `SIMULATED` na pasta se não filtrados pelo prefixo do arquivo — já que a Tabela 4 lista `Poço 1..21` que na verdade correspondem aos prefixos/IDs no CSV), e (ii) ausência de separação por poço/instância no teste.
   - **Lição:** Nunca filtrar `NaN` removendo poços inteiros em produção; o motor **LightGBM** do nosso projeto deve lidar nativamente com `NaN` ou imputação consciente + flags de sensor ausente/congelado.
3. **Limitação de Usar Apenas Sensores de Fundo (`P-PDG`, `P-TPT`, `T-TPT`):**
   - Embora esses 3 sensores tenham funcionado bem para Hidrato e DHSV, Vargas (2019) e Santos (2020) mostram que `P-PDG` frequentemente está **congelado ou ausente** em poços reais, e que anomalias de superfície como **Restrição/Incrustação em CKP** dependem fortemente de `P-MON-CKP` e `T-JUS-CKP`. Um modelo produtivo não pode descartar sensores de *topside* nem colapsar quando `P-PDG` falhar.
4. **Queda de Desempenho ao Aglutinar Múltiplos Problemas em Binário Genérico (`detection`):**
   - O Experimento 2 mostrou que treinar um classificador binário único com múltiplas anomalias heterogêneas reduz a acurácia em comparação a modelos especializados por anomalia. Isso reforça nossa escolha por **classificação multiclasse** (com LightGBM + probabilidades calibradas por classe + TreeSHAP explicando qual anomalia está em curso), em vez de um único rótulo binário opaco "anormal".

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: a numeração do PDF coincide com a numeração impressa a partir da p. 13).*

- **Pré-textuais** (pp. 1–12): Capa, Folha de Rosto, Folha de Aprovação, Agradecimentos, Resumo, Abstract, Lista de Ilustrações, Lista de Tabelas, Lista de Siglas e Sumário.
- **Capítulo 1 – O Problema** (pp. 13–19): Contextualização de produção *offshore* e pré-sal, descrição de Hidrato, DHSV, BSW e Perda de Produtividade, objetivos e delimitação.
- **Capítulo 2 – Fundamentação Teórica** (pp. 20–27): IA, Aprendizado de Máquina, Árvore de Decisão (Entropia, Ganho de Informação), Random Forest, SVM (kernel RBF) e CRISP-DM.
- **Capítulo 3 – Materiais e Métodos** (pp. 28–37): CRISP-DM aplicado ao 3W, tabela de classes por poço (Tabela 3, p. 30), auditoria de qualidade de `PDG`/`P-TPT`/`T-TPT` (Tabela 4, pp. 31–32), preparação e normalização pela média normal, modelagem RF/SVM em Python e definição de métricas (pp. 36–37).
- **Capítulo 4/5 – Análise e Discussão de Resultados** (pp. 38–43): Experimento 1 por problema (BSW, DHSV, Perda de Produtividade, Hidrato — Figs. 17–20 e Tabelas 10–13 em imagem) e Experimento 2 conjunto unificado (Fig. 21 e Tabela 14 em imagem), além da discussão crítica na p. 43.
- **Capítulo 6 – Conclusões e Referências** (pp. 44–48): Respostas às questões de pesquisa, desdobramentos futuros e referências bibliográficas.
