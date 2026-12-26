---
title: "Data-driven detection and identification of undesirable events in subsea oil wells"
author: "Chrisander Brønstad"
advisor: "Antonio L. L. Ramos (USN); Sergio Lima Netto (UFRJ - coorientação/colaboração)"
year: 2020
institution: "University of South-Eastern Norway (USN) — Faculty of Technology and Maritime Sciences, Kongsberg Department of Engineering"
degree_type: "master_dissertation"
original_language: "en"
page_count: 75
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_chrisander_bronstad.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "QGL", "8_sensors_3W_v1"]
models_evaluated: ["PCA + Random Forest (Fault vs Normal Operation)", "PCA + Random Forest (Fault vs Not Fault)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Data-driven detection and identification of undesirable events in subsea oil wells

**Ficha Técnica Resumida**
- **Autor:** Chrisander Brønstad
- **Orientador:** Prof. Antonio L. L. Ramos (USN), com colaboração técnica do Prof. Sergio Lima Netto e do Laboratório SMT (UFRJ)
- **Instituição:** University of South-Eastern Norway (USN), *Master Thesis in System Engineering With Embedded Systems*
- **Data:** 26 de novembro de 2020 (75 páginas no PDF / 61 numeradas após elementos pré-textuais)
- **Base de Dados:** Petrobras 3W Dataset (versão inicial de 2019 — Vargas et al. [32], 1.984 instâncias totais)
- **Abordagem Central:** Sistema de *Condition-Based Monitoring* (CBM) com janelas deslizantes de tamanho individual por tipo de falha, extração de 9 atributos estatísticos de 1ª ordem por sensor (72 features), redução de dimensionalidade via PCA ($\tau = 0{,}99$) e comitê de classificadores binários *Random Forest* em dois cenários (*Fault vs. Normal Operation* e *Fault vs. Not Fault*), além de filtro de consistência temporal para suavização de oscilações.

---

## 1. Problema, Escopo e Contribuição Central

O setor de óleo e gás estima perdas anuais de cerca de **US$ 20 bilhões** devido a eventos anormais não gerenciados, tornando o *Abnormal Event Management* (AEM) e o *Condition-Based Monitoring* (CBM) prioridades críticas para evitar paradas não programadas (*downtime*) que duram dias ou semanas.

### Escopo e Dados do 3W Utilizados
O trabalho utiliza o **3W Dataset** original publicado por Vargas et al. (2019), composto por **1.984 instâncias** distribuídas em **8 variáveis de processo** amostradas a **1 Hz** (totalizando 15.872 séries/variáveis e 50.913.215 observações):

| Classe / Evento | Reais (`WELL`) | Simuladas (`OLGA`) | Desenhadas (`DRAWN`) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **0. Normal** | 597 | 0 | 0 | **597** |
| **1. Abrupt Increase of BSW** | 5 | 114 | 10 | **129** |
| **2. Spurious Closure of DHSV** | 22 | 16 | 0 | **38** |
| **3. Severe Slugging** | 32 | 74 | 0 | **106** |
| **4. Flow Instability** | 344 | 0 | 0 | **344** |
| **5. Rapid Productivity Loss** | 12 | 439 | 0 | **451** |
| **6. Quick Restriction in PCK** | 6 | 215 | 0 | **221** |
| **7. Scaling in PCK** *(omitida)* | 4 | 0 | 10 | **14** |
| **8. Hydrate in Production Line** | 3 | 81 | 0 | **84** |
| **Total** | **1.025** | **939** | **20** | **1.984** |

- **Exclusão da Classe 7 e instâncias `DRAWN`:** Todas as 20 instâncias desenhadas à mão foram descartadas por apresentarem comportamento artificial muito distinto das instâncias reais (comparação visual em `P-TPT` entre Figs. 3.6 e 3.7). Como a Classe 7 (*Scaling in PCK*) possuía apenas 4 instâncias reais e 0 simuladas após a remoção das `DRAWN`, ela foi inteiramente omitida dos experimentos, restando **1.960 instâncias** (classes 0, 1, 2, 3, 4, 5, 6 e 8).

### Contribuições Centrais
1. **Pipeline CBM completo para o 3W** com tratamento de `NaN`s, observações sem rótulo, extração estatística em janela deslizante, PCA e Random Forest.
2. **Tamanhos de janela individuais por falha (Experimento 1):** Demonstração via *grid search* de que cada evento possui assinatura dinâmica distinta nos estados transiente e estacionário, beneficiando-se de comprimentos de janela $N$ específicos (de 300 s a 1.200 s).
3. **Dois cenários de classificação binária em paralelo:**
   - **Experimento 2 (*Fault vs. Normal Operation*):** 7 classificadores binários independentes, cada um discriminando uma falha específica contra a classe normal (Classe 0 + *initial normal*).
   - **Experimento 3 (*Fault vs. Not Fault*):** Novo cenário proposto, onde cada um dos 7 classificadores binários discrimina uma falha específica contra **todas as demais falhas + operação normal** agrupadas.
4. **Avaliação orientada a CBM em tempo real:** Análise por evento (limiar de 90% de acurácia por instância) e métricas temporais do regime transiente ($t_1$: tempo até detecção; $t_2$: predições corretas consecutivas; $t_3$: tempo restante antes do estado estacionário da falha), além da proposição de um **filtro de consistência temporal** (*time-consistency filter*).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

O trabalho descreve a arquitetura típica de um poço offshore surgente (*naturally flowing well*) no fundo marinho conectado à unidade de produção via umbilical eletro-hidráulico:
- **Coluna de produção (*production tubing*)** e **PDG (*Permanent Downhole Gauge*)**: fixado em profundidade na coluna para medição de pressão de fundo (`P-PDG`).
- **Árvore de Natal Molhada (ANM / *Subsea Christmas Tree*)** e **TPT (*Temperature and Pressure Transducer*)**: sensores de pressão (`P-TPT`) e temperatura (`T-TPT`) no cabeçote submarino.
- **Válvula *Production Choke* (PCK):** instalada na chegada/início da unidade de produção na superfície, regulando vazão e pressão (pressão a montante e temperatura a jusante).
- **DHSV (*Downhole Safety Valve*):** válvula de segurança de subsuperfície atuada hidraulicamente na coluna para bloqueio emergencial do poço.

### Dinâmica de Estados (Regime Normal vs. Transiente vs. Estacionário)
Cada instância de evento indesejável no 3W é modelada como uma sequência contínua dividida em até três regimes:
1. ***Initial Normal* (0):** Comportamento normal precedente ao início da falha.
2. ***Faulty Transient State* (+100 no esquema 3W):** Dinâmica de transição enquanto o distúrbio está evoluindo; essencial para detecção precoce (*early detection*).
3. ***Faulty Steady-State* (rótulo da classe):** Condição consolidada após cessarem os transientes.

Nos experimentos, os estados *faulty transient* e *faulty steady-state* de uma mesma falha foram **agrupados em uma única classe positiva (`1`)** para o treinamento dos classificadores binários, enquanto a avaliação os reporta separadamente.

### Comportamento Físico dos Eventos Cobertos
- **1. Aumento abrupto de BSW:** Elevação súbita da razão água+sedimento / líquido total (em CNTP), causando problemas de garantia de escoamento (*flow assurance*), redução de produção de óleo, dificuldade de elevação e incrustação. Tempo médio de transiente real: **259,38 min** (5 instâncias reais).
- **2. Fechamento espúrio de DHSV:** Falha inadvertida do mecanismo hidráulico de fechamento (ex.: queda de pressão no atuador), frequentemente sem sinais óbvios imediatos na superfície. Tempo médio de transiente real: **66,96 min** (22 instâncias reais).
- **3. Golfada severa (*Severe Slugging*):** Golfadas de líquido separam bolhas de gás na tubulação em campos maduros, gerando oscilações severas de pressão e vazão e risco de fadiga/dano estrutural. *(Sem fase transiente separada nos dados reais do 3W — apenas steady-state).*
- **4. Instabilidade de fluxo (*Flow Instability*):** Variações periódicas de pressão com amplitudes ainda aceitáveis (distinta do *slugging* pela periodicidade/severidade), podendo evoluir para golfada severa. *(Sem fase transiente separada nos dados reais do 3W).*
- **5. Perda rápida de produtividade:** Mudanças de diâmetro efetivo, corte de água/BSW, pressão estática do reservatório ou viscosidade reduzem a energia do sistema abaixo do necessário para vencer perdas de carga, desacelerando ou matando o poço. Tempo médio de transiente real: **441,88 min** (12 instâncias reais).
- **6. Restrição rápida na PCK:** Atuação manual ou indesejada superior a ~5% em curto intervalo (< 10 s), restringindo o escoamento na superfície. Transiente muito curto: média de **17,36 min** (6 instâncias reais).
- **8. Formação de hidrato na linha de produção:** Cristalização de água e gás natural sob alta pressão e baixa temperatura, podendo bloquear a linha por dias ou semanas. Tempo médio de transiente real: **440,3 min** (3 instâncias reais).

### Diagnóstico Crítico de Sensores (Armadilha da variável `QGL` e Variáveis Congeladas/Ausentes)
- Do total de 15.872 séries de variáveis (1.984 instâncias $\times$ 8 sensores):
  - **4.947 variáveis (31,17%)** são totalmente ausentes (*missing*).
  - **1.535 variáveis (9,67%)** estão totalmente congeladas (*frozen* — valor constante do início ao fim da instância).
  - **5.130 observações (0,01%)** estão sem rótulo (*unlabeled*), gerando ambiguidade exatamente nas transições entre transiente e estacionário.
- **Viés estrutural de `QGL` (Seção 5.6.1):** O autor descobre que, na Classe 0 (*Normal Operation*), as leituras do sensor `QGL` estão congeladas ~70% do tempo e inativas/ausentes os outros 30%. Em contrapartida, nas amostras de *initial normal* da Classe 8 (hidrato), `QGL` está ativa/disponível em 100% das amostras. Consequentemente, o classificador aprendeu um atalho espúrio (*spurious correlation*) identificando operação normal pela inatividade/congelamento de `QGL`, resultando em **0% de acerto no *initial normal* da Classe 8**.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

O framework completo (Fig. 4.1) segue quatro estágios sequenciais: **Pré-processamento $\rightarrow$ Extração de Atributos $\rightarrow$ Transformação via PCA $\rightarrow$ Classificação (Random Forest)**.

### Divisão Treino/Teste e Prevenção de *Data Leakage*
- **Split principal (Tabela 4.1):** Divisão aleatória **por instância** na proporção **70% treino (1.374 instâncias) / 30% teste (586 instâncias)**, mantendo integridade temporal dentro de cada instância:
  - Classe 0: 418 treino / 179 teste
  - Classe 1: 84 treino / 35 teste
  - Classe 2: 27 treino / 11 teste
  - Classe 3: 74 treino / 32 teste
  - Classe 4: 241 treino / 103 teste
  - Classe 5: 316 treino / 135 teste
  - Classe 6: 155 treino / 66 teste
  - Classe 8: 59 treino / 25 teste
- **Validação Cruzada (*Group K-Fold CV*):** Na busca de hiperparâmetros (Experimento 1), aplicou-se **Group 3-Fold CV** ($CV=3$), atribuindo um ID de grupo a cada instância completa para garantir que amostras contíguas de um mesmo evento nunca apareçam simultaneamente no treino e na validação (prevenção de *temporal leakage*, Figs. 4.5 e 4.6). Nenhuma instância do conjunto de teste foi utilizada no grid search ou no treinamento.

### Limpeza de `NaN`s e Observações Sem Rótulo
- **Valores `NaN`:** Todos os valores `NaN` foram **substituídos por zero (`0`)** antes do cálculo estatístico (total de **132.974.325 valores `NaN`** substituídos nas 1.960 instâncias).
- **Observações sem rótulo:** Foram **mantidas** durante a extração de features em janela deslizante (para preservar continuidade temporal das janelas), sendo **removidas apenas na etapa de treinamento** do classificador (**4.497 observações** removidas nas classes usadas; as outras 633 pertenciam à classe 7 omitida).

### Janelamento Deslizante e Subamostragem (*Subsampling*)
- Dada uma matriz de entrada $X \in \mathbb{R}^{M \times n}$ ($n = 8$ sensores a 1 Hz), uma janela deslizante de tamanho $N$ linhas e passo $s = 1$ amostra (1 segundo) gera a matriz transformada $X_{tr} \in \mathbb{R}^{\left(\lfloor\frac{M-N}{s}\rfloor + 1\right) \times n k}$:
  - Passo fixo **$s = 1$** para não perder amostras em um dataset já pequeno.
- **Subamostragem na etapa de treinamento** (para caber em memória RAM):
  - *Grid search (Exp. 1):* fator de subamostragem $= 10$ (1 a cada 10 amostras) usando apenas instâncias reais.
  - *Experimento 2 (Fault vs. Normal):* fator $50$ para Classe 0 (normal); fator $10$ para falhas; **fator $1$ (sem subamostragem)** para instâncias reais de classes com menos de 20 instâncias reais (classes 1, 5, 6 e 8) visando balanceamento frente às simuladas.
  - *Experimento 3 (Fault vs. Not Fault):* fator $100$ para todas as instâncias pertencentes a *Not Fault*; fator $10$ para instâncias simuladas da falha-alvo; fator $1$ para instâncias reais da falha-alvo.

---

## 4. Engenharia de Atributos (Features) e Modelos

### Atributos Estatísticos Extraídos (9 features $\times$ 8 sensores = 72 atributos)
Para cada janela deslizante de tamanho $N$ em cada um dos $n = 8$ sensores, extraem-se **9 estatísticas de primeira ordem**:
1. **Média aritmética:** $\bar{x} = \frac{1}{N}\sum_{i=1}^{N} x_i$
2. **Desvio padrão:** $\sigma = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i - \bar{x})^2}$ (e relação sinal-ruído implícita com a média)
3. **Assimetria (*Skewness*):** $\frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \bar{x})^3}{\left(\sqrt{\sum_{i=1}^{N}(x_i - \bar{x})^2}\right)^3}$ *(nota: fórmula conforme Tabela 2.1 do original)*
4. **Curtose (*Kurtosis*):** $\frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \bar{x})^4}{\left(\sqrt{\sum_{i=1}^{N}(x_i - \bar{x})^2}\right)^4}$
5. **Sumário dos 5 números (*5-number summary*):** Mínimo ($\min x$), 1º quartil ($Q_1$), Mediana ($Q_2$), 3º quartil ($Q_3$) e Máximo ($\max x$).

### Redução de Dimensionalidade (PCA)
- Aplicou-se padronização (*z-score*, $z_i = \frac{x_i - \bar{x}}{S}$) seguida de **PCA** sobre os 72 atributos extraídos.
- Limiares de variância acumulada testados: $\tau \in \{0{,}95, 0{,}99\}$ (com inspeção visual também de 75% e 90% na Fig. 4.3).
- Melhor limiar selecionado: **$\tau = 0{,}99$** (99% da variância explicada, retendo cerca de ~30–35 componentes principais dentre os 72, conforme curva da Fig. 4.3).

### Modelo e Hiperparâmetros (Scikit-Learn)
- **Algoritmo:** *Random Forest Classifier* (Python 3, `scikit-learn`), escolhido pela robustez a ruído, outliers, datasets pequenos e dados faltantes.
- **Grid Search prévio** ($N=600$, Group 3-Fold CV):
  - Espaço testado: número de árvores $E \in \{100, 200, 300\}$, profundidade máxima $d \in \{10, 15, 20\}$, PCA $\tau \in \{0{,}95, 0{,}99\}$.
  - **Configuração vencedora (acurácia vs. tempo computacional):** **$E = 200$ árvores**, **$d = 15$**, **$\tau = 0{,}99$**.
- **Busca de tamanho de janela individual (Experimento 1):**
  - Grade testada: $N \in \{100, 200, 300, \dots, 1200\}$ amostras (limite superior de 1.200 s = 20 min para limitar o atraso de detecção).
  - **Janelas $N$ escolhidas por classe:**
    - Classe 1: **$N = 900$ s** (15 min)
    - Classe 2: **$N = 400$ s** (~6,7 min)
    - Classe 3: **$N = 300$ s** (5 min — escolhida para reduzir atraso em relação a 1.000 s, pois o desempenho era similar)
    - Classe 4: **$N = 300$ s** (5 min — idem à Classe 3)
    - Classe 5: **$N = 300$ s** (5 min)
    - Classe 6: **$N = 300$ s** (5 min)
    - Classe 8: **$N = 1200$ s** (20 min)

### Pós-processamento: Filtro de Consistência Temporal
Para mitigar oscilações rápidas (*chattering*) nas predições das Classes 4 e 5 (Seção 5.6.2, Fig. 5.11), propôs-se um **filtro deslizante de consistência temporal** (*time-consistency filter*) com janela de **120 amostras (120 s)**, que percorre a sequência de saídas classificadas e remove/substitui a classe minoritária dentro da janela (voto majoritário temporal).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

O autor separa explicitamente **Transitional ACC** (acurácia apenas sobre os estados da instância da falha: *initial normal* + *transient* + *steady-state*) de **Overall ACC** (incluindo a Classe 0 — *Normal Operation*, que representa ~30% das instâncias e infla a acurácia global).

### Experimento 2: Cenário *Fault vs. Normal Operation*

#### Tabela 5.2 & 5.3 — Acurácia por Fase (Reais vs. Simuladas)
| Falha | $N$ | Tipo | Transitional ACC | Overall ACC | Normal (Cl. 0) | Initial Normal | Transient State | Steady State |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classe 1** (BSW) | 900 | Real | 0,214 | 0,989 | 1,000 | 0,779 | 0,098 | 0,011 |
| | | Simulada | 0,999 | 0,999 | - | 0,999 | 0,999 | 0,999 |
| **Classe 2** (DHSV) | 400 | Real | 0,986 | 0,999 | 0,999 | 0,952 | 0,996 | 1,000 |
| | | Simulada | 0,996 | 0,996 | - | 1,000 | 0,970 | 1,000 |
| **Classe 3** (Slugging) | 300 | Real | 0,998 | 0,999 | 0,999 | - | - | 0,998 |
| | | Simulada | 0,998 | 0,998 | - | - | - | 0,998 |
| **Classe 4** (Instab.) | 300 | Real | 0,967 | 0,986 | 0,990 | - | - | 0,967 |
| **Classe 5** (Prod. Loss) | 300 | Real | 0,888 | 0,992 | 0,999 | 0,514 | 0,904 | - |
| | | Simulada | 0,993 | 0,993 | - | 0,134 | 0,999 | 1,000 |
| **Classe 6** (PCK Restr.) | 300 | Real | 0,972 | 0,999 | 0,999 | 0,981 | 0,882 | 1,000 |
| | | Simulada | 0,951 | 0,951 | - | 0,876 | 0,955 | 0,956 |
| **Classe 8** (Hidrato) | 1200 | Real | 0,892 | 0,999 | 0,999 | 0,000 | 1,000 | 1,000 |
| | | Simulada | 0,956 | 0,956 | - | 0,258 | 0,996 | 0,999 |

#### Tabela 5.4 & 5.5 — Avaliação por Evento (Limiar $\ge 90\%$) e Tempos no Transiente (Exp. 2)
*(Formato: eventos corretos (total de eventos); $t_1$: tempo até 1ª detecção no transiente; $t_2$: predições corretas consecutivas; $t_3$: margem temporal restante antes do steady-state).*

| Falha | Tipo | Initial Normal (Ev.) | Transient (Ev.) | Steady-State (Ev.) | $t_1$ [s] (% trans.) | $t_2$ [s] (% trans.) | $t_3$ [s] (% trans.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classe 1** | Real | 1 (2) | 0 (2) | 0 (2) | 2463,0 (11,73%) | 2710,0 (12,90%) | 18530,0 (88,26%) |
| | Sim | 34 (34) | 34 (34) | 34 (34) | 4,4 (0,009%) | 38545,2 (83,49%) | 46160,2 (99,99%) |
| **Classe 2** | Real | 5 (7) | 7 (7) | 3 (3) | 15,5 (0,33%) | 4700,1 (99,67%) | 4700,1 (99,67%) |
| | Sim | 5 (5) | 5 (5) | 5 (5) | 103,4 (2,87%) | 2795,4 (77,65%) | 3496,6 (97,12%) |
| **Classe 3** | Real | - | - | 10 (10) | - | - | - |
| | Sim | - | - | 22 (22) | - | - | - |
| **Classe 4** | Real | - | - | 96 (103) | - | - | - |
| **Classe 5** | Real | 1 (3) | 3 (4) | - | 564,2 (1,06%) | 41879,0 (78,87%) | 52533,7 (98,93%) |
| | Sim | 18 (132) | 132 (132) | 132 (132) | 1,18 (0,02%) | 4708,7 (99,99%) | 4708,7 (99,99%) |
| **Classe 6** | Real | 1 (2) | 1 (2) | 2 (2) | 73,5 (11,87%) | 546,0 (88,20%) | 546,0 (88,20%) |
| | Sim | 57 (65) | 61 (65) | 61 (65) | 1,5 (0,02%) | 6677,1 (92,34%) | 7229,8 (99,98%) |
| **Classe 8** | Real | 0 (1) | 1 (1) | 1 (1) | 1,0 (0,00%) | 20078,0 (100%) | 20078,0 (100%) |
| | Sim | 23 (24) | 24 (24) | 19 (19) | 5,3 (0,03%) | 7640,3 (43,31%) | 17633,9 (99,96%) |

---

### Experimento 3: Cenário *Fault vs. Not Fault*

#### Tabela 5.6 & 5.7 — Acurácia por Fase (Reais vs. Simuladas)
| Falha | $N$ | Tipo | Transitional ACC | Overall ACC | Not Fault (Cl. 0/outras) | Initial Normal | Transient State | Steady State |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classe 1** | 900 | Real | 0,213 | 0,992 | 1,000 | 0,779 | 0,098 | 0,001 |
| | | Simulada | 0,999 | 0,999 | 0,999 | 0,999 | 0,999 | 0,999 |
| **Classe 2** | 400 | Real | 0,991 | 0,999 | 0,999 | 0,970 | 0,998 | 1,000 |
| | | Simulada | 0,862 | 0,997 | 0,999 | 1,000 | 0,821 | 0,848 |
| **Classe 3** | 300 | Real | 0,995 | 0,980 | 0,979 | - | - | 0,995 |
| | | Simulada | 0,936 | 0,990 | 0,998 | - | - | 0,936 |
| **Classe 4** | 300 | Real | 0,977 | 0,985 | 0,987 | - | - | 0,977 |
| | | Simulada | - | 1,000 | 1,000 | - | - | - |
| **Classe 5** | 300 | Real | 0,373 | 0,966 | 0,999 | 0,396 | 0,372 | - |
| | | Simulada | 0,993 | 0,996 | 0,997 | 0,103 | 0,999 | 0,999 |
| **Classe 6** | 300 | Real | 0,868 | 0,999 | 1,000 | 0,997 | 0,384 | 0,150 |
| | | Simulada | 0,925 | 0,987 | 0,999 | 0,813 | 0,936 | 0,930 |
| **Classe 8** | 1200 | Real | 0,892 | 0,999 | 0,999 | 0,000 | 1,000 | 1,000 |
| | | Simulada | 0,972 | 0,982 | 0,983 | 0,939 | 0,961 | 0,999 |

#### Tabela 5.8 & 5.9 — Avaliação por Evento (Instâncias Reais, $\ge 90\%$) e Tempos no Transiente (Exp. 3)
| Falha | Initial Normal (Ev.) | Transient (Ev.) | Steady-State (Ev.) | $t_1$ [s] (% trans.) | $t_2$ [s] (% trans.) | $t_3$ [s] (% trans.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classe 1** | 1 (2) | 0 (2) | 0 (2) | 2463,0 (11,73%) | 2707,0 (12,90%) | 18530,0 (88,26%) |
| **Classe 2** | 5 (7) | 7 (7) | 3 (3) | 9,3 (0,19%) | 4706,4 (99,81%) | 4706,4 (99,81%) |
| **Classe 3** | - | - | 10 (10) | - | - | - |
| **Classe 4** | - | - | 96 (103) | - | - | - |
| **Classe 5** | 0 (3) | 1 (4) | - | 1,0 (0,00%) | 822,3 (1,55%) | 53097,3 (99,9%) |
| **Classe 6** | 1 (2) | 1 (2) | 1 (2) | 318,5 (51,5%) | 237,5 (38,4%) | 300,5 (48,54%) |
| **Classe 8** | 0 (1) | 1 (1) | 1 (1) | 1,0 (0,00%) | 20078,0 (100%) | 20078,0 (100%) |

### Comparativo com Marins et al. (2020) [21]
- O classificador multiclasse com janela fixa de Marins et al. obteve nas instâncias reais (classes 1 a 8): `50,8%`, `88,8%`, `79,1%`, `95,4%`, `83,3%`, `71,1%` e `0%`.
- Os classificadores binários *Fault vs. Normal* com janela individual de Brønstad superaram todas as classes exceto a Classe 1 (onde obteve `21,4%` de *Transitional ACC* contra `50,8%` de Marins et al.), chegando a `89,2%` na Classe 8 (contra `0%` do multiclasse de Marins). Ressalva do próprio autor: classificação binária individual é intrinsecamente mais fácil que multiclasse única.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Armadilhas Metodológicas Identificadas na Dissertação
1. **Imputação de `NaN` com Zero (`0`):** Substituir 132,9 milhões de `NaN`s por `0` distorce severamente estatísticas como média, desvio padrão, mínimo e quantis — e ensina o modelo a confundir "sensor offline/ausente" com valor físico zero (ex.: pressão ou vazão zero!). **No 3W Well Copilot:** jamais imputar `NaN` com `0`; usar flags explícitas de qualidade do sensor (`is_missing`, `is_frozen`), *forward-fill* limitado ou imputação robusta / tratamento nativo do LightGBM para `NaN`.
2. **Atalho espúrio em `QGL` (*Data Quality Leakage*):** Como `QGL` é congelada/ausente em 100% da Classe 0 real e ativa no *initial normal* da Classe 8, o modelo usou o estado de disponibilidade de `QGL` como proxy de classe. **No 3W Well Copilot:** auditar importância SHAP de features derivadas de sensores frequentemente congelados (`QGL`, `P-PDG`) e padronizar tratamento de sensores inativos entre treino e replay.
3. **Mistura desbalanceada de Reais vs. Simuladas (`OLGA`):** Nas Classes 1 e 5, há centenas de simulações OLGA contra poucas instâncias reais (5 e 12). Embora o treino tenha ajustado o *subsampling*, na Classe 1 o modelo atingiu `99,9%` nas simuladas e colapsou para `21,4%` nas reais (`9,8%` no transiente e `1,1%` no steady-state). **No 3W Well Copilot:** sempre reportar métricas estratificadas `WELL` vs. `SIMULATED` e não confiar em `Overall ACC` quando a Classe 0 compõe grande fração da base.
4. **PCA antes de modelos baseados em árvore:** A aplicação de PCA ($\tau=0{,}99$) destrói a interpretabilidade direta por sensor/atributo. Como o próprio autor sugere nos trabalhos futuros (Seção 6.2), migrar para **LightGBM / XGBoost** sobre os atributos originais permite usar **TreeSHAP** diretamente sobre variáveis físicas (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`).

### Lições Diretas por Camada do Projeto
- **Camada `replay` (1 Hz):**
  - Remover completamente instâncias `DRAWN` em benchmarks realistas; cuidar da transição onde existem `unlabeled observations` (não descartá-las antes do cálculo da janela deslizante, apenas excluí-las da função de perda/avaliação).
  - Validar que um passo $s=1\text{ s}$ funciona em tempo real, mas requer controle de memória em treino offline.
- **Camada `detection` (Motor LightGBM / TreeSHAP / ISA-18.2):**
  - Adotar métricas de **detecção precoce no transiente ($t_1, t_2, t_3$)** além de F1/acurácia amostra a amostra: detectar rápido ($t_1$ pequeno) com alta consistência consecutiva ($t_2$) garante tempo útil de reação ($t_3$) antes do estado estacionário da falha.
  - Considerar janelas multi-escala (ou específicas por família de falha: ~5 min / 300 s para dinâmicas rápidas como PCK e *slugging*; 15–20 min / 900–1200 s para BSW e hidratos).
  - Os fenômenos de **chattering** observados nas Classes 4 e 5 validam diretamente a necessidade da máquina de estados **ISA-18.2** (temporizadores de *pick-up* / *drop-out* / banda morta) equivalente ao *time-consistency filter* de 120 s proposto na Seção 5.6.2.
- **Camada `ui` (Sala de Controle):**
  - Exibir estado de qualidade do sensor (`FROZEN`, `OFFLINE/NaN`) lado a lado com o alarme para evitar que o operador confie cegamente em alarmes causados por queda/ativação de `QGL` ou `P-PDG`.
  - Mostrar estabilidade temporal do alarme (ex.: barra de consistência / tempo em estado transiente vs. estacionário) para construir confiança operacional e evitar fadiga de alarme.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: A numeração de página do arquivo PDF tem deslocamento de +14 páginas em relação à numeração impressa do corpo do texto a partir do Capítulo 1).*

| Seção / Elemento | Páginas (Impressas) | Páginas (PDF) | Conteúdo-Chave |
| :--- | :---: | :---: | :--- |
| **Pré-textuais (Abstract, Sumário, Listas)** | iii – xiii | 3 – 13 | Resumo, índice de figuras/tabelas, abreviações |
| **Cap. 1 — Introduction** | 1 – 4 | 15 – 18 | CBM, AEM ($20B/ano), estado da arte, contribuições |
| **Cap. 2 — Machine Learning** | 5 – 12 | 19 – 26 | Supervisionado/NN, Tabela 2.1 (features estatísticas), PCA, DT, RF |
| **Cap. 3 — Data Analysis** | 13 – 21 | 27 – 35 | Esquema do poço/ANM (Figs. 3.1–3.2), 3W dataset, Tabela 3.1, desafios (`unlabeled`, `missing/frozen`, `hand-drawn`, Figs. 3.3–3.7) |
| **Cap. 4 — Methodology** | 23 – 33 | 37 – 47 | Framework (Fig. 4.1), split 70/30 (Tab. 4.1), `NaN`/unlabeled (Tab. 4.2), janela deslizante $s=1$ (Fig. 4.2), PCA $\tau=0{,}99$ (Fig. 4.3), RF, Group K-Fold CV (Figs. 4.5–4.6) |
| **Cap. 5 — Implementation and Results** | 35 – 52 | 49 – 66 | Exp. 1 Grid Search (Fig. 5.1, Tab. 5.1); Exp. 2 *Fault vs Normal* (Tabs. 5.2–5.5, Figs. 5.2–5.7); Exp. 3 *Fault vs Not Fault* (Tabs. 5.6–5.9, Figs. 5.8–5.10); Discussão `QGL` e *time-consistency filter* 120 s (Fig. 5.11) |
| **Cap. 6 — Conclusion and Future Work** | 53 – 54 | 67 – 68 | Conclusões e recomendação futura de XGBoost e **LightGBM** |
| **Appendix A — Grid Search on rolling window size** | 55 – 58 | 69 – 72 | Curvas de acurácia por tamanho de janela $N \in [100..1200]$ para classes 1, 2, 3, 4, 5, 6 e 8 (Figs. A.1–A.7) |
| **Bibliography** | 59 – 61 | 73 – 75 | 34 referências bibliográficas (Vargas [32], Marins [20, 21], Breiman [6], Louppe [19], etc.) |
