---
title: "Detecção de Problemas de Garantia de Escoamento a Partir da Utilização de Ferramentas de Aprendizado de Máquina"
author: "Mayara de Jesus Rocha Santos"
advisor: "Profª. Drª. Fabiana Rodrigues Leta (PGMEC/UFF)"
year: 2020
institution: "Universidade Federal Fluminense (UFF) — Programa Francisco Eduardo Mourão Saboya de Pós-Graduação em Engenharia Mecânica (PGMEC)"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 118
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_mayara_santos.pdf"
classes_3w_covered: [0, 3, 4, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "QGL"]
models_evaluated: ["GMM (Gaussian Mixture Models)", "Naive Bayes (KDE)", "AdaBoost", "Árvore de Decisão (CART/rpart)", "Random Forest"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Detecção de Problemas de Garantia de Escoamento a Partir da Utilização de Ferramentas de Aprendizado de Máquina

**Ficha Técnica Resumida**
- **Autora:** Mayara de Jesus Rocha Santos
- **Orientadora:** Profª. Drª. Fabiana Rodrigues Leta (PGMEC/UFF)
- **Instituição / Programa:** UFF — Escola de Engenharia, PGMEC (Área de Termociências), Niterói, RJ
- **Tipo / Ano:** Dissertação de Mestrado em Engenharia Mecânica, outubro de 2020 (118 páginas no PDF)
- **Fomento:** Petrobras / ANP / UFF (Projeto nº 21354-6) e CAPES

---

## 1. Problema, Escopo e Contribuição Central

A dissertação investiga como **detectar e distinguir quatro problemas críticos de Garantia de Escoamento (*Flow Assurance*)** em poços *offshore* a partir de séries temporais **exclusivamente reais (`WELL`)** do *3W Dataset* (Vargas et al., 2019), avaliando inclusive a **transferibilidade de modelos entre poços diferentes** (*cross-well generalization*).

Para isolar anomalias com mecanismos ou sintomas fisicamente semelhantes, o estudo é estruturado em **dois blocos experimentais**:
- **Bloco 1 — Restrição do diâmetro de escoamento por deposição de sólidos:**
  - **Formação de Hidratos (`8` / `108`):** analisada nos **Poços 20** (abril/2012) e **21** (maio/2017), selecionados entre os 3 poços disponíveis por maior completude de sensores.
  - **Incrustação na Válvula CKP (`7` / `107`):** analisada nos **Poços 01** (contém classes `0`, `107` e `7`) e **06** (contém apenas `0` e `107`, com maior duração de monitoramento que o Poço 01).
- **Bloco 2 — Instabilidades hidrodinâmicas multifásicas:**
  - **Slugging Severo (`3`) vs. Instabilidade de Fluxo (`4`)** (mais regime normal `0` ~1 mês antes e ~1 mês depois): analisados no **Poço 01** (ocorrência sequencial com poucas horas de diferença) e testados para generalização no **Poço 14** (instabilidade seguida de *slugging* em < 1 dia).

**Contribuições principais:**
1. Caracterização física e estatística detalhada das respostas de sensores de fundo, ANM e *topside* durante hidratos, incrustação, *slugging* e instabilidade de fluxo.
2. Evidência empírica de que modelos treinados em um poço **generalizam bem para hidratos** entre poços normalizados (Poço 20 $\rightarrow$ Poço 21), mas **falham fortemente na transferência entre poços** para incrustação (Poço 01 $\rightarrow$ Poço 06) e para *slugging*/instabilidade (Poço 01 $\rightarrow$ Poço 14).

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### 2.1 Bloco 1: Hidrato (`8`) vs. Incrustação em CKP (`7`)
Ambas as anomalias reduzem a área de passagem e elevam pressões a montante, mas apresentam assinaturas térmicas e de linha de serviço claramente distintas:

- **Formação de Hidrato (Poços 20 e 21):**
  - Ocorre sob **baixa temperatura ($< 20^\circ\text{C}$) e pressão moderada a alta ($> 10\text{ bar}$)** em 4 fases: emulsão de água $\rightarrow$ nucleação de cristais $\rightarrow$ aglomeração $\rightarrow$ tamponamento (*plug*).
  - **Assinatura nos sensores (Tabela 5 e Tabela 6):**
    - `T-TPT` cai drasticamente (variação total de **$-57{,}17^\circ\text{C}$** no Poço 20 e **$-19{,}03^\circ\text{C}$** no Poço 21). No Poço 20 (Naive Bayes), média cai de **$61{,}50^\circ\text{C}$** (Normal) $\rightarrow$ **$38{,}25^\circ\text{C}$** (Transiente) $\rightarrow$ **$9{,}65^\circ\text{C}$** (Hidrato, próximo à temperatura do fundo do mar).
    - `P-PDG` e `P-TPT` aumentam gradualmente: no Poço 20, `P-PDG` sobe de $2{,}159 \times 10^9\text{ Pa} \rightarrow 2{,}232 \times 10^9\text{ Pa} \rightarrow 2{,}306 \times 10^9\text{ Pa}$; `P-TPT` sobe de $6{,}791 \times 10^8\text{ Pa} \rightarrow 12{,}51 \times 10^8\text{ Pa} \rightarrow 17{,}76 \times 10^8\text{ Pa}$ (amplitude total $+1{,}15 \times 10^9\text{ Pa}$ no Poço 20 e $+1{,}13 \times 10^9\text{ Pa}$ no Poço 21). *(Obs.: os valores absolutos de Pa reproduzem exatamente as Tabelas 5 e 6 da dissertação).*
    - `P-MON-CKP` aumenta ($+2{,}21 \times 10^6\text{ Pa}$ no Poço 20; $+2{,}25 \times 10^6\text{ Pa}$ no Poço 21), embora com comportamento difuso/errático durante o transiente.
    - `P-JUS-CKGL` sobe ($+0{,}19 \times 10^9\text{ Pa}$ no Poço 20; $+0{,}27 \times 10^9\text{ Pa}$ no Poço 21) e `QGL` cai ($-0{,}06\text{ m}^3/\text{s}$ no Poço 20; $-0{,}07\text{ m}^3/\text{s}$ no Poço 21; no Poço 20 cai de $0{,}0567 \rightarrow 0{,}029 \rightarrow 0{,}0002\text{ m}^3/\text{s}$).
- **Incrustação na CKP (Poços 01 e 06):**
  - Precipitação mineral ($\text{CaCO}_3, \text{BaSO}_4, \text{SrSO}_4, \text{CaSO}_4$) na válvula *choke* devido a quedas de pressão/temperatura e incompatibilidade de águas.
  - **Assinatura nos sensores (Tabela 5 e Tabela 7):**
    - Queda térmica muito mais suave que em hidratos: `T-TPT` varia apenas **$-0{,}6^\circ\text{C}$** (Poço 01: $118{,}1 \rightarrow 117{,}9 \rightarrow 117{,}7^\circ\text{C}$) e **$-0{,}67^\circ\text{C}$** (Poço 06); `T-JUS-CKP` cai **$-3{,}66^\circ\text{C}$** (Poço 01: $73{,}92 \rightarrow 72{,}43 \rightarrow 70{,}86^\circ\text{C}$) e **$-1{,}54^\circ\text{C}$** (Poço 06).
    - `P-MON-CKP` oscila e cresce gradualmente ($+4{,}95 \times 10^5\text{ Pa}$ no Poço 01: $5{,}35 \rightarrow 5{,}50 \rightarrow 5{,}66\text{ MPa}$; $+3{,}23 \times 10^5\text{ Pa}$ no Poço 06).
    - `P-TPT` demora a responder no início do transiente, subindo depois ($+3{,}99 \times 10^5\text{ Pa}$ no Poço 01: $13{,}32 \rightarrow 13{,}48 \rightarrow 13{,}59\text{ MPa}$; $+1{,}2 \times 10^5\text{ Pa}$ no Poço 06).
    - `P-JUS-CKGL` apresentou **comportamento divergente entre poços**: caiu no Poço 01 ($-0{,}19$, valor da Tabela 5 sem potência explícita; Tabela 7 reporta média $\sim 3{,}38\text{ MPa}$ com notação $10^6/10^9$) e subiu ao longo do transiente no Poço 06 ($+0{,}27$).

### 2.2 Bloco 2: Slugging Severo (`3`) vs. Instabilidade de Fluxo (`4`) no Poço 01
No Poço 01 (`P-PDG = 0`, `QGL = 0`, `T-JUS-CKGL` ausente), foram comparados quatro regimes cronológicos (Tabela 8):

| Variável (Poço 01) | Normal Antes (~1 mês) | Slugging (`3`) | Instabilidade (`4`) | Normal Depois (~1 mês) |
|---|---:|---:|---:|---:|
| `P-TPT` (MPa) | 13,890229 (13,8–13,9) | 14,062885 (13,6–14,5) | 14,057236 (13,4–14,7) | 14,182689 (13,9–14,3) |
| `T-TPT` ($^\circ\text{C}$) | 117,6 ($\Delta 0{,}2^\circ\text{C}$) | 117,0 ($\Delta 1{,}6^\circ\text{C}$) | 117,0 ($\Delta 2{,}0^\circ\text{C}$) | 116,5 ($\Delta 1{,}1^\circ\text{C}$) |
| `P-MON-CKP` (MPa) | 5,840973 (5,7–5,9) | 6,029063 (5,7–6,2) | 6,039816 (até 6,3) | 6,084081 |
| `T-JUS-CKP` ($^\circ\text{C}$) | 70,0 ($\Delta < 1^\circ\text{C}$) | 69,26 (66,93–70,92) | 69,10 (66,93–70,92) | 68,13 (67,57–68,62) |
| `P-JUS-CKGL` (MPa) | 3,402194 | 3,245779 | 3,246440 | 3,416956 |

**Achados físicos fundamentais do Bloco 2:**
1. **Não-estacionariedade / Histerese do patamar normal:** Após o episódio de *slugging* + instabilidade, o poço **não retornou ao mesmo patamar de pressão e temperatura** observado 1 mês antes (nem mesmo 2 meses depois) — `P-TPT` e `P-MON-CKP` permaneceram mais altos e `T-TPT` / `T-JUS-CKP` mais baixos.
2. **Periodicidade vs. Amplitude:** No *slugging*, `P-TPT` e `P-MON-CKP` exibem oscilações periódicas; na instabilidade de fluxo, a amplitude de pressão cresce ainda mais (período menos regular em `P-MON-CKP`), enquanto `T-TPT` passa a oscilar mais fortemente na transição de *slugging* para instabilidade.
3. **Sinal sutil em `P-JUS-CKGL`:** Embora quase sem oscilação de alta frequência, `P-JUS-CKGL` mudou de patamar entre *slugging* e instabilidade (subiu ligeiramente entre 3 e 4, diferenciando 100% as duas classes no Poço 01).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

Seguindo a metodologia **CRISP-DM** em ambiente **RStudio** (linguagem R; pacotes `caret`, `naivebayes`, `adabag`, `janitor`, `bnlearn`, `rpart.plot`, `randomForest`, `ggplot2`, `reshape2`, `corrplot`):

1. **Seleção de Poços e Remoção de Variáveis Ausentes/Nulas:**
   - **Poços de Hidrato (20 e 21):** excluídas `T-JUS-CKGL` e `T-JUS-CKP` (ausentes); usadas **6 variáveis de sensores** (`P-PDG`, `P-TPT`, `T-TPT`, `P-MON-CKP`, `P-JUS-CKGL`, `QGL`) + `class` (`7` colunas além de `timestamp`).
   - **Poços de Incrustação (01 e 06):** excluídas `P-PDG` (nula no 01 / negativa no 06), `QGL` (nula) e `T-JUS-CKGL` (ausente); usadas **5 variáveis de sensores** (`P-TPT`, `T-TPT`, `P-MON-CKP`, `T-JUS-CKP`, `P-JUS-CKGL`) + `class`.
   - **Bloco 2 (Poços 01 e 14):** remoção da coluna `timestamp` e de variáveis não comuns aos dois poços; remoção de linhas com `NA`. No Poço 01, como as classes `3` e `4` não possuem rótulo `0` nem transiente `10X` nos respectivos arquivos, os arquivos de `slugging` (`3`) e `instabilidade` (`4`) foram concatenados manualmente em um dataset binário.
2. **Normalização para Transferência Entre Poços (Experimentos 2 e 4 do Bloco 1):**
   - Cada variável de um poço é dividida pela **média da classe normal (`0`)** desse próprio poço:
     $$x_{\text{norm}} = \frac{x}{\mu_{\text{normal}}}$$
   - Assim, valores normais oscilam próximos de `1`, enquanto estados transiente e anormal desviam acima ou abaixo de `1`, permitindo comparar poços de reservatórios e lâminas d'água distintos.
   - *(No Experimento 4, Poço 01 $\rightarrow$ Poço 06, a classe `7` foi removida do Poço 01 porque o Poço 06 só possuía `0` e `107`, garantindo matriz de confusão quadrada $2\times 2$).*
3. **Estratégia de Janelamento e Split:**
   - **Não foi utilizado janelamento deslizante** para extração de atributos nos classificadores: a classificação foi feita **ponto a ponto (observação instantânea)** após remoção de `timestamp` e `NA`.
   - Nos experimentos intra-poço (Bloco 1 Exp. 1 e 3; Bloco 2 Exp. 2): divisão aleatória **70% treino / 30% teste** sobre todas as linhas do mesmo poço (optou-se por holdout em vez de $k$-fold por receio de classes raras ficarem ausentes em folds aleatórios).
   - Nos experimentos inter-poços (Bloco 1 Exp. 2 e 4; Bloco 2 Exp. 3): **100% de um poço no treino e 100% de outro poço no teste**.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Features
Foram utilizados exclusivamente os **valores instantâneos (ou normalizados pela média normal)** das variáveis de sensores disponíveis em cada bloco (sem cálculo de derivadas, médias móveis, variâncias em janela ou espectro).

### 4.2 Algoritmos Avaliados
1. **GMM (*Gaussian Mixture Models*):** agrupamento probabilístico ajustado por mistura de $k$ gaussianas; observou-se que a classe transiente (`10X`) exigiu quantidade significativamente maior de componentes de mistura.
2. **Naive Bayes (`naivebayes`):** configurado com estimação não paramétrica de densidade condicional via **KDE (*Kernel Density Estimation*)** para maior generalização.
3. **AdaBoost (`adabag`):** comitê com **5 iterações** usando árvores de decisão como classificadores fracos.
4. **Árvore de Decisão (`rpart` / CART):** interpretável; revelou as regras de limiar por variável:
   - Hidrato (Poço 20): usou **apenas `P-PDG`** na árvore (Fig. 28).
   - Incrustação (Poço 01): usou **`P-JUS-CKGL` e `T-JUS-CKP`** repetidamente (Fig. 34).
   - *Slugging* vs. Instabilidade (Poço 01): usou **apenas `P-JUS-CKGL`** (Fig. 48).
5. **Random Forest (`randomForest`):** floresta CART com **300 árvores** no Poço 20 e **< 25 árvores** no Poço 01; forneceu ranking de importância via *Mean Decrease Gini*:
   - Hidrato (Poço 20): `P-PDG` (dominante) $\rightarrow$ `T-TPT` $\rightarrow$ `QGL`.
   - Incrustação (Poço 01): `P-JUS-CKGL` e `T-JUS-CKP` (dominantes).
   - *Slugging* vs. Instabilidade (Poço 01): `P-JUS-CKGL` (amplamente dominante), seguida pelas variáveis da ANM (`P-TPT`, `T-TPT`).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

A métrica principal foi o **$F_1$-score** (junto à análise das matrizes de confusão).

### 5.1 Bloco 1: Hidratos (Poços 20 e 21) e Incrustação (Poços 01 e 06)

| Algoritmo | Exp. 1: Hidrato Poço 20 (70/30) | Exp. 2: Hidrato Poço 20 $\rightarrow$ Poço 21 (Normalizado) | Exp. 3: Incrustação Poço 01 (70/30) | Exp. 4: Incrustação Poço 01 $\rightarrow$ Poço 06 (Normalizado, 2 classes) |
|---|---:|---:|---:|---:|
| **GMM** | 99,23% (16 `108` $\rightarrow$ `8`) | "Tão bom quanto Poço 20" *(ver nota)* | 91,55% (confunde `0` e `107`) | $< 50\%$ |
| **Naive Bayes (KDE)** | 97,66% (44 `108` $\rightarrow$ `8`) | **97,86%** (140 `108` $\rightarrow$ `8`) | 94,62% (erros em `107` $\rightarrow$ `0`) | **87%** (único $> 80\%$) |
| **AdaBoost (5 iter.)** | **100%** | "Tão bom quanto Poço 20" *(ver nota)* | **100%** | $< 50\%$ |
| **Árvore de Decisão** | **100%** (só `P-PDG`) | "Tão bom quanto Poço 20" *(ver nota)* | 97,80% (erros simétricos `107` $\leftrightarrow$ `7`) | $< 50\%$ |
| **Random Forest** | **100%** (300 árvores) | "Tão bom quanto Poço 20" *(ver nota)* | **100%** (< 25 árvores) | $< 50\%$ |

> **Nota sobre valores em figuras:** Na dissertação, os valores numéricos detalhados por modelo das matrizes de confusão dos Experimentos 2 (Fig. 30, p. 80) e 4 (Fig. 37, p. 86) estão embutidos em imagens sem texto extraível via `page_text`. Os números e faixas reportados acima (`97,86%`, `87%`, `< 50%`, `> 80%`) provêm diretamente do texto dissertativo nas páginas 80–81, 85–87 e 107–109.

### 5.2 Bloco 2: Slugging (`3`) vs. Instabilidade de Fluxo (`4`)

| Algoritmo | Exp. 2: Poço 01 (70/30, classes `3` vs `4`) | Exp. 3: Poço 01 $\rightarrow$ Poço 14 (classes `3` vs `4`) |
|---|---:|---:|
| **GMM** | **99,06%** (algumas `4` $\rightarrow$ `3`) | **41,66%** (acertou só `3`, classe majoritária) |
| **Naive Bayes** | **100%** | Falhou (classificou `3` como `4`; acertou só `4`) |
| **AdaBoost** | **100%** | Falhou (classificou `3` como `4`; acertou só `4`) |
| **Árvore de Decisão** | **100%** (só `P-JUS-CKGL`) | Falhou (classificou `3` como `4`; acertou só `4`) |
| **Random Forest** | **100%** | Falhou (classificou `3` como `4`; acertou só `4`) |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha de *Data Leakage* e Falso 100% Intra-Poço (`detection`):**
   - Os *F1-scores* de **99%–100%** nos experimentos intra-poço (Exp. 1 e 3 do Bloco 1; Exp. 2 do Bloco 2) decorrem de **split aleatório ponto-a-ponto (70/30) a 1 Hz dentro da mesma série temporal**, sem janelamento e sem separação por evento/poço. Observações separadas por 1 segundo têm valores quase idênticos, permitindo que uma única árvore memorize o patamar absoluto de `P-PDG` ou `P-JUS-CKGL` daquele dia específico.
   - A prova definitiva está nos **Experimentos 4 (Bloco 1) e 3 (Bloco 2)**: quando o mesmo modelo de árvore/RF foi testado em um poço diferente (Poço 06 ou Poço 14), o $F_1$ despencou de **100% para $< 50\%$**.
   - **Lição para o LightGBM:** *Nunca* usar split aleatório linha-a-linha no 3W. Avaliar sempre por **Leave-One-Well-Out / GroupKFold por instância**, e não depender de valores brutos absolutos de `P-JUS-CKGL` ou `P-PDG`.

2. **Perigo de Confundir Artefato do Poço com Assinatura Física (`detection` + `TreeSHAP`):**
   - No Bloco 2, a Árvore de Decisão e o *Random Forest* deram importância esmagadora a `P-JUS-CKGL` para separar `slugging` de `instabilidade`, simplesmente porque no Poço 01 houve uma pequena deriva de patamar nessa linha nesse evento específico — embora fisicamente `P-JUS-CKGL` esteja na linha de *gas lift* (com `QGL = 0`) e não oscile com o *slug*! Ao testar no Poço 14, o modelo colapsou.
   - **Lição para o 3W Well Copilot:** Ao usar **TreeSHAP**, validar se as features mais importantes têm **nexo causal físico** (ex.: periodicidade/FFT e amplitude de `P-TPT` e `P-MON-CKP` para distinguir *slugging* de instabilidade, em vez de patamar estático de `P-JUS-CKGL`). Sem features temporais (janela deslizante com FFT/autocorrelação/derivadas), classificadores instantâneos não capturam periodicidade.

3. **Normalização pela Média Normal e Histerese Pós-Falha (`replay` + `detection`):**
   - A normalização $x / \mu_{\text{normal}}$ funcionou muito bem para hidratos (Poço 20 $\rightarrow$ Poço 21: $F_1 \ge 97{,}86\%$), onde a assinatura relativa (queda acentuada de `T-TPT` e subida forte de `P-PDG`/`P-TPT`) é dominante.
   - Porém, a Tabela 8 revela um fato operacional crucial para o nosso **Replay 1 Hz** e **baselines dinâmicos**: **após eventos de *slugging*/instabilidade, o poço não volta ao mesmo patamar normal anterior** (histerese/mudança de regime permanente mesmo 1–2 meses depois). Modelos baseados em $\mu_{\text{normal}}$ fixa sofrem *concept drift* e precisam de janela móvel de referência normal (*baseline* adaptativo) ou features baseadas em variação relativa/derivadas.

4. **Classe Transiente (`10X`) é o Gargalo Real (`detection` + `ui`):**
   - Em todas as matrizes de confusão com erros (GMM, Naive Bayes, Árvore no Poço 01), a classe `0` e a classe `c` estabilizada raramente se confundem; quase todos os erros ocorrem nas fronteiras do **transiente (`10X`)** (antecipando falha ou atrasando saída do normal). A autora recomenda modelos que tendam a **antecipar** a detecção do transiente para dar tempo hábil de manobra ao operador.

5. **Conhecimento para o Agente RAG de SOPs (`agent_rag`):**
   - **Hidrato:** remoção via **despressurização hidráulica** (método mais comum em bloqueio total), **inibição química** (metanol/MEG em obstrução parcial) ou **aquecimento térmico**; locais críticos de acúmulo de água: saída da ANM, *manifold*, depressões do leito marinho, base do *riser* e *chokes*, especialmente após *shutdown* (*cold restart*).
   - **Incrustação:** prevenção por unidade de remoção de sulfatos na água de injeção e procedimento de *squeeze* de inibidores; remediação por **acidificação química** (mais barata e estimula o poço) ou **remoção mecânica** com broca/sonda (cara); atenção a depósitos radioativos ($\text{RaSO}_4$).
   - **Slugging:** mitigação por *self-gas lifting* na base do *riser*, *slug catcher*, condicionadores de fluxo, restrições locais ou homogeneizadores.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

*(Nota: a paginação do PDF coincide com a numeração impressa a partir do Capítulo 1 na p. 17).*

- **Pré-textuais** (pp. 1–16): Capa, Folha de Aprovação, Agradecimentos, Resumo, Abstract, Sumário, Lista de Figuras (pp. 11–13), Lista de Tabelas (p. 14), Lista de Abreviaturas (p. 15) e Glossário (p. 16).
- **Capítulo 1 – Introdução** (pp. 17–24): Revisão de IA em O&G, contextualização de *Flow Assurance*, problema, 4 questões de pesquisa, objetivos, delimitação e contribuição.
- **Capítulo 2 – Revisão Teórica: Engenharia de Petróleo** (pp. 25–42): Produção *offshore* e sensores (PDG, TPT, CKP, GL — Figs. 1–2), Garantia de Escoamento: Hidratos (pp. 29–34, Figs. 3–5), Incrustação (pp. 34–37, Fig. 6), Instabilidade de Fluxo e padrões multifásicos (pp. 37–39, Fig. 7) e *Slugging* (pp. 39–42, Fig. 8).
- **Capítulo 3 – Revisão Teórica: Aprendizado de Máquina** (pp. 43–57): KDD, supervisionado/não supervisionado, holdout vs. $k$-fold, AdaBoost, Naive Bayes, GMM, Árvore de Decisão, Random Forest e métricas (Matriz de Confusão, Precision, Recall, Specificity, $F_1$, Acurácia).
- **Capítulo 4 – Metodologia** (pp. 58–65): CRISP-DM, dicionário das variáveis do 3W (Tabela 2, p. 59), plano experimental Blocos 1 e 2 (Tabela 3, p. 61), normalização pela média normal e pacotes R (Tabela 4, pp. 64–65).
- **Capítulo 5 – Resultados e Discussão** (pp. 66–105):
  - **5.1 Bloco 1 (Hidrato e Incrustação)** (pp. 66–87): Estatísticas e séries dos Poços 20, 21, 01, 06 (Tabela 5, p. 75); Exp. 1–4 (Tabelas 6–7, Figs. 23–37).
  - **5.2 Bloco 2 (*Slugging* e Instabilidade)** (pp. 87–105): Médias dos 4 estados no Poço 01 (Tabela 8, p. 88), análise temporal por sensor (Figs. 38–46), Exp. 2 Poço 01 (Figs. 47–49) e Exp. 3 Poço 14 (Fig. 50).
- **Capítulo 6 – Considerações Finais e Referências** (pp. 106–118): Síntese, conclusões por sensor/algoritmo, desafios em tempo real e bibliografia.
