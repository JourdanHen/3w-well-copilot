---
title: "Análise Comparativa de Métodos para Detecção de Eventos em Séries Temporais"
author: "Luciana Escobar Gonçalves Vignoli"
advisor: "Laura Silva de Assis (Orientadora); Eduardo Soares Ogasawara (Coorientador)"
year: 2021
institution: "Centro Federal de Educação Tecnológica Celso Suckow da Fonseca (CEFET/RJ) - Programa de Pós-Graduação em Ciência da Computação (PPCIC)"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 89
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_luciana_vignoli.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["DE (Decomposição)", "NA (Normalização Adaptativa)", "KNN-CAD", "KNN-LDCD", "GARCH", "EWMA", "PEWMA", "SD-EWMA", "TSSD-EWMA", "SCP (Seminal Change Point)", "CF (ChangeFinder)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Análise Comparativa de Métodos para Detecção de Eventos em Séries Temporais

**Ficha Técnica Resumida:**
- **Autora:** Luciana Escobar Gonçalves Vignoli (Mestrado em Ciência da Computação, CEFET/RJ, Fevereiro de 2021).
- **Orientação:** Profa. D.Sc. Laura Silva de Assis e Prof. D.Sc. Eduardo Soares Ogasawara.
- **Escopo Geral:** Estudo comparativo sistemático e unificado de **11 métodos de detecção de eventos** (anomalias e pontos de mudança) implementados no framework **Harbinger** (Salles et al., 2020) em R, avaliados por **7 métricas** (incluindo duas métricas temporais originais de distância *a priori* e *a posteriori*) sobre 3 conjuntos de dados: **Água** (GECCO 2018, sintético), **Yahoo Webscope** (A1–A4, real e sintético) e **Petrobras 3W Dataset** (real).

---

## 1. Problema, Escopo e Contribuição Central

A dissertação aborda o desafio de selecionar o método de detecção de eventos mais adequado às propriedades estatísticas de uma série temporal, dado que métodos especializados em anomalias pontuais ou estacionárias frequentemente falham ou geram falsos positivos diante de *change points*, heterocedasticidade ou *concept drift*.

### Contribuições Centrais
1. **Revisão Sistemática (Scopus + Snowballing):** Seleção e taxonomia de 43 trabalhos dentre 346 artigos iniciais sobre detecção de anomalias, pontos de mudança e *motifs* em cenários *batch* e *streaming*, univariados e multivariados.
2. **Metodologia EDMC (*Event Detection Methods Comparison*) no framework Harbinger:** Pipeline padronizado para parametrizar, executar e comparar 11 detectores heterogêneos de forma justa.
3. **Proposição de Métricas Temporais de Proximidade (*a priori* e *a posteriori*):** Além de F1, acurácia balanceada, acertos, FP e tempo de execução, introduz medidas de quão cedo (antecipação *a priori*) ou tarde (atraso *a posteriori*) um detector sinaliza o primeiro evento real da série — crucial para intervenção operacional em poços offshore.
4. **Avaliação empírica em larga escala:** 590 séries iniciais (376 sintéticas + 214 séries reais), reduzidas a 578 séries válidas após remoção de 12 séries nulas, gerando 44.506 valores de avaliação.

### Versão e Instâncias do 3W Utilizadas
- **Versão:** 3W Dataset v1 (Vargas et al., 2019).
- **Instâncias utilizadas:** Apenas **séries reais** de poços da Petrobras (*"contendo eventos reais indesejáveis em processos de exploração poços de petróleo"* — Seção 6.2, p. 48 e 6.2.4, p. 51). Embora mencione que o 3W contém dados simulados e desenhados à mão para mitigar desbalanceamento, os experimentos focaram em **214 séries reais** univariadas (extraídas das variáveis dos poços).
- **Classes de eventos avaliadas (Tabela 6.3, p. 51):** Tipos **1** (Aumento abrupto da BSW), **2** (Fechamento espúrio da DHSV), **5** (Perda rápida de produtividade), **6** (Restrição rápida em PCK), **7** (Escala/Incrustação em PCK) e **8** (Hidrato na linha de produção). Tipos **3** e **4** não foram incluídos.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Taxa de amostragem e horizonte temporal:** As medições no 3W são coletadas a **1 Hz** (a cada segundo), de modo que as distâncias *a priori* e *a posteriori* reportadas correspondem diretamente a segundos de antecipação ou atraso.
- **Raridade extrema dos eventos no 3W (Tabela 6.4, p. 52):** Cada série avaliada possui apenas **1 marcação de evento** de referência, correspondendo a frações mínimas do total de observações:

| Classe 3W | Descrição do Evento | Variáveis no Arquivo | Média de Observações (Mín–Máx) | Eventos Marcados | % de Eventos |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Tipo 1** | Aumento abrupto da BSW | 10 | 23.659 (10.751–49.394) | 1 | 0,004% |
| **Tipo 2** | Fechamento espúrio da DHSV | 10 | 7.120 (1.703–17.923) | 1 | 0,014% |
| **Tipo 5** | Perda rápida de produtividade | 10 | 20.554 (1.440–48.905) | 1 | 0,005% |
| **Tipo 6** | Restrição rápida em PCK | 10 | 9.035 (1.079–24.370) | 1 | 0,011% |
| **Tipo 7** | Escala em PCK | 10 | 79.847 (44.150–126.263) | 1 | 0,001% |
| **Tipo 8** | Hidrato na linha de produção | 10 | 30.364 (15.688–51.199) | 1 | 0,003% |

- **Dinâmica operacional e criticidade da antecipação (Seção 6.4.4, p. 63–64):**
  - Eventos reais no 3W exibem diferentes semânticas e magnitudes (podendo ocorrer sequencial e concomitantemente entre sensores).
  - No **Tipo 1 (BSW)**, embora o aumento gradual de água e sedimentos ao longo do ciclo do poço seja esperado, um aumento abrupto compromete a produtividade. Um atraso como o do `ChangeFinder` (5.178 s / ~1h30min antes? — o texto cita atraso médio de ~1h30min, enquanto Tabela 6.13 indica *a posteriori* de 8.069 s ≈ 2h14min) torna a intervenção tardia demais; o desejável é detectar **minutos antes** para permitir decisão de fechamento/parada antes da propagação do problema.
- **Regimes e falhas de sensores:** A dissertação executa análise **univariada** por variável/série individual (não explora rótulos transientes `+100` em classificação supervisionada nem modelagem multivariada conjunta).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Pré-processamento
- **Remoção de séries lineares/constantes:** Séries reais do 3W com comportamento linear ou sem variação significativa nos dados foram removidas antes da execução.
- **Critério de comparabilidade:** Séries em que menos de 3 dos 11 métodos produziram resultados foram descartadas (12 séries nulas removidas do total de 590 séries entre todos os datasets).
- **Valores ausentes (`NaN`):** Tratados por função de **omissão preservando índices originais** para manter a continuidade temporal da série.

### 3.2 Janelamento e Protocolo Experimental
- **Modo de execução:** **Batch** (análise retrospectiva da série completa, embora vários métodos testados — como `CF`, `EWMA`, `PEWMA`, `SD-EWMA`, `TSSD-EWMA`, `KNN-CAD`, `KNN-LDCD` — tenham formulação compatível com *streaming*).
- **Seleção empírica do tamanho da janela $w$ (Seção 6.3, Tabela 6.5, p. 52–53):**
  - Testados $w \in \{10, 50, 100\}$ nas duas primeiras séries válidas de cada dataset usando 3 métodos representativos (`NA` média móvel, `KNN-CAD` distância, `EWMA` exponencial) e avaliados por *acertos* e *distância a priori*.
  - **$w = 50$** obteve o melhor desempenho global (8 melhores marcas vs. 5 para $w=10$ e 4 para $w=100$) e foi adotado como padrão.
- **Não há *split* supervisonado clássico (treino/teste) com risco de *leakage* por embaralhamento**, pois os 11 métodos são **não supervisionados / estatísticos** (com janela inicial de calibração `n.train` nos métodos baseados em EWMA e KNN conformal).

---

## 4. Engenharia de Atributos (Features) e Modelos

Não há extração manual de vetor de *features* tabulares; cada método opera diretamente sobre a série temporal univariada $y = \langle y_1, \dots, y_n \rangle$ dentro da janela deslizante:

1. **DE (Decomposição):** Decompõe em tendências ($\eta_t$), sazonalidade ($S_t$) e resíduo ($\hat{y}_t = y_t - \eta_t - S_t$), aplicando detecção de anomalias no resíduo (parâmetro `max_anoms`).
2. **NA (Normalização Adaptativa, Ogasawara et al., 2010):** Converte séries não estacionárias heterocedásticas em estacionárias usando janelas deslizantes disjuntas sobre média móvel $\eta_t$, remove *outliers* e normaliza preservando volatilidades locais (parâmetro `w`).
3. **GARCH (Generalized Autoregressive Conditional Heteroscedasticity):** Modela volatilidade condicional $\sigma_t^2 = \sigma_t + \sum_{j=1}^p \Phi_j \sigma_{t-j}^2 + \sum_{j=1}^q \Theta_j \eta_{t-j}^2$ via pacote R `rugarch` (`mean.model`, `variance.model`, `distribution.model`) para detectar anomalias de volatilidade.
4. **SCP (Seminal Change Point, Guralnik & Srivastava, 1999):** Ajusta regressões polinomiais/lineares antes e depois do ponto central $v = |sw|/2$ da janela; detecta ponto de mudança se a soma dos erros quadráticos partidos for significativamente menor que o ajuste da janela inteira (parâmetro `w`).
5. **CF (ChangeFinder, Takeuchi & Yamanishi, 2006):** Pipeline em duas fases: (i) modelo incremental (`mdl`: AR/ARIMA/ETS/linear) pontua desvios quadráticos (anomalias); (ii) segundo modelo sobre a média móvel (tamanho `m`) dessas pontuações detecta *change points*.
6. **EWMA / PEWMA:** Média móvel exponencial $\eta_t = \lambda y_t + (1-\lambda)\eta_{t-1}$; no PEWMA, pondera dinamicamente pela probabilidade da observação $\mu_t = \lambda(1 - \beta P_t)\mu_{t-1} + (1 - \lambda(1 - \beta P_t))y_t$ (`n.train`, `alpha0`, `beta`, `lc`).
7. **SD-EWMA / TSSD-EWMA (Raza et al., 2015):** Gráfico de controle EWMA em fase de treino e teste (`SD-EWMA`: `n.train`, `threshold`, `lc`). O `TSSD-EWMA` adiciona uma 2ª etapa com teste não-paramétrico de Kolmogorov-Smirnov ($D_n = \sup_y |F_y - S_y|$) em subsequências de tamanho `ms` para filtrar falsos positivos em ambientes não estacionários.
8. **KNN-CAD e KNN-LDCD (Conformal Anomaly Detectors):** Calculam escores de dissimilaridade usando **distância de Mahalanobis** para os $k$ vizinhos mais próximos em janela `l` e fila de calibração `n.train` (limiar `thresholda` $\in (0,1)$):
   - `KNN-CAD`: soma das distâncias dos $k$ vizinhos mais próximos.
   - `KNN-LDCD`: média das distâncias dos $k$ vizinhos mais próximos (com fila de calibração deslizante).

### Métricas Propostas pela Autora (Seção 5.5, p. 43–44)
Dividindo o conjunto de eventos detectados em anteriores ($D_{\text{priori}}$) e posteriores ($D_{\text{poster}}$) ao primeiro evento real de referência $e_1$:
- **Distância *a priori*:** $\text{priori} = |e_1 - D_{\text{priori}(u)}|$ (antecipação ao evento).
- **Distância *a posteriori*:** $\text{posteriori} = |D_{\text{poster}(u+1)} - e_1|$ (atraso após o evento).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Distância *a priori* no 3W Dataset (Tabela 6.12, p. 64 — segundos antes do evento; quanto menor e > 0, mais próximo e antes)
| Método | Tipo 1 (BSW) | Tipo 2 (DHSV) | Tipo 5 (Perda Prod.) | Tipo 6 (Restr. PCK) | Tipo 7 (Escala PCK) | Tipo 8 (Hidrato) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DE** | 288 | **1** | 588 | `*` | 2042 | 334 |
| **NA** | 1343 | 123 | 815 | 753 | 1177 | 172 |
| **GARCH** | 2963 | 2230 | 555 | 979 | 1002 | **9** |
| **SCP** | 113 | 161 | 235 | 445 | 662 | 13 |
| **CF** | 5178 | 278 | 1157 | 1982 | 790 | 773 |
| **EWMA** | 1945 | 481 | 997 | 1179 | 1054 | 279 |
| **PEWMA** | 2142 | 266 | 675 | 1097 | 496 | 234 |
| **SD-EWMA** | 954 | 258 | 696 | 1017 | 574 | 268 |
| **TSSD-EWMA** | 303 | 88 | 696 | 1168 | **106** | 268 |
| **KNN-CAD** | 101 | 55 | **85** | **103** | 219 | 37 |
| **KNN-LDCD** | **64** | 54 | **85** | **103** | 219 | 37 |

### 5.2 Distância *a posteriori* no 3W Dataset (Tabela 6.13, p. 65 — atraso em segundos após o evento; menor é melhor)
| Método | Tipo 1 (BSW) | Tipo 2 (DHSV) | Tipo 5 (Perda Prod.) | Tipo 6 (Restr. PCK) | Tipo 7 (Escala PCK) | Tipo 8 (Hidrato) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DE** | 9365 | **20** | 13993 | `*` | 16651 | **0** |
| **NA** | 5777 | 171 | 2939 | 363 | 11548 | 871 |
| **GARCH** | 7362 | 437 | 416 | 1017 | 973 | 19 |
| **SCP** | 91 | 70 | 632 | 181 | 1605 | 157 |
| **CF** | 8069 | 548 | 4824 | 1026 | 9606 | 5255 |
| **EWMA** | 6467 | 715 | 4440 | 1241 | 7262 | 3552 |
| **PEWMA** | 7468 | 552 | 2475 | 1685 | 6789 | 952 |
| **SD-EWMA** | 4852 | 371 | 766 | 734 | 2036 | 772 |
| **TSSD-EWMA** | 4852 | 371 | 766 | 754 | 2036 | 772 |
| **KNN-CAD** | 56 | 26 | **34** | **70** | **594** | 37 |
| **KNN-LDCD** | **54** | 26 | **34** | **70** | **594** | 37 |

### 5.3 F1-Score e Tempo de Execução Global (Tabela 6.14, p. 65)
| Método | F1 (Água) | F1 (Yahoo) | F1 (3W) | Tempo (Água, s) | Tempo (Yahoo, s) | Tempo (3W, s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DE** | 0,9517 | `*` | 0,9448 | 0,23 | `*` | **0,81** |
| **NA** | 0,9557 | 0,9889 | 0,9447 | 0,06 | 0,08 | 0,82 |
| **GARCH** | 0,9390 | 0,9542 | 0,9872 | 0,38 | — | 5,51 |
| **SCP** | 0,9280 | 0,9510 | 0,9231 | 2,31 | 2,47 | 44,63 |
| **CF** | 0,9603 | 0,9873 | 0,9867 | **0,03** | **0,05** | 2,65 |
| **EWMA** | 0,9688 | **0,9961** | 0,9956 | 0,36 | 0,42 | 30,43 |
| **PEWMA** | 0,9580 | 0,9915 | 0,9925 | 0,36 | 0,41 | 27,82 |
| **SD-EWMA** | 0,9673 | 0,9955 | 0,9968 | 0,54 | 0,60 | 239,89 |
| **TSSD-EWMA** | **0,9711** | 0,9956 | **0,9970** | 0,54 | 0,58 | 268,62 |
| **KNN-CAD** | 0,9641 | 0,9843 | 0,9872 | 1,04 | 0,53 | 9,19 |
| **KNN-LDCD** | 0,9632 | 0,9843 | 0,9872 | 0,48 | 0,55 | 9,35 |

### 5.4 Diagnóstico Crítico: Armadilha do F1 vs. Acurácia Balanceada (Tabela 6.15, p. 66)
Numa série desbalanceada do Yahoo A4, `TSSD-EWMA` obteve `F1 = 0,9964` (superior a `SD-EWMA` com `0,9958`), porém com `bal_acc = 0,5448`, apenas `1` acerto e atraso *a posteriori* de `854`, contra `bal_acc = 0,9958`, `11` acertos e atraso `0` do `SD-EWMA` (`FP = 2` vs. `14`). Em síntese (Tabela 6.16, p. 67), nos datasets reais (como o 3W), **DE, KNN-CAD e KNN-LDCD** lideraram (10 melhores marcas cada), seguidos por **EWMA** (8), enquanto **NA** liderou em sintéticos (7).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Armadilha Fatal de Avaliação (`detection`):**
   - **Nunca avaliar o motor LightGBM no 3W apenas por F1 global ou Acurácia padrão.** Como o 3W tem eventos que representam $0{,}001\%$–$0{,}014\%$ das amostras (ou classes transientes raras), detectores extremamente conservadores (como `TSSD-EWMA`) inflacionam o F1 para $>0{,}99$ enquanto perdem quase todos os eventos reais ou disparam com atraso inaceitável (>4.800 s).
   - **Adoção direta de métricas temporais:** Incorporar métricas equivalentes às distâncias **a priori** (tempo de antecedência útil) e **a posteriori** (latência de detecção pós-início de falha), além de **Acurácia Balanceada** e **Taxa de Falsos Alarmes (FAR / ISA-18.2)** na validação do `3W Well Copilot`.
2. **Desempenho de Métodos Conformal / KNN vs. EWMA (`detection`):**
   - Métodos baseados em suavização exponencial (`EWMA`, `SD-EWMA`, `TSSD-EWMA`) têm excelente F1 no 3W (0,9956–0,9970), mas atrasos *a posteriori* proibitivos (766–7.262 s) e alto custo computacional (até 268 s no 3W).
   - **`KNN-LDCD` / `KNN-CAD` com distância de Mahalanobis** detectaram em **26–70 s** *a posteriori* (exceto Tipo 7: 594 s) e **37–103 s** *a priori* (exceto Tipo 7: 219 s), rodando em ~9 s no 3W — forte candidato como *detector não-supervisionado auxiliar de novidade/anomalia* (ex.: para classe 9 ou eventos desconhecidos fora da supervisão do LightGBM).
3. **Limitação Univariada e Batch (`detection` / `replay`):**
   - A execução em R (`Harbinger`) foi estritamente **univariada e batch**, ignorando correlações físicas cruzadas entre sensores (ex.: `P-PDG` vs. `P-TPT` vs. `P-MON-CKP`) e sem distinguir automaticamente entre os tipos de evento 1..8 (apenas sinalizando anomalia/*change point*). O motor supervisionado multivariado LightGBM do `3W Well Copilot` resolve exatamente essa lacuna em *streaming* 1 Hz.
4. **Racionalização de Alarmes e UI (`ui`):**
   - Visualizar *quando* o alarme disparou em relação ao início do transiente (como nas marcações visuais do Harbinger na Fig. 6.3, separando anomalia pontual de mudança de regime) ajuda o operador na Sala de Controle a distinguir *spikes* de sensores de mudanças operacionais persistentes (ISA-18.2 *chattering/fleeting alarms*).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Capítulo / Seção | Conteúdo | Páginas no Documento | Páginas no PDF (1-indexed) |
| :--- | :--- | :---: | :---: |
| Capa, Folha de Rosto, Resumo, Abstract, Listas e Sumário | Metadados, listas de figuras/tabelas e estrutura | — | 1–12 |
| Cap. 1: Introdução | Motivação, algoritmos *batch* vs. *online* e escopo dos 11 métodos | 1–3 | 13–15 |
| Cap. 2: Séries Temporais | Definições (univariada, multivariada, estacionariedade, decomposição, janelas deslizantes) | 4–14 | 16–26 |
| Cap. 3: Detecção de Eventos | Anomalias (`AVE`, `DE`, `NA`, `GARCH`, `KNN-CAD`, `KNN-LDCD`), Pontos de Mudança (`SCP`, `CF`, `EWMA`, `PEWMA`, `SD-EWMA`, `TSSD-EWMA`) e *Motifs* | 15–28 | 27–40 |
| Cap. 4: Trabalhos Relacionados | Revisão sistemática Scopus (346 $\to$ 43 artigos) e taxonomia (Tabela 4.3) | 29–36 | 41–48 |
| Cap. 5: Metodologia | Pipeline `EDMC` no `Harbinger`, parâmetros (Tabelas 5.1–5.2) e 7 métricas (incl. *a priori* / *a posteriori*) | 37–47 | 49–59 |
| Cap. 6: Resultados | Ambiente, datasets (Água, Yahoo, **3W**), seleção de $w$ (Tabela 6.5) e **benchmarks 3W (Tabelas 6.12–6.16)** | 48–67 | 60–79 |
| Cap. 7: Conclusão | Síntese comparativa e direções futuras para *streaming* e ML | 68–69 | 80–81 |
| Referências Bibliográficas | Bibliografia completa (incl. Vargas et al., 2019 e Salles et al., 2020) | 70–77 | 82–89 |
