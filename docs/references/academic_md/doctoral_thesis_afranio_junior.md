---
title: "Integração humano-máquina para o monitoramento de processos industriais baseado em dados"
author: "Afrânio José de Melo Junior"
advisor: "José Carlos Costa da Silva Pinto; Maurício Melo Câmara"
year: 2023
institution: "Universidade Federal do Rio de Janeiro (UFRJ) / COPPE / Programa de Engenharia Química"
degree_type: "doctoral_thesis"
original_language: "pt"
page_count: 367
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/doctoral_thesis_afranio_junior.pdf"
classes_3w_covered: [0, 1, 2, 3, 4, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["PCA", "PLS", "CCA", "FDA", "ICA", "SFA", "ANN", "CNN", "SVM", "kNN", "Random Forest", "Decision Tree", "ESN", "SBM", "Distance Matrices"]
relevant_project_layers: ["replay", "detection", "agent_rag", "ui"]
---

# Integração humano-máquina para o monitoramento de processos industriais baseado em dados

> **Ficha técnica resumida**
> - **Autor:** Afrânio José de Melo Junior
> - **Orientadores:** Prof. José Carlos Costa da Silva Pinto; Dr. Maurício Melo Câmara
> - **Banca examinadora:** Prof. José Carlos Costa da Silva Pinto, Dr. Maurício Melo Câmara, Prof. Maurício Bezerra de Souza Júnior, Prof. Cristiano Hora de Oliveira Fontes, Dr. Fábio César Diehl
> - **Instituição / Laboratório:** UFRJ / COPPE / Programa de Engenharia Química — Laboratório de Modelagem, Simulação e Controle de Processos (LMSCP)
> - **Data de defesa:** Maio de 2023
> - **Suporte:** CAPES e Petrobras (interlocutores técnicos do CENPES/Petrobras citados: Thiago Anzai, Fábio Diehl e Pedro Thompson)
> - **Softwares produzidos:** `BibMon` (Biblioteca de Monitoramento de Processos, arquitetura OO, em produção no **Smart Monitor** da Petrobras) e `KydLIB` (Know Your Data Library, EDA para séries temporais industriais)

---

## 1. Problema, Escopo e Contribuição Central

- **Problema endereçado:** Apesar dos avanços em Aprendizado de Máquina (*Machine Learning*) e Aprendizado Profundo (*Deep Learning*) na era da Indústria 4.0, a inteligência artificial ainda está distante da cognição humana para interpretar contextos operacionais complexos e não estacionários. Como consequência, sistemas puramente "caixa-preta" sofrem baixa aceitação em salas de controle industriais. A tese propõe metodologias práticas para fortalecer a **integração humano-máquina** (*human-in-the-loop* — HITL, Seção 2.11) ao longo da pirâmide *Dados → Padrões → Informação → Conhecimento / Entendimento / Sabedoria*.
- **Três contribuições centrais:**
  1. **Desenvolvimento de software para monitoramento em linha (Cap. 3 — `BibMon`):** Arquitetura orientada a objetos (OOP) extensível que abstrai pré-processamento, modelagem, alarme e diagnóstico, já validada em campo há >1 ano no sistema **Smart Monitor da Petrobras** para ativos críticos de *upstream* (ex.: medidores fiscais).
  2. **Análise Exploratória de Dados (EDA) para processos industriais (Cap. 4 — `KydLIB`):** Protocolo reprodutível de caracterização estatística e dinâmica aplicada criticamente a cinco benchmarks abertos: **TEP**, **DAMADICS**, **IndPenSim**, **Cranfield Multiphase Flow Facility** e **Petrobras 3W**.
  3. **Detecção e diagnóstico interpretáveis por Matrizes de Distâncias (Cap. 5):** Extensão da abordagem adaptativa de Fadel (2018) baseada em matrizes de distâncias e norma de Frobenius (modos de referência fixa e móvel), acoplada à leitura visual direta de padrões dinâmicos pelo operador e à classificação automática por **CNN** (*Convolutional Neural Network*).
- **Versão do Petrobras 3W analisada (Seções 2.8.8 e 4.2.5):**
  - Baseada em **Vargas et al. (2019)** (primeira geração do 3W): **8 variáveis** de processo exportadas a **1 Hz**, organizadas em **1.984 instâncias** temporais de algumas horas; inclui **1.025 instâncias reais (`WELL`)** coletadas entre **2012 e 2018** em **21 poços offshore** (com 8 poços distintos `W1`–`W8` mapeados manualmente na inspeção dos períodos normais da Tabela 4.9).
  - Cobre a classe normal (`0`) e os **8 tipos originais de eventos indesejáveis** (`1`–`8`): aumento abrupto de BSW, fechamento espúrio de DHSV, *slugging* severo, instabilidade de fluxo, perda rápida de produtividade, restrição rápida na PCK, *scaling* na PCK e hidrato na linha de produção.
  - **Crítica às instâncias `SIMULATED` e `DRAWN` (Seções 2.8.8 e 4.3.3):** O 3W é destacado como o único benchmark público com instâncias desenhadas à mão (`DRAWN`) por especialistas; contudo, tanto `SIMULATED` quanto `DRAWN` carecem de perturbações naturais de processo e ruído de medição real, sendo trivialmente separáveis das instâncias reais (`WELL`), e as instâncias `DRAWN` só capturam tendências grosseiras visíveis a olho nu.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Variáveis monitoradas no 3W (Tabela 4.8):**
  1. `P-PDG`: Pressão no *Permanent Downhole Gage* ($\text{Pa}$)
  2. `P-TPT`: Pressão no *Temperature and Pressure Transducer* ($\text{Pa}$)
  3. `T-TPT`: Temperatura no *Temperature and Pressure Transducer* ($^\circ\text{C}$)
  4. `P-MON-CKP` *(grafada como `P-MON-CK` na Tabela 4.8 e `P-MON-CKP` no texto das págs. 150/155)*: Pressão à montante da *Production Choke Valve* (PCK) ($\text{Pa}$)
  5. `T-JUS-CKP`: Temperatura à jusante da *Production Choke Valve* (PCK) ($^\circ\text{C}$)
  6. `P-JUS-CKGL`: Pressão à jusante da *Gas Lift Choke Valve* (GLCK) ($\text{Pa}$)
  7. `T-JUS-CKGL`: Temperatura à jusante da *Gas Lift Choke Valve* (GLCK) ($^\circ\text{C}$) — **completamente vazia** nos períodos normais inspecionados (p. 150 interna).
  8. `QGL`: Vazão de *gas lift* ($\text{Sm}^3/\text{s}$) — **muito esparsa** nos dados normais (presente apenas em `W7P1` na Tabela 4.9).
- **Heterogeneidade severa entre poços e períodos operacionais (Figs. 4.52–4.54, Tabela 4.9):**
  - Na inspeção dos dados normais do 3W, o autor organizou **34 períodos de tempo (`WiPj`)** em **8 poços (`W1` a `W8`)** entre 2013 e 2017, com instâncias quase consecutivas separadas por janelas de **1 a 3 minutos**.
  - Cada poço opera em faixas próprias de pressão/temperatura e variância, ocupando **regiões esparsas e desconexas** no espaço multivariado (Fig. 4.53). Mesmo em um único poço (Poço 1, períodos `W1P1`–`W1P7` na Fig. 4.54), há forte não estacionariedade e troca de regime operacional ao longo do tempo.
  - Disponibilidade desigual de sensores nos períodos normais por poço (Tabela 4.9):
    - `W1` (`W1P1`–`W1P7`): vars `2, 3, 4, 5, 6` (`94` instâncias)
    - `W2` (`W2P1`–`W2P7`): vars `2, 3, 4, 6` (2013) e `2, 3, 4, 5, 6` (2017) (`210` instâncias)
    - `W3` (`W3P1`–`W3P5`): vars `1, 2, 3, 4` (`26` instâncias)
    - `W4` (`W4P1`): vars `2, 3, 4, 5` (`12` instâncias)
    - `W5` (`W5P1`–`W5P5`): vars `2, 3, 4, 5` (`81` instâncias)
    - `W6` (`W6P1`–`W6P4`): vars `2, 3, 4, 5, 6` (com var `1` presente em `W6P3`) (`115` instâncias)
    - `W7` (`W7P1`): vars `1, 2, 3, 4, 5, 8` (`2` instâncias)
    - `W8` (`W8P1`–`W8P4`): vars `1, 2, 3` (`56` instâncias)
- **Descoberta crítica sobre o historiador OSIsoft PI e taxa real de amostragem no 3W (Seção 4.2.5, Figs. 4.55–4.58):**
  - Embora exportado a **1 Hz**, **os sensores reais dos poços não amostram a 1 Hz**, e a taxa efetiva de atualização varia por variável e até por horário do dia (ex.: `var 6` em `W1P2` na Fig. 4.57 apresenta medições concentradas em certos horários).
  - Entre aquisições reais consecutivas, o historiador **OSIsoft PI preenche a série por interpolação linear** (retas exatas entre picos/vales reais).
  - **Impacto físico e analítico:** A interpolação linear entre medições esparsas e assíncronas produz trajetórias geométricas artificiais no espaço de dispersão (Fig. 4.55 direita) e infla artificialmente autocorrelação, razão sinal/ruído (RSR) e informação mútua (Fig. 4.58). Além disso, o algoritmo `findpeaks` mostrou extremos assíncronos entre `T-JUS-CKP` (`24` extremos) e `P-MON-CKP` (`29` extremos, apenas `11` coincidentes na Fig. 4.56), inviabilizando um *downsampling* uniforme trivial porque sensores de fundo (`2, 3`) e de superfície/choke (`4, 5`) têm frequências distintas.
  - Por rigor metodológico, o autor **interrompeu a EDA automatizada completa sobre o 3W**, advertindo que métricas dinâmicas em 1 Hz são enviesadas pela interpolação do historiador se não houver reconstrução prévia da taxa real de amostragem.
- **Assinaturas dinâmicas e transientes vs. malhas de controle (Caps. 2.9, 4.2 e 5):**
  - Em plantas controladas (TEP, CSTR, processos offshore), controladores amortecem perturbações após o **transiente inicial**, reduzindo a detectabilidade/identificabilidade depois que o processo retorna próximo ao *set point* (ex.: `IDV(5)` no TEP e queda de acurácia na CNN acima de `250` amostras na Fig. 5.22). Isso reforça a relevância física de capturar o **regime transiente (`+100`)** no 3W antes da estabilização ou intervenção.
  - **Assinaturas visuais em Matrizes de Distâncias (Cap. 5, Figs. 5.1–5.3):**
    - *Degrau* $H(t)$: blocos retangulares nítidos fora da diagonal.
    - *Tendência / rampa* $t$: gradientes contínuos perpendiculares à diagonal principal.
    - *Oscilação / slugging* $\sin(\omega t)$: pontos redondos periódicos cuja contagem indica a frequência.
    - *Ruído* $N(0,\sigma^2)$: granulação e perda de contraste dos padrões geométricos.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

- **Boas práticas de limpeza e EDA (Seção 2.9 — Xu et al., 2015; Siang et al., 2023):**
  - Ciclo de 4 etapas: imputação de faltantes, remoção/tratamento de *outliers*, filtragem de ruído e alinhamento temporal.
  - Uso de estatísticas robustas (mediana, MAD, correlação de Spearman) na exploração inicial para evitar viés por *outliers*.
- **Pipeline OO encapsulado na `BibMon` (Cap. 3, classe `PreProcess`, Fig. 3.2):**
  - Separação estrita entre ajuste no treino (`fit`) e aplicação em teste/produção (`predict`), prevenindo *data leakage*: `Mu`, `SD`, `limSPE` e `lim_conf` são computados apenas sobre dados normais de treino.
  - Transformações implementadas: `cortar_variaveis_vazias()`, `cortar_variaveis_congeladas()` (*frozen tags*), `cortar_observacoes_com_nan()`, `ffill_nan()`, `substituir_nan_por_valores()`, `filtro_media_movel()`, `normalizar()`, `back_to_units()`, `aplicar_lag()`, `add_media_movel()`.
- **Regras de alarme e persistência temporal na `BibMon` (`ModeloGenerico`, Fig. 3.2):**
  - `alarmOutlier`: violação pontual de `limSPE`.
  - `alarmCount`: disparo por contagem de violações dentro de uma janela (`tam_janela_count`, `limCount`).
  - `alarmBias`: viés sustentado de um lado da média em janela (`tam_janela_bias`).
  - `alarmDrift`: tendência monotônica em janela (`tam_janela_drift`).
  - *(Inspiração nas 8 Regras de Nelson e cartas CUSUM/EWMA detalhadas na Seção 2.2.)*
- **Metodologia `KydLIB` (Cap. 4.1):**
  - **Visualização sem saturação:** `datashader` para grandes volumes de pontos.
  - **Teste de gaussianidade multivariada (Zhang et al., 2016):** Distância quadrática de Mahalanobis $D(x,\mu) = (x-\bar{\mu})^T S^{-1}(x-\bar{\mu}) \sim \frac{m(n^2-1)}{n(n-m)} F(m, n-m)$ (com pseudoinversa de Moore-Penrose se $S$ for singular); critério linear $F_t = a + bD_t$ com $s/\bar{F} < 0{,}15$, $|a| \le 0{,}05\bar{F}$ e $|b-1| \le 0{,}2$.
  - **Autocorrelação e Razão Sinal/Ruído (RSR):** Tempo/defasagem até $\rho_k = 0{,}5$; espectro de variâncias $\text{RSR} = \sigma^2_{WL=n} / \sigma^2_{WL=2}$ (Feital & Pinto, 2015).
  - **Correlação linear vs. não linear:** Pearson $\rho_{X,Y}$ vs. informação mútua normalizada $\rho_{I(X,Y)} = \sqrt{1 - \exp(-2I(X,Y))}$ (`ennemi`), definindo o coeficiente não linear $r_{X,Y} = \rho_{I(X,Y)}(1 - |\rho_{X,Y}|)$.
  - **Armadilha de suavização excessiva (Figs. 4.11–4.12 e 4.26–4.27):** Filtros de média móvel com janelas grandes elevam artificialmente a informação mútua mesmo após distorcer a trajetória dinâmica real.
- **Janelamento no algoritmo de Matrizes de Distâncias (Cap. 5.1.2, Figs. 5.4–5.5):**
  - Duas janelas de tamanho $WS$ espaçadas de $D$, deslizando com passo $d$:
    - **Modo de referência móvel:** $W_1$ e $W_2$ movem-se juntas $\to$ avalia mudanças na estrutura interna de distâncias, adaptando-se automaticamente a novos regimes estacionários (*set points* válidos).
    - **Modo de referência fixa:** $W_1$ fixa na baseline e $W_2$ móvel $\to$ preserva sensibilidade absoluta a desvios de nível operacional.
  - Configurações avaliadas: $WS=16, D=350, d=16$ (caso numérico e CSTR); $WS=40, D=10, d=10$ (detecção no TEP); janela ótima de $250$ amostras para diagnóstico via CNN no TEP (Fig. 5.22).

---

## 4. Engenharia de Atributos (Features) e Modelos

- **Modelagem em Variáveis Latentes e ML clássico revisados (Caps. 2.4–2.5):**
  - **PCA / DPCA / DiPCA / RPCA / MW-PCA / MSPCA / KPCA:** Espaço principal $\hat{X} = X P_a P_a'$ e residual $E = X(I - P_a P_a')$, com estatísticas $T^2 = x' P_a \Lambda_a^{-1} P_a' x$ e $Q/\text{SPE} = \|x - \hat{x}\|_2^2$. A tese explicita 7 hipóteses formais do PCA e demonstra o risco do ***smearing-out effect*** (Westerhuis et al., 2000) em gráficos de contribuição linear.
  - **PLS, CCA, FDA, ICA e SFA:** Formulações unificadas via quociente de Rayleigh; SFA para extração de características lentas; ICA para processos não gaussianos.
  - **Aprendizado de Máquina:** SVM / One-Class SVM / SVDD (kernel RBF $K(a,b) = \exp(-\gamma\|a-b\|^2)$), kNN (com DTW), Random Forests, ANNs, RNNs (LSTM / Echo-State Networks), CNNs, Autoencoders, GANs e Transformers.
- **Arquitetura de Modelos na `BibMon` (Cap. 3):**
  - Classe abstrata `ModeloGenerico` unifica modelos de reconstrução ($X \to \hat{X}$, ex.: `PCA`) e modelos de regressão / sensor virtual ($X \to Y$, ex.: `SBM`, `ESN`, `sklearnRegressor` como `Random Forest`) por meio de `core_treino()` e `predicao()`.
  - Monitoramento via `SPE`, diagnóstico por contribuições parciais (`PD_treino`, `PD_teste`, `plot_PD`) ou `permutation_importance`, e sintonização automática com `Optuna`.
- **Detecção por Matriz de Distâncias + Norma de Frobenius (Cap. 5.1):**
  - Para série $X \in \mathbb{R}^{n \times m}$, forma-se a matriz simétrica $D_{ij} = \|x_i - x_j\|_2$ e mede-se a distância à coleção de matrizes de referência via **Norma de Frobenius**:
    $$FN(X, Y) = \sqrt{\operatorname{Tr}\left[(X - Y)(X - Y)^T\right]}$$
  - O índice de monitoramento é a média de $FN$ entre a janela atual e as janelas de referência, com limiar empírico por percentil de validação (95% ou 99%).
- **Diagnóstico por CNN sobre Matrizes de Distâncias (Cap. 5.2.3, Fig. 5.20):**
  - Arquitetura Keras: `Input (10,10,1)` $\to$ `Resizing (64,64,1)` (bilinear) $\to$ 4 blocos `2x Conv2D` (`32, 64, 128, 256` filtros) + `MaxPooling2D` $\to$ `Flatten (256)` $\to$ `Dense(256)` $\to$ `Dense(128)` $\to$ `Dropout` $\to$ `Dense(17, softmax)` para as 17 classes observáveis do TEP.

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Caracterização Comparativa de Benchmarks (`KydLIB` — Tabela 4.11)

| Benchmark | Referência | Linearidade ($\rho$) | Não Linearidade ($r$) | Gaussianidade | Principais Desafios Identificados |
|---|---|---:|---:|---|---|
| **TEP** | Rieth et al. (2017) | `0,218` | `0,195` | Verdadeiro | Baixa variabilidade normal, ruído alto, amostragem lenta (3 min) |
| **DAMADICS** | Bartys et al. (2006) | `0,415` | `0,373` | Verd. (janelas curtas) | *Concept drift*, anomalias não rotuladas, tags congeladas, sensibilidade ao treino |
| **IndPenSim** | Goldrick et al. (2019) | `0,421` | `0,485` | Falso | Batelada, vars discretas, tags duplicadas/inconsistentes, sem *labels* de falha na var 38 |
| **Cranfield** | Ruiz-Cárcel et al. (2015) | `0,488` | `0,568` | Falso | Mudanças de *set point*, escoamento multifásico, dinâmica de curto prazo 1 Hz |
| **Petrobras 3W** | Vargas et al. (2019) | `—` *(bloqueado por interpolação)* | `—` *(bloqueado por interpolação)* | **Falso** | **Interpolação linear do OSIsoft PI sobre taxa < 1 Hz**, tags ausentes/congeladas, `NaN`, heterogeneidade extrema entre poços/períodos |

### 5.2 PCA de Referência (90% da variância) em Benchmarks Reais / Multifásicos (Cap. 4)

- **TEP (Tabela 4.2 — 20 falhas):**
  - Alta detectabilidade (FDR): `IDV(1)`: `99,88%`; `IDV(2)`: `99,00%`; `IDV(4)`: `99,88%`; `IDV(6, 7, 14)`: `100,00%`.
  - Baixa detectabilidade / controle compensatório: `IDV(3)`: `2,00%`; `IDV(9)`: `2,13%`; `IDV(15)`: `2,00%`; `IDV(19)`: `16,00%`; `IDV(10)`: `18,63%`; `IDV(5)`: `29,25%`.
- **DAMADICS (Tabela 4.4 — dados reais 1 Hz):**
  - `10-30`: FDR = `94,19%`, FAR = `12,57%`
  - `11-09`: FDR = `83,71%`, FAR = `5,50%`
  - `11-17`: FDR = `100,00%`, FAR = `71,60%` *(índice não retorna abaixo do limiar após a falha)*
  - `11-20`: FDR = `100,00%`, FAR = `68,44%`
- **Cranfield Multiphase Flow Facility (Tabela 4.7 — escoamento multifásico 1 Hz):**
  - Falha 1 (Bloqueio ar, incipiente): FDR = `49,43% / 42,21% / 29,97%` | FAR = `3,78% / 13,36% / 6,89%`
  - Falha 2 (Bloqueio água, incipiente): FDR = `51,94% / 15,96% / 24,53%` | FAR = `54,59% / 3,50% / 6,07%`
  - Falha 3 (Bloqueio sep. topo, incipiente): FDR = `100,0% / 100,0% / 99,52%` | FAR = `35,43% / 100,0% / 19,96%`
  - Falha 4 (Bypass, incipiente): FDR = `91,82% / 24,70% / 84,00%` | FAR = `28,28% / 8,96% / 28,14%`
  - Falha 5 (*Slugging*, intermitente): FDR = `100,0% / 87,14%` | FAR = `100,0% / 17,04%`
  - Falha 6 (Pressurização 2", abrupto): FDR = `99,81% / 99,95%` | FAR = `0,81% / 0,10%`

### 5.3 Detecção por Frobenius e Diagnóstico por CNN sobre Matriz de Distâncias no TEP (Cap. 5.2.3)

- **Detecção (Tabela 5.3 — referência fixa, $WS=40, D=10, d=10$):**
  - FDR $\ge 0{,}90$: `IDV(4, 6, 7, 14)` = `1,00`; `IDV(1)` = `0,988`; `IDV(12)` = `0,987`; `IDV(2, 8, 11)` = `0,975`; `IDV(13)` = `0,937`; `IDV(18)` = `0,911`.
  - FDR intermediário/baixo: `IDV(17)` = `0,899`; `IDV(20)` = `0,785`; `IDV(5)` = `0,316`; `IDV(16)` = `0,304`; `IDV(10)` = `0,241`; `IDV(19)` = `0,101`; `IDV(3, 9, 15)` = `0,00`.
- **Diagnóstico CNN (17 classes observáveis, janela ótima = `250` amostras, Figs. 5.22–5.23):**
  - **Acurácia de Treino:** `97,5%` (`0.975`)
  - **Acurácia de Teste:** `92,0%` (`0.920`)
  - **Erros principais:** Concentrados entre `IDV(12)` e `IDV(16)` (`19/50` erros de teste em `16 -> 12`), refletindo padrões heterogêneos semelhantes na matriz de distâncias.

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Camada `replay` (Replay 1 Hz & Pré-processamento):**
   - **Interpolação linear do OSIsoft PI disfarçada de 1 Hz (Seção 4.2.5):** Este é o principal achado empírico da tese sobre o 3W. Sensores como `T-JUS-CKP` e `P-JUS-CKGL` atualizam em taxas inferiores e assíncronas, sendo interpolados por segmentos de reta pelo PI. **Impacto direto:** diferenciações curtas (`diff(1)`) e correlações ponto-a-ponto no replay 1 Hz podem refletir artefatos de interpolação, e não física real. Devemos incluir detecção explícita de platôs/segmentos lineares constantes, tags congeladas e tags vazias (padrão `PreProcess` da `BibMon`), além de estatísticas multi-janela (ex.: 30 s, 60 s, 300 s).
   - **Degradação graciosa para sensores faltantes entre poços (Tabela 4.9):** Poços reais do 3W têm conjuntos muito distintos de tags ativas (`T-JUS-CKGL` vazia, `QGL` ausente na maior parte dos poços, `P-PDG` ausente em vários poços). O modelo e o *feature pipeline* devem lidar nativamente com `NaN`/sensores ausentes sem assumir vetor completo de 8 tags.
   - **Separação rigorosa `WELL` vs. `SIMULATED` vs. `DRAWN`:** Não utilizar instâncias `DRAWN` para calibrar limiares de ruído ou validar métricas operacionais, pois não possuem dinâmica nem ruído real.

2. **Camada `detection` (LightGBM / TreeSHAP / ISA-18.2):**
   - **Prioridade máxima ao transiente inicial (`+100`):** A tese demonstra (TEP Cap. 5 e DAMADICS Cap. 4) que após o transiente inicial, malhas de controle ou mudanças operacionais amortecem os sintomas da falha (derrubando a acurácia diagnóstica após 250 amostras no TEP). Isso fundamenta o foco no transiente `+100` como janela de ouro para detecção precoce no 3W.
   - **Gestão de alarmes ISA-18.2 (Seções 2.6, 2.11 e Cap. 3):** No DAMADICS, a falta de recuperação pós-evento elevou o FAR para `68%–71%`. As regras implementadas na `BibMon` (`alarmOutlier`, `alarmCount`, `alarmBias`, `alarmDrift`) e os casos industriais (Dofasco, Patwardhan et al., 2019; Klanderman et al., 2020) recomendam **persistência em janela**, **severidade escalonada**, **reinicialização de estado pós-evento** após reconhecimento do operador e registro de feedback sobre falsos positivos (Kumar et al., 2020).
   - **Explicabilidade sem *smearing-out*:** O uso de **TreeSHAP** sobre LightGBM evita o efeito de *smearing-out* inerente a gráficos de contribuição de modelos lineares de variáveis latentes (PCA/PLS).

3. **Camada `agent_rag` (Agente RAG de SOPs & HITL):**
   - **IA como suporte cognitivo ao operador, não substituto (Seção 2.11 & Cap. 6):** O Copiloto deve converter sinais estatísticos/SHAP em linguagem operacional contextualizada (*Dados → Padrões → Informação → Conhecimento*), cruzando variáveis anômalas com SOPs específicos do poço e capturando a validação humana (*human-in-the-loop*) para fechar o ciclo de melhoria contínua.

4. **Camada `ui` (UI de Sala de Controle):**
   - **Painéis visuais de alta interpretabilidade:** Além das tendências 1 Hz e explicações SHAP, incorporar um painel compacto de **matriz de distâncias** (em janela deslizante) permite ao operador reconhecer visualmente degraus (blocos), derivas (gradientes) e *slugging*/oscilações (pontos periódicos) sem depender de abstrações matemáticas opacas.
   - **Ergonomia de sala de controle (Seção 2.6):** Adotar cores de severidade progressiva (amarelo $\to$ vermelho), limitação de alertas simultâneos e fluxo simples co-projetado para decisão rápida em tempo real.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Capítulo | Pág. Interna | Pág. PDF | Conteúdo Principal |
|---|---:|---:|---|
| Pré-textuais (Capa, Resumo, Sumário, Listas) | i–xx | 1–20 | Metadados, resumo PT/EN, sumário, listas de figuras (pp. xiii–xviii) e tabelas (pp. xix–xx) |
| **Cap. 1 — Introdução** | 1–4 | 21–24 | Contexto Indústria 4.0, objetivos e organização da tese |
| **Cap. 2 — Referencial teórico e revisão da literatura** | 5–93 | 25–113 | Histórico (2.1), univariado/multivariado (2.2–2.3), PCA/PLS/CCA/FDA/ICA/SFA (2.4), ML/DL/SVM/Matrizes de distância (2.5), aplicações industriais (2.6, Tabela 2.1), ferramentas (2.7), benchmarks (2.8 — **3W na p. 81 interna / p. 101 PDF**), EDA (2.9), séries temporais/streaming/causalidade (2.10), **HITL (2.11)** |
| **Cap. 3 — Implementação de técnicas de monitoramento** | 94–104 | 114–124 | Programação OO e estudo de caso **`BibMon`** (UML Fig. 3.2 p. 122, TEP Figs. 3.3–3.4, dados reais Fig. 3.5) |
| **Cap. 4 — Análise exploratória de dados de processo** | 105–162 | 125–182 | Metodologia **`KydLIB`** (4.1, págs. 125–130), TEP (4.2.1), DAMADICS (4.2.2), IndPenSim (4.2.3), Cranfield (4.2.4), **Petrobras 3W (4.2.5, págs. 169–177 PDF / 149–157 int.; Tabelas 4.8–4.9; Figs. 4.52–4.58)**, Discussão comparativa (4.3, págs. 177–182, Tabela 4.11) |
| **Cap. 5 — Análise de matrizes de distâncias para FDD** | 163–187 | 183–207 | Framework de matrizes de distâncias + Frobenius + CNN (5.1); Caso numérico (5.2.1), CSTR (5.2.2), TEP + CNN (5.2.3, Fig. 5.20 p. 205, Matriz de confusão Fig. 5.23 p. 207) |
| **Cap. 6 — Conclusões e perspectivas** | 188–189 | 208–209 | Síntese das contribuições, limitações e trabalhos futuros |
| **Referências Bibliográficas** | 190–334 | 210–354 | Bibliografia completa (incl. `MELO et al., 2022/2023`, `VARGAS et al., 2019`, `CLAVIJO et al., 2019/2021/2022`) |
| **Apêndice A — Trabalhos-chave da revisão** | 335–347 | 355–367 | Tabela A.1 (revisões, pp. 355–363), Tabela A.2 (comparações, pp. 364–365) e Tabela A.3 (livros-texto, pp. 365–367) |
