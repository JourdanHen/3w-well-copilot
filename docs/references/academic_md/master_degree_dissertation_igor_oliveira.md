---
title: "Técnicas de Inferência e Previsão de Dados como Suporte à Análise de Integridade de Revestimentos"
author: "Igor de Melo Nery Oliveira"
advisor: "Prof. Dr. Eduardo Toledo de Lima Junior"
year: 2020
institution: "Universidade Federal de Alagoas (UFAL) — Programa de Pós-Graduação em Engenharia Civil (PPGEC)"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 85
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_igor_oliveira.pdf"
classes_3w_covered: [0, 2]
variables_3w_used: ["P-PDG", "P-MON-CKP", "PT"]
models_evaluated: ["ARIMA(p,d,q)", "MLE + Kolmogorov-Smirnov + AIC/BIC (94 distribuições scipy.stats)"]
relevant_project_layers: ["replay", "detection", "ui"]
---

# Técnicas de Inferência e Previsão de Dados como Suporte à Análise de Integridade de Revestimentos

**Ficha Técnica Resumida**
- **Autor:** Igor de Melo Nery Oliveira
- **Orientador:** Prof. Dr. Eduardo Toledo de Lima Junior (PPGEC/UFAL)
- **Banca Examinadora:** Prof. Dr. Eduardo Toledo de Lima Junior (UFAL), Prof. Dr. João Paulo Lima Santos (UFAL), Pesquisador Dr. Ricardo Emanuel Vaz Vargas (PETROBRAS — autor principal do dataset 3W)
- **Instituição / Ano:** Universidade Federal de Alagoas (UFAL), Centro de Tecnologia, PPGEC — Maceió-AL, Dezembro de 2020 (ficha catalográfica: 2021)
- **Projeto Vinculado:** Apoio financeiro PETROBRAS / ANP nº 20601-1 (LCCV/UFAL)
- **Foco Dual da Dissertação:**
  1. **Inferência Estatística (Cap. 2 e Seção 4.1):** Caracterização probabilística de variáveis geométricas (`avgWT`, `avgOD`) e mecânicas (`YS`, `UTS`) de fabricação de tubos de revestimento (*casings*) para suporte a projetos confiabilísticos segundo a norma API TR 5C3 (2008).
  2. **Previsão de Séries Temporais e Detecção de Anomalias (Cap. 3 e Seção 4.2):** Aplicação de modelos `ARIMA(p, d, q)` em séries reais de pressão do **Petrobras 3W Dataset** (Vargas et al., 2019) para previsão de curto prazo e criação de rotina adaptativa em tempo real de detecção de anomalias via Erro Absoluto Médio (`MAE`).

---

## 1. Problema, Escopo e Contribuição Central

### Problema Endereçado
O projeto estrutural de poços de petróleo busca garantir integridade sob o pior cenário conhecido de carregamentos e resistências. Entretanto, durante a vida produtiva, eventos imprevistos — como manobras operacionais de válvulas ou fechamentos espúrios que sobrepressurizam o revestimento/coluna — podem levar o poço a condições de carregamento não previstas em projeto (com registros na literatura de mais de 60% de falha de revestimento em campos HPHT durante a produção, citando Yuan et al., 2013). Além disso, o monitoramento estrutural *downhole* é severamente restrito pelo número limitado de sensores instalados no interior da coluna de produção e no anular adjacente.

Diante desse cenário, o trabalho propõe duas frentes complementares de ciência de dados aplicadas à integridade estrutural de poços:
1. **Projeto probabilístico (Inferência Estatística):** Quantificar as incertezas de parâmetros geométricos e mecânicos de tubulares reais de revestimento (para uso em métodos de confiabilidade estrutural e Estado Limite Último da API TR 5C3).
2. **Monitoramento operacional em tempo real (Previsão de Séries Temporais):** Utilizar sinais de pressão (`P-PDG`, `P-MON-CKP`, `PT`) com modelos autorregressivos integrados de médias móveis (`ARIMA`) não apenas para diagnosticar anomalias ocorridas, mas para **antecipar estados futuros de carregamento** e detectar desvios de tendência em tempo real por meio do erro de predição (`MAE`).

### Versão do 3W Dataset e Instâncias Utilizadas
- **Versão utilizada:** **3W Dataset v1.0** — referência explícita a **Vargas et al. (2019)** (*"A realistic and public dataset with rare undesirable real events in oil wells"*, *Journal of Petroleum Science and Engineering*, v. 181, p. 106223).
- **Tipo de instâncias:** Exclusivamente **instâncias reais (`WELL`)** de poços produtores *offshore* a uma taxa de amostragem de **1 Hz** (1 medição por segundo). O trabalho **não utiliza instâncias `SIMULATED` nem `DRAWN`**.
- **Detalhamento das séries do 3W analisadas (Seção 4.2):**
  - **Série de Dados 1 (Seção 4.2.1.1):** **Poço 12** (`WELL-00012`), evento de **Classe 2 — Fechamento Espúrio da DHSV**, coletado em **20/03/2017 às 03:30:22**, duração de **28 min e 22 s** ($n = 1.702$ amostras a 1 Hz) no sensor `P-PDG`. Janela de 2 minutos ($120$ pontos) logo após o fechamento espúrio usada para treino/teste do ARIMA.
  - **Série de Dados 2 (Seção 4.2.1.2):** **Poço 12** (`WELL-00012`), coletado em **20/03/2017 às 14:31:44**, sensor `P-MON-CKP` (pressão à montante da *Production Choke* — PCK) durante regime de elevada amplitude/oscilação do sinal. Janela de **340 s** (5 min e 40 s) para treinamento.
  - **Série de Dados 3 (Seção 4.2.1.3):** **Poço 11** (`WELL-00011`), sensor `P-PDG` logo após um fechamento espúrio da DHSV (Classe 2). Janela curta e mais bem-comportada com **80 amostras** (80 s) para treinamento.
  - **Estudos de Caso de Detecção Online (Seção 4.2.2):** Dois poços produtores reais (*"poço número 1"* e *"poço número 2"*), monitorados na variável de pressão `PT`, contendo trechos iniciais de operação normal (Classe 0) seguidos de transições para estados anômalos.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

### Arquitetura Física de Poço Considerada
Na Figura 31 (adaptada de Vargas et al., 2019, p. 69), o autor descreve o esquema simplificado de um poço *offshore* produtor equipado com:
- **PDG (*Pressure Downhole Gauge*):** Medidor de pressão de fundo instalado na coluna de produção abaixo da DHSV, sujeito a pressões absolutas muito mais elevadas (ordem de dezenas de MPa / $10^7$ Pa, refletido na escala de MAE da ordem de $10^3\text{–}10^4$ Pa nas Tabelas 35–36 e 41–42).
- **DHSV (*Downhole Safety Valve*):** Válvula de segurança de subsuperfície instalada na coluna de produção com o objetivo de interromper o fluxo em cenários de emergência/desconexão da coluna.
- **TPT (*Temperature and Pressure Transmitter*):** Transmissor instalado acima da árvore de natal molhada (ANM) / cabeça do poço.
- **PCK (*Production Choke*) e `P-MON-CKP`:** Válvula de bloqueio/controle de produção na plataforma e seu sensor de pressão à montante (`P-MON-CKP`), com patamar de pressão menor que o PDG, porém sujeito a fortes oscilações hidrodinâmicas de escoamento multifásico.

### Assinaturas dos Eventos e Regimes Transitório vs. Estacionário
1. **Classe 2 — Fechamento Espúrio da DHSV:**
   - Trata-se de uma detecção falso-positiva de vazamento pelo sistema de segurança que fecha a DHSV indevidamente, interrompendo a produção e gerando prejuízo econômico e risco de transientes de pressão.
   - **Comportamento no `P-PDG`:** Na Série 1 (Poço 12, Fig. 22–23), ocorre uma queda/degrau seguido de **oscilação transitória amortecida** em torno de um novo patamar médio até o retorno a um novo estado estacionário (variância reduzida). Na Série 3 (Poço 11, Fig. 39), a recuperação/acomodação pós-evento é mais suave e curta.
   - **Desafio ao modelo linear:** O autor destaca explicitamente que o período **imediatamente posterior ao evento** (regime transitório, análogo ao código `+100` do 3W) é o cenário mais desafiador para modelos `ARIMA`, pois o modelo assume estacionariedade; a hipótese operacional testada é que, após o choque, a série oscila em torno de um valor médio e reduz sua variância convergindo para um novo regime estacionário.
2. **Sinal de alta variabilidade em `P-MON-CKP` (Série 2):**
   - O sinal `P-MON-CKP` exibe oscilações erráticas de alta amplitude (Fig. 32–33). Modelos lineares `ARIMA` não conseguem prever as oscilações ponto a ponto desse sinal, exigindo ordens elevadas ($p=11, q=19$) e capturando apenas a **média móvel** de longo prazo da série.
3. **Transição Normal $\to$ Anomalia em `PT` (Seção 4.2.2):**
   - **Poço 1:** Primeiras ~3h30min (~800 pontos) em estado normal estável, seguidas de mudança abrupta de tendência/regime de pressão.
   - **Poço 2:** Estado normal inicial já apresenta certa discrepância entre previsão e medição (mas com `MAE` dentro da tolerância), evoluindo posteriormente para comportamento errático com picos pronunciados de `MAE` às 06:00 e 06:40.

> **Nota sobre falhas de sensores / variáveis de tubulares:** O trabalho não modela falhas de congelamento ou ruído espúrio de sensores no 3W (embora na Seção 4.1.4 quantifique a incerteza de arredondamento $\delta x = \pm 0{,}005$ em medições industriais via propagação de Taylor de 1ª ordem).

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

Como a dissertação possui duas frentes metodológicas distintas, o pipeline de dados se divide em dois fluxos:

### Fluxo A — Inferência Estatística sobre Dados de Tubulares (Seção 4.1)
- **Amostragem:** 50 tubos de revestimento medidos a cada 15 cm (~73 seções/tubo, totalizando $n = 3.669$ registros globais para `avgWT` e `avgOD`), além de $n = 81$ ensaios destrutivos de tração (`YS` e `UTS`).
- **Anonimização / Proteção de dados:** Multiplicação por fator constante e soma de ruído aleatório preservando a forma distribucional.
- **Pré-tratamento para remoção de multimodalidade (Seção 4.1.4):** Ao unir os 50 tubos num conjunto global, `avgWT` apresentou comportamento multimodal (modelo de mistura causado por diferentes regimes/recalibrações de fabricação, fazendo todas as 94 distribuições falharem no teste KS). A solução foi a **padronização Z-score por tubo individual** seguida de reescalonamento global:
  $$z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}, \qquad x'_{i,j} = z_{i,j} \cdot \sigma_{\text{global}} + \mu_{\text{global}}$$
  Essa padronização eliminou o efeito de mistura e permitiu aprovação no teste KS (nível de significância $\alpha = 5\%$) para **29/94** distribuições em `avgOD` e **28/94** em `avgWT`.
- **Imposição de limites físicos truncados (Seção 2.6):** Para variáveis com tolerância normativa (ex.: diâmetro externo na API TR 5C3 entre $-0{,}5\%$ e $+1{,}0\%$), aplica-se truncamento $[a, b]$ corrigido pela constante $1 / [F_X(b) - F_X(a)]$ (Du e Hu, 2012), preservando os parâmetros ótimos obtidos via MLE desde que os dados respeitem $[a, b]$ e que a probabilidade descartada $1 - [F_X(b) - F_X(a)] < 1\%$.

### Fluxo B — Previsão ARIMA e Detecção Online de Anomalias no 3W (Seção 4.2)
- **Limpeza de `NaN` / *Outliers* / Normalização:** Não é reportada imputação de `NaN`, remoção de sensores congelados ou normalização Z-score nas séries do 3W; os dados de pressão (`P-PDG`, `P-MON-CKP`, `PT`) são modelados diretamente em sua escala física original (Pa) por meio de **diferenciação de ordem $d$** quando necessário para atingir estacionariedade.
- **Verificação de estacionariedade:** Inspeção visual das funções de autocorrelação (`ACF`) e autocorrelação parcial (`PACF`) com bandas de confiança a $\alpha = 5\%$. Em todas as três séries analisadas na Seção 4.2.1, o decaimento rápido da `ACF` indicou séries já estacionárias na janela escolhida, adotando-se **$d = 0$** (também testou-se $d = 1$ na Série 1 para comparação, Fig. 26–27).
- **Janelamento e *Split* Temporal (Treino $\to$ Previsão Futura):**
  - **Série 1 (`P-PDG`, Poço 12):** Série total de 1.702 s; janela selecionada de **120 s** (2 min) logo após o evento de fechamento espúrio, dividida sequencialmente em trecho inicial de ajuste (treino) e trecho subsequente de previsão futura (*out-of-sample* temporal, Fig. 29–30).
  - **Série 2 (`P-MON-CKP`, Poço 12):** Janela de **340 s** (5 min 40 s) usada para treinamento, seguida de previsão futura contínua (Fig. 37–38).
  - **Série 3 (`P-PDG`, Poço 11):** Janela curta de **80 s** (80 pontos) para treinamento, seguida de previsão futura (Fig. 43).
  - **Estudos de Caso Online (Seção 4.2.2):** Janela inicial de **100 observações** para ajuste inicial do `ARIMA` (Poço 1: ~800 pontos em operação normal durante ~3h30min, indicando subamostragem/intervalo maior que 1 Hz nesse caso específico; Poço 2: janelas contínuas no tempo em horas, Fig. 46–48).
- **Prevenção de *Data Leakage*:** O *split* é estritamente cronológico (passado $\to$ futuro); na rotina adaptativa online (Seção 4.2.2), o modelo prevê observações futuras antes de compará-las com os dados reais via `MAE`. Quando o `MAE` excede a tolerância, dispara-se o alarme de anomalia e o algoritmo **coleta os novos dados futuros** para re-estimar novos hiperparâmetros $(p, d, q)$ adaptados ao novo regime.

---

## 4. Engenharia de Atributos (Features) e Modelos

### Atributos / Estatísticas Extraídas
O trabalho não realiza engenharia de atributos tabular (como janelas de média/desvio/curtose para classificadores); trabalha diretamente com:
- **Séries temporais univariadas** de pressão ($X_t$): função de autocovariância $\gamma_X(h)$, autocorrelação $\rho_X(h)$ (`ACF`) e autocorrelação parcial $\tau_X(h)$ (`PACF`):
  $$\rho_X(h) = \frac{E[(X_t - \mu)(X_{t+h} - \mu)]}{\sigma_X^2}, \qquad \tau_X(h) = \frac{\text{Cov}(Y_t, Y_{t+h})}{\sqrt{\text{Var}(Y_t)\cdot \text{Var}(Y_{t+h})}}$$
- **Métricas de erro de previsão** (Seção 3.3) usadas tanto para avaliação quanto como **estatística de detecção** (`MAE`):
  $$\text{MAE} = \frac{1}{n}\sum_{t=1}^n |X_t - \hat{X}_t|, \qquad \text{MAPE} = \frac{100}{n}\sum_{t=1}^n \left|\frac{X_t - \hat{X}_t}{X_t}\right|$$
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^n (X_t - \hat{X}_t)^2}, \qquad \text{CVRMSE} = \frac{\sqrt{n \sum_{t=1}^n (X_t - \hat{X}_t)^2}}{\sum_{t=1}^n X_t}$$

### Arquitetura e Formulação dos Modelos ARIMA (Cap. 3)
- **Modelo AR($p$):** $(X_t - \mu) = \sum_{k=1}^p \varphi_k (X_{t-k} - \mu) + \varepsilon_t$, com propriedade de memória longa ($\tau_X(h) = 0$ para $h > p$).
- **Modelo MA($q$):** $X_t = \mu + \sum_{k=1}^q \theta_k \varepsilon_{t-k} + \varepsilon_t$, com propriedade de memória curta ($\rho_X(h) = 0$ para $h > q$).
- **Modelo ARMA($p, q$) / ARIMA($p, d, q$):** Combinação dos termos AR e MA sobre a série diferenciada $d$ vezes:
  $$(X_t - \mu) = \sum_{j=1}^q \theta_j \varepsilon_{t-j} + \sum_{k=1}^p \varphi_k (X_{t-k} - \mu) + \varepsilon_t$$
- **Otimização de hiperparâmetros $(p, d, q)$:**
  1. Determinação de $d$ via `ACF`/`PACF` (em todos os casos do 3W, $d = 0$).
  2. Estimativa inicial de $p$ (pelo corte da `PACF`) e $q$ (pelo corte da `ACF`).
  3. **Busca em grade (*grid search*) exaustiva** sobre pares inteiros $(p, q)$ ao redor da estimativa inicial, minimizando o Critério de Informação de Akaike (`AIC`):
     $$\text{AIC} = -2\ln(L) + 2(p + q + k + 1)$$
     onde $k = 0$ se a média da série for nula e $k = 1$ caso contrário.
  4. Estimação final dos coeficientes $\varphi_k, \theta_j$ por **mínimos quadrados**.

### Regra de Decisão para Detecção Online de Anomalias (Seção 4.2.2)
O algoritmo supervisório em tempo real proposto segue um ciclo de 5 etapas:
1. Ajusta o modelo `ARIMA(p, d, q)` inicial sobre a janela inicial de operação do poço (ex.: primeiros 100 pontos).
2. Prevê as observações futuras $\hat{X}_t$ e calcula o `MAE` em relação aos dados reais recém-adquiridos $X_t$.
3. **Se $\text{MAE} \le \text{tolerância}$:** o estado é considerado normal e os parâmetros do `ARIMA` são atualizados incrementalmente com os novos dados.
4. **Se $\text{MAE} > \text{tolerância}$:** uma **anomalia é sinalizada** (pontos vermelhos nas Fig. 45 e 47).
5. **Adaptação pós-anomalia:** o algoritmo recalcula novos hiperparâmetros $(p, d, q)$ com os dados futuros subsequentes para criar um novo `ARIMA` que absorva a nova tendência/regime e retome o monitoramento contínuo (visível nas descontinuidades da linha vermelha da Fig. 44).

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

Como o trabalho foca em **previsão de séries temporais (regressão) + detecção por limiar de resíduo (`MAE`)** e **inferência estatística**, as métricas reportadas são `AIC`, `MAE`, `MAPE (%)`, `RMSE` e `CVRMSE (%)` para o 3W (não há F1-Score, Acurácia de classificação, FAR/FDR ou latência em segundos tabelados para classificação multiclasse).

### Benchmark 1 — Série de Dados 1 (`P-PDG`, Poço 12, pós-fechamento espúrio da DHSV, janela de 2 min)
Estimativa inicial via ACF/PACF: $p \approx 2$, $q \approx 6$, $d = 0$. Melhor modelo no *grid search* AIC: `ARIMA(1, 0, 10)`.

**Seleção por AIC e Erros de Treino (Tabela 34 e Tabela 35):**

| Modelo | AIC | MAE (Treino) | MAPE (%) (Treino) | RMSE (Treino) | CVRMSE (%) (Treino) |
|---|---:|---:|---:|---:|---:|
| `ARIMA(p=1, d=0, q=10)` | **2.359,65** | 4.731,40 | 0,0134 | 35.467,32 | 0,0997 |
| `ARIMA(p=2, d=0, q=10)` | 2.360,78 | **4.649,08** | **0,0132** | 35.459,67 | **0,0996** |
| `ARIMA(p=1, d=0, q=11)` | 2.361,54 | 4.719,86 | 0,0134 | 35.466,15 | 0,0997 |
| `ARIMA(p=1, d=0, q=12)` | 2.363,42 | 4.709,08 | 0,0133 | 35.464,93 | 0,0997 |
| `ARIMA(p=5, d=0, q=13)` | 2.363,62 | 5.127,39 | 0,0145 | **35.439,38** | **0,0996** |

**Desempenho na Previsão de Valores Futuros — *Out-of-Sample* (Tabela 36):**

| Modelo | MAE (Futuro) | MAPE (%) (Futuro) | RMSE (Futuro) | CVRMSE (%) (Futuro) |
|---|---:|---:|---:|---:|
| `ARIMA(p=1, d=0, q=10)` | **9.215,06** | **0,0259** | **11.135,83** | **0,0313** |
| `ARIMA(p=2, d=0, q=10)` | 10.504,81 | 0,0295 | 13.405,02 | 0,0376 |
| `ARIMA(p=1, d=0, q=11)` | 9.708,03 | 0,0273 | 12.114,69 | 0,0340 |
| `ARIMA(p=1, d=0, q=12)` | 10.479,64 | 0,0294 | 13.362,63 | 0,0375 |
| `ARIMA(p=5, d=0, q=13)` | 21.344,12 | 0,0599 | 23.138,89 | 0,0650 |

---

### Benchmark 2 — Série de Dados 2 (`P-MON-CKP`, Poço 12, sinal de alta amplitude, janela de 340 s)
Estimativa inicial via ACF/PACF: $p \approx 2$, $q \approx 10$, $d = 0$. O *grid search* exigiu defasagens muito maiores devido à volatilidade do sinal.

**Seleção por AIC, Treino e Previsão Futura (Tabelas 37, 38 e 39):**

| Modelo | AIC | MAE (Treino) | MAPE (%) (Treino) | RMSE (Treino) | CVRMSE (%) (Treino) | MAE (Futuro) | MAPE (%) (Futuro) | RMSE (Futuro) | CVRMSE (%) (Futuro) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ARIMA(p=11, d=0, q=19)` | **5.151,03** | **220,11** | **0,0027** | **491,16** | **0,0060** | 8.140,23 | 0,0997 | 9.571,50 | 0,1172 |
| `ARIMA(p=11, d=0, q=17)` | 5.162,84 | 229,91 | 0,0028 | 497,04 | 0,0061 | **7.962,77** | **0,0975** | **9.501,25** | **0,1164** |
| `ARIMA(p=9, d=0, q=19)` | 5.163,25 | 222,68 | 0,0027 | 496,89 | 0,0061 | 8.205,80 | 0,1005 | 9.586,71 | 0,1174 |
| `ARIMA(p=9, d=0, q=18)` | 5.167,53 | — | — | — | — | — | — | — | — |
| `ARIMA(p=8, d=0, q=18)` | 5.170,33 | — | — | — | — | — | — | — | — |

*Nota:* Apesar de obter menor erro relativo no treino (`MAPE = 0,0027%`), o modelo apresentou degradação acentuada na previsão futura (`MAPE ≈ 0,10%`, `CVRMSE ≈ 0,117%`), acompanhando apenas a média móvel do sinal errático (Fig. 37–38).

---

### Benchmark 3 — Série de Dados 3 (`P-PDG`, Poço 11, pós-fechamento espúrio da DHSV, janela de 80 s)
Estimativa inicial via ACF/PACF: $p \approx 2$, $q \approx 3$, $d = 0$.

**Seleção por AIC, Treino e Previsão Futura (Tabelas 40, 41 e 42):**

| Modelo | AIC | MAE (Treino) | MAPE (%) (Treino) | RMSE (Treino) | CVRMSE (%) (Treino) | MAE (Futuro) | MAPE (%) (Futuro) | RMSE (Futuro) | CVRMSE (%) (Futuro) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ARIMA(p=2, d=0, q=0)` | **1.649,43** | **4.601,91** | **0,0123** | 16.279,26 | 0,0433 | 5.752,12 | 0,0153 | 6.357,24 | 0,0169 |
| `ARIMA(p=2, d=0, q=1)` | 1.651,13 | 4.624,59 | **0,0123** | **16.107,29** | **0,0429** | 7.454,66 | 0,0198 | 8.200,34 | 0,0218 |
| `ARIMA(p=3, d=0, q=0)` | 1.651,37 | 4.616,93 | **0,0123** | 16.267,99 | 0,0433 | 5.433,02 | 0,0145 | 6.016,93 | 0,0160 |
| `ARIMA(p=2, d=0, q=2)` | 1.652,08 | 4.785,98 | 0,0128 | 16.149,04 | 0,0430 | **3.329,73** | **0,0089** | **4.244,24** | **0,0113** |
| `ARIMA(p=4, d=0, q=0)` | 1.652,37 | 4.778,22 | 0,0127 | 16.184,69 | 0,0431 | 3.596,79 | 0,0096 | 4.405,09 | 0,0117 |
| `ARIMA(p=3, d=0, q=1)` | 1.653,18 | 4.665,73 | 0,0124 | 16.246,94 | 0,0433 | 4.697,88 | 0,0125 | 5.265,54 | 0,0140 |
| `ARIMA(p=2, d=0, q=3)` | 1.653,40 | 4.941,18 | 0,0132 | 16.269,53 | 0,0433 | 9.493,73 | 0,0253 | 10.355,71 | 0,0276 |

*Observação crítica:* O 4º melhor modelo segundo o `AIC` de treino (`ARIMA(2, 0, 2)`) obteve a **melhor acurácia preditiva futura** (`MAPE = 0,0089%`, `CVRMSE = 0,0113%`), superando o ótimo de `AIC` (`ARIMA(2, 0, 0)`).

### Resultados Qualitativos da Detecção Online via MAE (Seção 4.2.2)
- **Estudo de Caso 1 (Poço 1):** Durante as primeiras ~3h30min (~800 observações) o `MAE` manteve-se estável e baixo; após o início da anomalia, múltiplos pontos ultrapassaram a tolerância de `MAE` (marcados em vermelho na Fig. 45), disparando a reestimação dos hiperparâmetros do `ARIMA`.
- **Estudo de Caso 2 (Poço 2):** Mesmo com pequenas discrepâncias entre valor previsto e real em operação normal (Fig. 46), o `MAE` permaneceu abaixo da tolerância; os picos de `MAE` próximos às **06:00** e **06:40** (Fig. 47) coincidiram exatamente com os eventos anômalos visíveis na curva de pressão (Fig. 48).

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

### Limitações e Armadilhas Identificadas no Trabalho
1. **Univariado e Linear:** O `ARIMA` modela uma única série por vez e assume relações lineares/estacionárias; falha em capturar oscilações não-lineares erráticas de `P-MON-CKP` (Série 2) e amplia rapidamente as bandas de confiança de 95% conforme o horizonte futuro cresce (Fig. 29–30).
2. **Desalinhamento entre `AIC` de treino e erro *out-of-sample*:** Na Série 1 (`ARIMA(5,0,13)` tinha AIC quase idêntico a `ARIMA(1,0,10)`, mas mais que dobrou o `MAE` futuro) e na Série 3 (`ARIMA(2,0,2)` foi 4º no `AIC`, mas 1º no `MAE` futuro). Critérios de verossimilhança em janela curta não garantem generalização em horizonte futuro.
3. **Ausência de classificação do tipo de falha:** O método detecta *que* houve mudança de tendência (anomalia binária via limiar de `MAE`), mas **não diagnostica qual das 8 classes de falha do 3W** ocorreu.
4. **Custo do *grid search* online:** Recalcular busca em grade exaustiva de $(p, q)$ a cada mudança de regime (ex.: até $p=11, q=19$ em `P-MON-CKP`) pode introduzir latência computacional significativa se executado a 1 Hz para múltiplos sensores simultaneamente.
5. **Sensibilidade do KS a amostras grandes e multimodalidade (Seção 4.1.4):** Testes de aderência não-paramétricos como Kolmogorov-Smirnov tornam-se excessivamente rigorosos para $n$ grande ($n=3.669 \implies ks_{\text{crit}} = 0{,}022$) e rejeitam distribuições válidas se dados de regimes operacionais distintos forem misturados sem padronização prévia.

### Lições Diretas para as 4 Camadas do *3W Well Copilot*
1. **Camada `replay` (Streaming 1 Hz):**
   - Ao reproduzir poços reais a 1 Hz (ex.: `WELL-00011`, `WELL-00012`), diferenças de escala física entre `P-PDG` ($\sim 10^7$ Pa) e `P-MON-CKP` ($\sim 10^6$ Pa) tornam o `MAE` absoluto incomparável entre sensores. O replay deve expor métricas normalizadas (`MAPE` / `CVRMSE`) ou `Z-score` do resíduo quando comparar variáveis distintas.
2. **Camada `detection` (Motor LightGBM / TreeSHAP / ISA-18.2):**
   - **Detecção híbrida ARIMA/Resíduo + LightGBM:** Como sugerido pelo próprio autor no Cap. 5 (combinar ARIMA com modelos não-lineares como RNA), usar o **erro de previsão de curto prazo (`MAE`/`RMSE` móvel ou resíduo AR de 1 passo)** como *feature* adicional no **LightGBM** ajuda a antecipar mudanças iminentes de tendência na transição `0 -> +100 -> falha`, sem depender apenas de estatísticas atrasadas de janela.
   - **Normalização por poço/regime antes de agregação global:** A lição da Seção 4.1.4 (padronizar cada tubo antes de unir o conjunto global para evitar falsas distribuições multimodais) aplica-se diretamente aos sensores do 3W: poços diferentes têm patamares nominais de pressão distintos (`P-PDG` varia dezenas de bar entre poços); padronizar desvios em relação ao *baseline* normal do poço (ou usar derivadas/diferenças) evita que o classificador confunda regime de poço com anomalia.
   - **Calibração de tolerância ISA-18.2:** O Estudo de Caso 2 (Fig. 46–47) mostra que pequenas diferenças permanentes de *offset* não devem disparar alarme se o `MAE` permanecer abaixo da tolerância — alinhado com bandas mortas (*deadbands*) e *shelving* do padrão ISA-18.2 para evitar *alarm flooding* em sinais ruidosos como `P-MON-CKP`.
3. **Camada `agent_rag` (SOPs e Diagnóstico):**
   - Contextualizar o risco estrutural de **fechamento espúrio da DHSV (Classe 2)** nos SOPs: além da perda de produção por parada inoportuna, o fechamento brusco gera ondas/transientes de pressão que solicitam mecanicamente a coluna e os revestimentos, justificando verificação imediata da integridade de pressão em `P-PDG` e `P-MON-CKP` antes da reabertura.
4. **Camada `ui` (Sala de Controle):**
   - A visualização usada nas Fig. 29, 37, 44 e 45 traz um padrão excelente para o painel do operador: exibir **série real + previsão de curto prazo + banda de confiança de 95% (cinza) + gráfico inferior sincronizado de `MAE` com linha de tolerância e marcadores vermelhos de alarme** — tornando transparente *quando* e *por que* o monitor detectou o desvio de tendência.

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

> **Convenção de paginação:** A numeração impressa no corpo do documento começa na página 14, que corresponde à página **15** do arquivo PDF ($\text{PDF} = \text{Impressa} + 1$). Abaixo informam-se ambas quando aplicável.

| Seção / Capítulo | Conteúdo Principal | Páginas Impressas (PDF) |
|---|---|---|
| **Pré-textuais** | Capa, folha de rosto, ficha catalográfica, banca, agradecimentos, Resumo, Abstract, Listas de Figuras (48), Tabelas (42), Abreviaturas e Sumário | s/n (PDF 1–14) |
| **Cap. 1 — Introdução** | Contextualização de integridade de revestimentos e Digital Twin, objetivos, organização e delimitação do escopo | 14–17 (PDF 15–18) |
| **Cap. 2 — Inferência Estatística de Dados** | Distribuições contínuas (Tabela 1), Método dos Momentos (Tabela 2), Máxima Verossimilhança, Testes $\chi^2$, Kolmogorov-Smirnov e Anderson-Darling, viés-variância (Fig. 1), AIC/BIC, propagação de incertezas (Eq. 2.8–2.11) e truncamento de distribuições (Eq. 2.12–2.16) | 18–28 (PDF 19–29) |
| **Cap. 3 — Previsão de Dados por Modelos ARIMA** | Autocovariância, ACF, PACF, formulação AR, MA, ARMA, ARIMA($p,d,q$), critério AIC para ARIMA (Eq. 3.12) e métricas de acurácia MAE, MAPE, RMSE, CVRMSE (Eq. 3.13–3.16) | 29–35 (PDF 30–36) |
| **Cap. 4 (Seção 4.1) — Inferência em Tubulares** | Análise tubo a tubo (`avgWT`, `avgOD`, Tabelas 3–16), dados mecânicos (`YS`, `UTS`, Tabelas 17–20), análise global multimodal (Tabelas 21–24, Fig. 8–9), incerteza de medição (Tabelas 25–26), expansão para 94 distribuições `scipy.stats` (Tabelas 27–31) e padronização Z-score eliminando multimodalidade (Tabelas 32–33, Fig. 18–21) | 36–62 (PDF 37–63) |
| **Cap. 4 (Seção 4.2) — Previsão e Detecção no 3W** | Aplicação do 3W Dataset (Vargas et al., 2019): Série 1 (`P-PDG`, Poço 12, Tab. 34–36, Fig. 22–30), Série 2 (`P-MON-CKP`, Poço 12, esquema Fig. 31, Tab. 37–39, Fig. 32–38), Série 3 (`P-PDG`, Poço 11, Tab. 40–42, Fig. 39–43) e metodologia adaptativa online baseada em `MAE` com 2 estudos de caso (Fig. 44–48) | 63–80 (PDF 64–81) |
| **Cap. 5 — Conclusão e Trabalhos Futuros** | Síntese dos resultados de inferência e previsão; recomendação de modelos híbridos `ARIMA + RNA` para ganho de precisão e robustez | 81–82 (PDF 82–83) |
| **Referências** | 27 referências bibliográficas (API TR 5C3, Vargas et al. 2019, SciPy 1.0, Klever & Tamano, Gouveia, Oliveira, Silva, etc.) | 83–84 (PDF 84–85) |
