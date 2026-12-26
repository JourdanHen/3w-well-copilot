---
title: "Comparação de classificadores para detecção de anomalias em poços produtores de petróleo"
author: "Wander Fernandes Júnior"
advisor: "Profa. Dra. Kelly Assis de Souza Gazolli (Orientadora); Profa. Dra. Karin Satie Komati (Orientadora)"
year: 2022
institution: "Instituto Federal do Espírito Santo (IFES) – Programa de Pós-Graduação em Computação Aplicada"
degree_type: "master_dissertation"
original_language: "pt"
page_count: 66
source_pdf: "docs/references/academic_pdfs/theses_and_tccs/master_degree_dissertation_wander_junior.pdf"
classes_3w_covered: [0, 1, 2, 5, 6, 7, 8]
variables_3w_used: ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP", "P-JUS-CKGL", "T-JUS-CKGL", "QGL"]
models_evaluated: ["Local Outlier Factor (LOF)", "Isolation Forest (Floresta de Isolamento)", "One-Class SVM (OCSVM)", "Elliptic Envelope (MCD / Envelope Elíptico)", "Autoencoder Feedforward", "Autoencoder LSTM", "Autoencoder LSTM + LOF"]
relevant_project_layers: ["replay", "detection"]
---

# Comparação de classificadores para detecção de anomalias em poços produtores de petróleo

- **Autor:** Wander Fernandes Júnior (empregado da Petrobras)
- **Orientação:** Profa. Dra. Kelly Assis de Souza Gazolli (IFES) e Profa. Dra. Karin Satie Komati (IFES) — banca com Prof. Dr. Hilário Seibel Júnior e Prof. Dr. Patrick Marques Ciarelli, apoio técnico de Dr. Ricardo E. V. Vargas
- **Instituição / Grau:** Dissertação de Mestrado em Computação Aplicada — IFES (Serra/ES, 2022)
- **Extensão:** 66 páginas (idioma original: português)
- **Publicação associada:** Fernandes Júnior et al. (2020), *XXIII Congresso Brasileiro de Automática (CBA 2020)*

> [!NOTE]
> **Nota de fidelidade sobre extração do PDF:** No PDF original, diversas tabelas numéricas (Tabelas 1–11) e equações (Equações 1–16) foram inseridas como imagens rasterizadas, não retornando texto na camada `page_text`. Este documento reporta **estritamente** os valores numéricos, hiperparâmetros e conclusões presentes no texto extraído do documento, sem extrapolar células ocultas nas imagens.

---

## 1. Problema, Escopo e Contribuição Central

O trabalho avalia e compara **classificadores de classe única (*One-Class Classifiers* — OCC / *novelty detection*)** treinados apenas com dados normais para detectar anomalias em poços marítimos surgentes no **Petrobras 3W Dataset (versão 1.0 — Vargas et al., 2019, 1.984 instâncias)**.

A pesquisa divide-se em duas frentes:
1. **Avaliação rigorosa seguindo o Benchmark de Detecção de Anomalias de Vargas (2019):** Classificadores treinados **no nível de instância** (um modelo independente por instância/poço), com calibração prévia de hiperparâmetros via `ParameterGrid` em **426 instâncias simuladas** e teste em instâncias reais das classes que possuem período normal $\ge 20$ minutos (**Classes 1, 2, 5, 6, 7 e 8**). Foram comparados cenários **com** e **sem** extração de características estatísticas, aplicando testes estatísticos não-paramétricos de **Friedman** e **Wilcoxon com correção de Bonferroni** ($\alpha = 5\%$).
2. **Experimentos Complementares com Agrupamento de Instâncias:** Como redes neurais (*Autoencoders*) tiveram desempenho fraco quando treinadas com os poucos dados de uma única instância, o autor agrupa todas as instâncias (um único modelo global por algoritmo) e investiga: (a) uso conjunto de *Autoencoder LSTM* (redução de dimensionalidade) + *LOF*, e (b) combinação gradativa de instâncias reais com $10\%$ a $50\%$ das instâncias simuladas para estabilizar o treinamento da rede neural.

---

## 2. Física do Poço e Assinaturas Operacionais no 3W

- **Arquitetura do sistema monitorado:** Poços marítimos surgentes com completação submarina e 8 sensores amostrados a **1 Hz**: fundo de poço (`P-PDG`), árvore de natal molhada (`P-TPT`, `T-TPT`), *choke* de produção na plataforma (`P-MON-CKP`, `T-JUS-CKP`) e linha de *gas-lift* (`P-JUS-CKGL`, `T-JUS-CKGL`, `QGL`), além da válvula de segurança subsuperficial `DHSV`.
- **Degradação da qualidade dos dados no 3W:** Das $15.872$ séries individuais ($1.984 \text{ instâncias} \times 8 \text{ variáveis}$), **$4.947$ ($31{,}17\%$) são variáveis ausentes** e **$1.535$ ($9{,}67\%$) são variáveis congeladas** por falhas de sensores, redes de comunicação ou inaplicabilidade da variável ao poço.
- **Dinâmicas temporais distintas entre anomalias:** O tempo até o estado estável varia de **15 minutos** (Instabilidade de Fluxo, Classe 4) e ~**35 minutos** (Fechamento Espúrio de DHSV, Classe 2) até **~8h30** (Aumento Abrupto de BSW, Classe 1) e **até 72 horas** (Incrustação em CKP, Classe 7).
- **Por que o LOF superou OCSVM e Envelope Elíptico:** O autor formula a hipótese de que **mesmo os períodos de operação normal não formam uma região única e unimodal bem delimitada** (premissa do Envelope Elíptico MCD e de uma fronteira única simples no OCSVM). Em vez disso, o regime normal se distribui em **múltiplos agrupamentos locais** (*multi-clusters* operacionais), favorecendo métodos baseados em densidade local como o **Local Outlier Factor (LOF)**.

---

## 3. Pipeline de Dados, Pré-processamento e Janelamento

### 3.1 Regras do Benchmark (Nível de Instância)
1. **Seleção de classes e instâncias:** Apenas classes com períodos normais $\ge 20\text{ minutos}$ antes do evento (**Classes 1, 2, 5, 6, 7 e 8**; excluindo Classes 3 e 4).
2. **Amostragem por janela deslizante:** Extração de até **15 amostras por instância**, cada uma com **180 observações (3 minutos a 1 Hz)**.
3. **Divisão Treino / Validação-Teste dentro de cada instância:**
   - Dos períodos **normais**: os primeiros **60%** formam o conjunto de treino; os últimos **40%** compõem a parte normal do conjunto de teste.
   - Dos períodos **anômalos**: **100%** vão exclusivamente para o teste (treino estritamente *one-class* / normalidade), balanceando o conjunto de teste com o mesmo número de amostras normais e anômalas.
4. **Limpeza de variáveis por amostra/instância:**
   - Variáveis com **$> 10\%$ de valores ausentes** são descartadas integralmente.
   - Variáveis com **desvio padrão $< 1\%$** (sinais congelados ou quase constantes) são descartadas integralmente.
5. **Padronização:** `StandardScaler` ($\mu, \sigma$ calculados exclusivamente nos dados de treinamento de cada instância e aplicados à validação/teste).

### 3.2 Regras dos Experimentos Complementares (Agrupamento de Instâncias)
- Mesma filtragem de classes (1, 2, 5, 6, 7, 8) e mesmo pré-processamento por janela, porém **todas as amostras normais de treino das instâncias são concatenadas** em um único conjunto global de treinamento (60% normal treino / 40% normal validação + 100% anômalas na validação).
- **Combinação Reais + Simuladas:** As instâncias simuladas foram divididas em duas metades: 50% para calibração de hiperparâmetros e os outros 50% adicionados gradualmente (em passos de **10% em 10% até 50%**) às instâncias reais.

---

## 4. Engenharia de Atributos (Features) e Modelos

### 4.1 Cenários de Representação de Entrada
- **Com extração de características (`tsfresh`, configuração mínima):** 6 estatísticas por variável preservada: `mediana`, `média`, `desvio padrão`, `variância`, `máximo` e `mínimo`.
- **Sem extração de características:** As séries temporais janeladas e padronizadas são passadas diretamente como entrada (necessário para comparação justa com o *Autoencoder LSTM*).

### 4.2 Classificadores de Classe Única Avaliados (`scikit-learn` & `TensorFlow`)
1. **Local Outlier Factor (LOF):** Baseado em densidade local relativa aos $k$ vizinhos mais próximos, configurado com `novelty = True` para inferência em novos dados; calibração de $k$, métrica de distância e contaminação.
2. **Isolation Forest (Floresta de Isolamento):** *Ensemble* de árvores aleatórias que isolam anomalias mais próximas da raiz; calibração de `n_estimators`, `max_samples`, `max_features` e contaminação.
3. **One-Class SVM (OCSVM):** Separação da origem em espaço de kernel (linear, polinomial, RBF); ajuste de `kernel`, $\gamma$ e fração de outliers $\nu$.
4. **Envelope Elíptico (*Minimum Covariance Determinant* — MCD):** Estimador robusto (`fastmcd`) resistente ao efeito de mascaramento por outliers, usando distância de Mahalanobis.
5. **Autoencoder Feedforward:** Rede simétrica totalmente conectada minimizando erro de reconstrução (MAE); anomalias geram maior erro de reconstrução.
6. **Autoencoder LSTM:** Encoder e decoder baseados em células LSTM para capturar dependências temporais de longo prazo.
7. **Pipeline Híbrido (Autoencoder LSTM + LOF):** Baseado em Elsayed et al. (2020), utiliza a saída comprimida da camada *encoder* do LSTM como vetor de entrada para o classificador LOF.

*(Nota: As matrizes exatas de hiperparâmetros testados e os valores ótimos por tabela constavam nas Tabelas 5, 7, 9, 10 e 11, renderizadas como imagem no PDF original).*

---

## 5. Métricas e Resultados Quantitativos (Benchmarks)

### 5.1 Experimento 1 — Nível de Instância COM Extração de Características (`tsfresh`)
- **Melhor modelo (instâncias reais):** **LOF com F1 = 0,870 (87,0%)**, seguido por **Isolation Forest com F1 = 0,701** (comparável ao benchmark de Vargas, 2019: Isolation Forest `F1 = 0,727` e OCSVM sigmóide `F1 = 0,470`).
- **Significância estatística:** Teste de Friedman rejeitou $H_0$ ($p = 2{,}432 \times 10^{-20}$). Testes pareados de Wilcoxon com ajuste de Bonferroni confirmaram que o **LOF superou estatisticamente todos os demais classificadores** avaliados; Isolation Forest e OCSVM não apresentaram melhoria estatística sobre Vargas (2019).

### 5.2 Experimento 2 — Nível de Instância SEM Extração de Características (Séries Diretas)
- **Melhor modelo (instâncias reais):** **LOF com F1 = 0,859 (85,9%)**, seguido por **Envelope Elíptico com F1 = 0,650** e **Autoencoder LSTM com F1 = 0,627**.
- **Significância estatística:** Teste de Friedman ($p = 3{,}812 \times 10^{-19}$). Wilcoxon com Bonferroni confirmou novamente superioridade do **LOF sobre todos os competidores**. Envelope Elíptico, Autoencoder LSTM e Isolation Forest foram estatisticamente superiores apenas ao classificador ingênuo (*Dummy*); já **Autoencoder Feedforward e OCSVM não foram estatisticamente melhores que o *Dummy***.

### 5.3 Experimento 3 — Agrupamento de Instâncias (Modelo Único Global)
- **Autoencoder LSTM (global, instâncias reais):** Subiu de `F1 = 0,627` (por instância) para **`F1 = 0,815` (81,5%)**, aproximando-se numericamente do LOF por instância com a vantagem de manter **um único modelo em vez de um por poço**, além de potencial maior resiliência a *concept drift*.
- **Híbrido Autoencoder LSTM + LOF:** A aplicação do LOF sobre o espaço latente do *encoder* LSTM **reduziu** o F1 em relação ao LOF direto tanto em dados simulados quanto reais.
- **Instabilidade de aprendizado em reais puros vs. Reais + Simuladas:** Nas curvas de aprendizado (Fig. 18), o Autoencoder LSTM estabilizou o erro de reconstrução nos dados simulados, mas oscilou nos dados reais puros mesmo aumentando épocas. Ao adicionar gradualmente instâncias simuladas às reais:
  - Calibração com 50% das simuladas: `F1 = 0,884` (vs. `0,904` com 100% simuladas).
  - Real + 50% das simuladas restantes: **`F1 = 0,866`** com estabilização clara das curvas de aprendizado (Fig. 19).

### Quadro-Resumo dos Resultados Extraíveis do Texto

| Cenário / Experimento | Melhor Modelo | Métrica F1 (Reais) | Principais Comparadores / Observações |
|---|---|---:|---|
| Benchmark por instância **com features** | **LOF** | **0,870** | IF = 0,701; Vargas (2019): IF = 0,727, OCSVM = 0,470 |
| Benchmark por instância **sem features** | **LOF** | **0,859** | Envelope Elíptico = 0,650; AE-LSTM = 0,627; AE-FF e OCSVM $\approx$ Dummy |
| Agrupamento de instâncias (modelo único) | **Autoencoder LSTM** | **0,815** | Ganho expressivo sobre 0,627; híbrido AE-LSTM+LOF piorou o LOF |
| Agrupamento (Reais + 50% Simuladas) | **Autoencoder LSTM** | **0,866** | Estabilizou curva de aprendizado (100% sim. = 0,904; 50% sim. = 0,884) |

---

## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot

1. **Multimodalidade da Operação Normal (`detection`):** A vitória folgada do **LOF** (0,870) sobre métodos de envelope único (OCSVM, MCD) reforça que o estado normal `0` de um poço (ou frota) possui **múltiplos sub-regimes operacionais**. Modelos globais precisam acomodar múltiplos clusters normais (como árvores de decisão / LightGBM com divisões não-lineares ou modelos locais baseados em densidade).
2. **Realidade de Dados Insuficientes por Poço para Deep Learning (`detection`):** Redes neurais (*Autoencoder LSTM*) fracassam no regime *per-well* (`F1 = 0,627`) quando recebem apenas ~60% dos primeiros minutos normais de uma única instância, exigindo **agrupamento multi-instância** (`0,815`) e **injeção controlada de instâncias simuladas (`0,866`)** para estabilizar o gradiente.
3. **Filtro por Desvio Padrão Mínimo (`replay` & `detection`):** Além de cortar variáveis com $>10\%$ de `NaN`, a regra de cortar variáveis com **$\sigma < 1\%$** detecta sensores congelados de forma simples e robusta sem depender de contagem exata de valores únicos.
4. **Cuidado com Data Leakage no Benchmark de Vargas (2019) (`detection`):** O protocolo do benchmark original retira treino (60% iniciais) e teste (40% finais + falha) de **dentro da mesma instância**. Embora útil para *novelty detection* específico de um poço recém-colocado em operação, essa métrica (`0,870`) **não mede generalização *cross-well*** (ao contrário do *well split* de Bruno Carvalho, 2021). O Copilot deve separar claramente métricas *within-well* vs. *cross-well*.
5. **Custo Operacional de 1 Modelo por Poço vs. Modelo Único (`detection`):** O autor alerta explicitamente na Conclusão que manter um modelo LOF calibrado por poço pode se tornar custoso em campos com dezenas/centenas de poços, favorecendo modelos globais agrupados (como nosso LightGBM multiclasse unificado) desde que alimentados com diversidade suficiente (reais + simuladas).

---

## 7. Mapa Estrutural do PDF Original (Capítulos e Páginas)

| Seção / Elemento | Páginas (PDF) | Conteúdo Principal |
|---|---:|---|
| Pré-textuais (Resumo, Abstract, Listas, Sumário) | 1–15 | Ficha catalográfica, resumos PT/EN, 19 figuras, 11 tabelas e siglas |
| **Cap. 1 – Introdução** | 16–20 | Contexto ANP/pré-sal (66,4% da produção em 119 poços, ~18 Mbbl/d/poço), motivação e objetivos |
| **Cap. 2 – Referencial Teórico** | 21–29 | Sistema de produção (Fig. 2), 3W dataset (Tabelas 1–3, Figs. 3–4), incidência de missing/frozen (31,17% / 9,67%), trabalhos correlatos |
| **Cap. 3 – Metodologia** | 30–48 | Pré-processamento (Fig. 6), extração `tsfresh` (Fig. 7), OCSVM, Isolation Forest, LOF, Envelope Elíptico (MCD), Autoencoder FF/LSTM (Eqs. 1–16, Figs. 8–16), métricas e Friedman/Wilcoxon |
| **Cap. 4 – Resultados e Discussões** | 49–59 | **4.1 Benchmark Vargas** (com features: Tabelas 5–6; sem features: Tabelas 7–8); **4.2 Agrupamento** (AE-LSTM+LOF: Tabela 9, Fig. 18; Reais+Simuladas: Tabelas 10–11, Fig. 19) |
| **Cap. 5 – Conclusão e Referências** | 60–66 | Síntese comparativa (por poço vs. modelo único, *concept drift*), trabalhos futuros e bibliografia |
