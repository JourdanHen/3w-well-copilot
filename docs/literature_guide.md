# Guia Completo de Literatura e Estudo — Projeto 3W Well Copilot

Este guia organiza **toda a bibliografia necessária** (Artigos de Periódicos/Congressos, Teses de Doutorado, Dissertações de Mestrado e TCCs) para fundamentar a matemática, a física dos poços offshore e a engenharia de IA Agêntica + RAG do projeto.

> **Boa notícia:** O catálogo oficial completo da Petrobras (+230 citações) já está salvo localmente em [`docs/references/3w_official/LISTS_OF_CITATIONS.md`](references/3w_official/LISTS_OF_CITATIONS.md), **24 trabalhos acadêmicos completos em PDF (8 Teses de Doutorado, 9 Dissertações de Mestrado, 6 TCCs e 1 Monografia)** já estão em `docs/references/academic_pdfs/theses_and_tccs/`, e suas **versões estruturadas em Markdown (`.md`)** — otimizadas para leitura rápida e agentes de IA — estão versionadas em [`docs/references/academic_md/`](references/academic_md/README.md)!

---

## Parte 1 — Trabalhos Completos JÁ INCLUÍDOS na Pasta do Projeto (`docs/references/academic_pdfs/theses_and_tccs/`)

Você **não precisa procurar** os 24 PDFs abaixo — eles já estão baixados localmente no seu projeto. Abaixo estão classificados por prioridade de estudo e por qual camada do sistema cada um resolve:

### A. Teses de Doutorado (8 PDFs já incluídos)

| Prioridade | Arquivo Local (`theses_and_tccs/`) | Autor, Ano e Universidade | Por que estudar no nosso projeto |
| :---: | :--- | :--- | :--- |
| **P0 (Essencial)** | `doctoral_thesis_ricardo_vargas.pdf` | **R. E. V. Vargas (2019)** — UFES | **A tese criadora do 3W.** Detalha a física dos eventos indesejáveis em poços offshore, a anatomia dos sensores (`PDG`, `TPT`, `PCK`, `DHSV`), falhas de instrumentação e os primeiros benchmarks oficiais. |
| **P0 (Essencial)** | `doctoral_thesis_afranio_junior.pdf` | **A. J. M. Junior (2023)** — COPPE/UFRJ | **Integração Humano-Máquina no monitoramento industrial.** Fundamenta diretamente a **Camada 3 e Camada 4** (como apresentar diagnósticos baseados em dados para operadores de sala de controle sem sobrecarga cognitiva). |
| **P0 (Essencial)** | `doctoral_thesis_pedro_aranha.pdf` | **P. E. Aranha (2025)** — USP | **Integridade de poços offshore e DHSV (Classe 2).** Metodologias modernas *data-driven* para predição de anomalias críticas de integridade e árvores de decisão/modelos híbridos. |
| **P1 (Expansão)** | `doctoral_thesis_lucas_lopes.pdf` | **L. G. O. Lopes (2025)** — UFAL | **Open-World Learning no 3W.** Base perfeita para o requisito de **expansão futura de escopo**: como detectar que uma anomalia pertence a uma classe ainda não treinada no MVP sem forçar classificação errada. |
| **P1 (Dados)** | `doctoral_thesis_andre_machado.pdf` | **A. P. F. Machado (2024)** — UFES | Seleção de conjuntos de treino, agrupamento dinâmico de séries temporais e classificadores *one-class* para operação normal heterogênea. |
| **P2 (Complementar)** | `doctoral_thesis_evren_turan.pdf` | **E. M. Turan (2024)** — NTNU (Noruega) | Otimização e ML em Engenharia de Sistemas de Processos (*Process Systems Engineering*) aplicados à classificação dos eventos do 3W. |
| **P2 (Complementar)** | `doctoral_thesis_ilan_figueiredo.pdf` | **I. S. Figueirêdo (2023)** — SENAI CIMATEC | Autoaprendizagem profunda e manutenção preditiva em ambiente offshore com poucos rótulos. |
| **P2 (Complementar)** | `doctoral_thesis_yan_li.pdf` | **Y. Li (2023)** — UMass Lowell (EUA) | Monitoramento de iminência de eventos críticos e transições de estado em streams de dados. |

---

### B. Dissertações de Mestrado (9 PDFs já incluídos + 1 link externo UFRGS)

| Prioridade | Arquivo Local (`theses_and_tccs/`) | Autor, Ano e Instituição | Por que estudar no nosso projeto |
| :---: | :--- | :--- | :--- |
| **P0 (Essencial)** | `master_degree_dissertation_antonio_azevedo.pdf` | **A. A. M. Azevêdo (2024)** — COPPE/UFRJ | **Melhor Análise Exploratória (EDA) do 3W.** Disseca missing values, sensores congelados, correlações físicas e armadilhas de pré-processamento antes do treino de ML. |
| **P0 (Essencial)** | `master_degree_dissertation_mayara_santos.pdf` | **M. J. R. Santos (2020)** — UFF | **Foco direto em Garantia de Escoamento (*Flow Assurance*).** Excelente base física e operacional sobre **Hidratos (Classe 8)**, **Golfada Severa (Classe 3)** e **BSW (Classe 1)** para alimentar nossos SOPs do RAG. |
| **P1 (Motor ML)** | `master_degree_dissertation_wander_junior.pdf` | **W. F. Junior (2022)** — IFES | Comparação sistemática de classificadores supervisionados e *one-class* no 3W — ótimo benchmark de métricas e janelamento. |
| **P1 (Expansão)** | `master_degree_dissertation_bruno_carvalho.pdf` | **B. G. Carvalho (2021)** — UFES | Seleção de features e ajuste de hiperparâmetros focados em instabilidade de escoamento e golfadas (*Classes 3 e 4*). |
| **P1 (Confiabilidade)** | `master_degree_dissertation_luiz_muller.pdf` | **L. Müller (2021)** — USP | Metodologia baseada em **engenharia de confiabilidade** para gestão de integridade de poços em produção (conecta ML com FMEA/risco operacional). |
| **P1 (Métricas)** | `master_degree_dissertation_luciana_vignoli.pdf` | **L. E. G. Vignoli (2021)** — CEFET/RJ | Comparativo rigoroso de métodos de detecção de eventos e pontos de mudança (*change-point detection*) em séries temporais. |
| **P2 (Complementar)** | `master_degree_dissertation_chrisander_bronstad.pdf` | **C. Brønstad (2020)** — USN (Noruega) | Pipeline prático *data-driven* de detecção e identificação de eventos submarinos no 3W. |
| **P2 (Complementar)** | `master_degree_dissertation_rodrigo_nascimento.pdf` | **R. S. F. Nascimento (2021)** — UFLA | Reconhecimento de padrões em poços operados por *gas lift* e poços surgentes. |
| **P2 (Complementar)** | `master_degree_dissertation_igor_oliveira.pdf` | **I. M. N. Oliveira (2020)** — UFAL | Inferência e previsão de dados para suporte à integridade de poços. |
| **P2 (Link UFRGS)** | *[Repositório LUME UFRGS](https://lume.ufrgs.br/handle/10183/267589)* | **R. Schena (2023)** — UFRGS | Geração/validação de dados sintéticos de falha para PHM e Digital Twins. |

---

### C. Trabalhos de Conclusão de Curso — TCCs e Monografias (7 PDFs já incluídos)

Ideais para consulta rápida de engenharia de features, ensembles leves (`Random Forest`, `XGBoost`, `LightGBM`) e estruturação didática:

1. **`final_graduation_project_gabriel_rabelo.pdf`** — **G. R. Oliveira (2026, UnB):** *Análise e modelagem integrada de dados de garantia de escoamento* (recentíssimo, já alinhado às discussões modernas de garantia de escoamento).
2. **`final_graduation_project_victor_benedito.pdf`** — **V. Benedito (2025, UEM):** *Desenvolvimento de um Sistema Ensemble para a Detecção e Classificação de Anomalias em Poços de Petróleo Off-Shore* (diretamente alinhado à nossa Camada 2 com ensembles de árvores!).
3. **`final_graduation_project_luiz_albino_thiago_fernandes.pdf`** — **L. H. S. Albino & T. F. Fernandes (2023, UNICAMP):** *Detecção de falhas em poços de petróleo: algoritmos para aprimorar a análise em sistema de elevação*.
4. **`final_graduation_project_arthur_alves.pdf`** — **A. V. S. Alves (2023, UnB):** *Sensores virtuais baseados em aprendizado de máquina para poços de petróleo* (útil caso um sensor primário falhe/congele).
5. **`final_graduation_project_martim_proenca.pdf`** — **M. G. Proença (2022, UFPR):** *Modelos de aprendizado de máquina aplicados à detecção de anomalias em poços produtores de petróleo*.
6. **`final_graduation_project_renato_rosa.pdf`** — **R. L. Rosa (2020, UFF):** *Classificação de eventos indesejáveis na produção de petróleo offshore com aplicação de técnicas de IA*.
7. **`specialization_monograph_gustavo_momm.pdf`** — **G. G. Momm (2022, USP — Especialização):** *Detecção de anomalias em sensores de poços submarinos*.

---

## Parte 2 — Lista de Artigos e Livros que Recomendamos Você Baixar e Incluir em `docs/references/academic_pdfs/papers/`

Os artigos abaixo são publicados em periódicos/congressos externos (Nature, Elsevier, SPE, IEEE, Zenodo) e formam o **estado da arte (2019–2026)** para o nosso projeto. Vários são *Open Access* (download gratuito direto pelo link); os demais (Elsevier/SPE/IEEE) podem ser baixados via acesso institucional (Portal de Periódicos CAPES / UFMG) e salvos na pasta `docs/references/academic_pdfs/papers/`:

### Bloco 1 — Artigos Oficiais do Dataset 3W v1/v2 e do 3W Toolkit (Obrigatórios)
1. **[OPEN ACCESS] Vargas, R. E. V. et al. (2026).** *3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells.* **Nature — Scientific Data**, 2026.
   * **Link/DOI:** https://doi.org/10.1038/s41597-026-07225-z *(versão final publicada do preprint arXiv:2507.01048)*
   * **O que extrair:** Tabela oficial das 2.228 instâncias em 42 poços, definição exata das 27 variáveis e semântica das colunas `class` e `state`.
2. **Vargas, R. E. V., Munaro, C. J., Ciarelli, P. M. et al. (2019).** *A realistic and public dataset with rare undesirable real events in oil wells.* **Journal of Petroleum Science and Engineering**, 181, 106223.
   * **Link/DOI:** https://doi.org/10.1016/j.petrol.2019.106223
   * **O que extrair:** Descrição física detalhada dos eventos e justificativa das 3 fontes (`WELL`, `SIMULATED`, `DRAWN`).
3. **Vargas, R. E. V., & Lima, C. B. C. (2026).** *The 3W Project and Its Approach to Unlock Data-Driven Solutions for Oil Wells Monitoring.* **SPE LACPEC 2026**.
   * **Link/DOI:** https://doi.org/10.2118/231655-MS
   * **O que extrair:** Boas práticas recomendadas pela Petrobras para reprodutibilidade usando o `ThreeWToolkit` *(nota: o rascunho JOSS do toolkit já está incluído localmente em `external/petrobras-3w/paper/paper.md`)*.

### Bloco 2 — Motor de Detecção (ML Clássico, Features, Sim-to-Real e Métricas Temporais)
4. **Marins, M. A., Barros, B. D., Santos, I. H. F. et al. (2021).** *Fault detection and classification in oil wells and production/service lines using random forest.* **Journal of Petroleum Science and Engineering**, 197, 107879.
   * **Link/DOI:** https://doi.org/10.1016/j.petrol.2020.107879
   * **O que extrair:** **Nosso baseline #1 de ML.** Janelas deslizantes, extração de features estatísticas e avaliação na fase transiente.
5. **Soares, E., Pires, R. G., Silva, M., Colombo, D., Abrego, A., & Papa, J. (2026).** *Comparative Analysis of Classical Machine Learning and Deep Learning Models for Multi-Class Anomaly Detection in Petroleum Wells Using the 3W Dataset.* **SPE LACPEC 2026**.
   * **Link/DOI:** https://doi.org/10.2118/231671-MS
   * **O que extrair:** Justifica matematicamente por que ensembles baseados em árvores (`LightGBM`/`XGBoost`) competem ou superam Deep Learning com fração do custo computacional.
6. **Dias, T. L. B., Marins, M. A. et al. (2024).** *Development of Oilwell Fault Classifiers Using a Wavelet-Based Multivariable Approach in a Modular Architecture.* **SPE Journal**.
   * **Link/DOI:** https://doi.org/10.2118/221463-PA
   * **O que extrair:** Arquitetura modular multivariada com features *Wavelet* (`PyWavelets`, já incluído no `pyproject.toml`), ideal para separar **Golfada Severa (Classe 3)** de transientes monotônicos.
7. **Salles, R., Lima, J., Ogasawara, E. et al. (2024).** *SoftED: Metrics for soft evaluation of time series event detection.* **Computers & Industrial Engineering** *(também disponível em Open Access no arXiv:2304.00439)*.
   * **Link/DOI:** https://doi.org/10.1016/j.cie.2024.110728 | Preprint: https://arxiv.org/abs/2304.00439
   * **O que extrair:** Métricas modernas de detecção de eventos em séries temporais que premiam detecção próxima ao *onset* em vez de F1 ponto-a-ponto ingênuo.
8. **Xiong, K. et al. (2026).** *Retrospective assessment of deployment reliability of hydrate-plugging early warning under simulation-to-field shift.* **Reliability Engineering & System Safety**.
   * **Link/DOI:** https://doi.org/10.1016/j.ress.2026.114096
   * **O que extrair:** Essencial para **Hidrato (Classe 8)** e **BSW (Classe 1)**: como lidar com a diferença de distribuição (*domain shift*) entre instâncias `SIMULATED_*` e poços reais `WELL-*`.

### Bloco 3 — Explicabilidade (XAI) + Agentes de Linguagem (LLM) + RAG em Poços Offshore
9. **[OPEN ACCESS — LIVRO 2026] Lopes, L. G. O., Vieira, T. M. A., Junior, E. T. L., Lira, W. W. M., Aranha, P. E., & Vargas, R. E. V. (2026).** *Aprendizado de Mundo Aberto em Poços de Petróleo: Da detecção baseada em regras à explicabilidade por agentes de linguagem.* **Zenodo Open Book**.
   * **Link/DOI:** https://doi.org/10.5281/zenodo.22306796
   * **Artigo complementar (Open Access arXiv):** *An Explainable LLM Agent Layer for Open-World Anomaly Detection in Oil Wells* (2026) — https://arxiv.org/abs/2608.04041
   * **O que extrair:** **Leitura obrigatória #1 para a Camada 3!** Coautorado pelo próprio criador do 3W (Ricardo Vargas), conecta detecção de anomalias no 3W diretamente a uma **camada de Agente LLM explicável** e *Open-World Learning*.
10. **Pakhare, S., Hegde, S., Ramasamy, P., & Giri, A. (2025).** *RareDetect: A Deep Federated Learning Framework for Multi-task Learning with RAG-Enhanced Conversational Interface for Low-Frequency Event Detection in Oil Extraction Industry.* **IEEE CONECCT 2025**.
    * **Link/DOI:** https://doi.org/10.1109/CONECCT65861.2025.11306901
    * **O que extrair:** Arquitetura de referência unindo detector de eventos raros de petróleo a uma interface operacional assistida por **RAG**.
11. **Semwogerere, D., Sangesland, S., Vatn, J., Pavlov, A., & Colombo, D. (2026).** *Root cause analysis and well intervention risk prediction for typical failures in downhole safety valves using explainable AI.* **Journal of Loss Prevention in the Process Industries**.
    * **Link/DOI:** https://doi.org/10.1016/j.jlp.2026.106094
    * **O que extrair:** Análise de causa raiz com **XAI (SHAP)** focada especificamente em falhas de **DHSV (Classe 2)** — fundamenta tanto nosso motor TreeSHAP quanto o SOP da Classe 2!
12. **[OPEN ACCESS] Chen, Z., Zeng, Z., & Barros, A. (2026).** *Moving Generality from Model to Modeler: LLM Agents for PHM on a Deployment-Style Benchmark.* **arXiv:2611.25252**.
    * **Link/DOI:** https://arxiv.org/abs/2611.25252
    * **O que extrair:** Uso disciplinado de Agentes LLM em *Prognostics and Health Management* (PHM) sob restrições reais de deploy industrial.

---

## Parte 3 — Roteiro Sugerido de Estudo antes de Codar o Motor ML e o RAG

1. **Passo 1 (Domínio + Dados — ~3h):** Ler **Vargas et al. (2026, Nature Scientific Data)** + capítulos de EDA da dissertação **`master_degree_dissertation_antonio_azevedo.pdf`** (já na pasta!).
2. **Passo 2 (Física dos 4 Eventos do MVP — ~2h):** Consultar capítulos de fenômenos físicos em **`doctoral_thesis_ricardo_vargas.pdf`** e **`master_degree_dissertation_mayara_santos.pdf`** (ambos na pasta!) para refinar as regras físicas dos nossos SOPs em `knowledge_base/sops/`.
3. **Passo 3 (Motor ML + XAI — ~3h):** Ler **Marins et al. (2021)**, **Soares & Papa (2026)** e o TCC **`final_graduation_project_victor_benedito.pdf`** (já na pasta!).
4. **Passo 4 (Agente LLM + Sala de Controle — ~3h):** Baixar e ler o livro aberto **Lopes & Vargas (2026, Zenodo)** + o artigo **arXiv:2608.04041** + capítulos de IHM da tese **`doctoral_thesis_afranio_junior.pdf`** (já na pasta!).
