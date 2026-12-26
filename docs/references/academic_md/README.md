# Acervo Acadêmico em Markdown (`docs/references/academic_md/`)

Esta pasta contém as **24 sínteses técnicas estruturadas em Markdown (`.md`)** geradas a partir de todos os PDFs acadêmicos oficiais mantidos no repositório `petrobras/3W` (**8 Teses de Doutorado**, **9 Dissertações de Mestrado**, **6 TCCs** e **1 Monografia de Especialização**).

## Por que este formato existe?

Os PDFs originais somam **~140 MB** e ficam fora do GitHub (em `docs/references/academic_pdfs/theses_and_tccs/`, ignorados pelo `.gitignore`). Já estes arquivos `.md` são leves, versionados no repositório e estruturados com **frontmatter YAML padronizado** para que **humanos e agentes de IA** (Antigravity, Cursor, Copilot, Claude) consigam pesquisar, comparar métricas, checar assinaturas físicas e validar decisões de arquitetura sem precisar reabrir PDFs gigantes.

---

## Índice dos 24 Trabalhos por Prioridade e Camada

### A. Teses de Doutorado (8)

| Arquivo `.md` | Autor (Ano — Inst.) | Foco Principal / Camadas |
| :--- | :--- | :--- |
| [`doctoral_thesis_ricardo_vargas.md`](doctoral_thesis_ricardo_vargas.md) | **R. E. V. Vargas (2019 — UFES)** | Tese fundadora do 3W; física dos eventos, sensores e benchmarks (`replay`, `detection`, `agent_rag`) |
| [`doctoral_thesis_afranio_junior.md`](doctoral_thesis_afranio_junior.md) | **A. J. M. Junior (2023 — COPPE/UFRJ)** | Integração humano-máquina em monitoramento industrial (`agent_rag`, `ui`) |
| [`doctoral_thesis_pedro_aranha.md`](doctoral_thesis_pedro_aranha.md) | **P. E. Aranha (2025 — USP)** | Integridade de poços offshore e DHSV (`detection`, `agent_rag`) |
| [`doctoral_thesis_lucas_lopes.md`](doctoral_thesis_lucas_lopes.md) | **L. G. O. Lopes (2025 — UFAL)** | *Open-World Learning* no 3W para novas classes (`detection`, expansão futura) |
| [`doctoral_thesis_andre_machado.md`](doctoral_thesis_andre_machado.md) | **A. P. F. Machado (2024 — UFES)** | Agrupamento dinâmico e classificadores *one-class* (`detection`) |
| [`doctoral_thesis_evren_turan.md`](doctoral_thesis_evren_turan.md) | **E. M. Turan (2024 — NTNU)** | Otimização e ML em Process Systems Engineering (`detection`) |
| [`doctoral_thesis_ilan_figueiredo.md`](doctoral_thesis_ilan_figueiredo.md) | **I. S. Figueirêdo (2023 — SENAI CIMATEC)** | Autoaprendizagem profunda e PdM offshore com poucos rótulos (`detection`) |
| [`doctoral_thesis_yan_li.md`](doctoral_thesis_yan_li.md) | **Y. Li (2023 — UMass Lowell)** | Monitoramento de iminência de eventos críticos em streams (`replay`, `detection`) |

### B. Dissertações de Mestrado (9)

| Arquivo `.md` | Autor (Ano — Inst.) | Foco Principal / Camadas |
| :--- | :--- | :--- |
| [`master_degree_dissertation_antonio_azevedo.md`](master_degree_dissertation_antonio_azevedo.md) | **A. A. M. Azevêdo (2024 — COPPE/UFRJ)** | Análise exploratória (EDA) do 3W, `NaN`, *frozen sensors* e pré-processamento (`replay`, `detection`) |
| [`master_degree_dissertation_mayara_santos.md`](master_degree_dissertation_mayara_santos.md) | **M. J. R. Santos (2020 — UFF)** | Garantia de Escoamento: Hidratos, Golfada Severa e BSW (`detection`, `agent_rag`) |
| [`master_degree_dissertation_wander_junior.md`](master_degree_dissertation_wander_junior.md) | **W. F. Junior (2022 — IFES)** | Comparativo de classificadores supervisionados e *one-class* (`detection`) |
| [`master_degree_dissertation_bruno_carvalho.md`](master_degree_dissertation_bruno_carvalho.md) | **B. G. Carvalho (2021 — UFES)** | Seleção de features e hiperparâmetros para instabilidade/golfada (`detection`) |
| [`master_degree_dissertation_luiz_muller.md`](master_degree_dissertation_luiz_muller.md) | **L. Müller (2021 — USP)** | Confiabilidade e integridade de poços em produção (`agent_rag`) |
| [`master_degree_dissertation_luciana_vignoli.md`](master_degree_dissertation_luciana_vignoli.md) | **L. E. G. Vignoli (2021 — CEFET/RJ)** | Comparativo de detecção de eventos e *change-point* (`detection`) |
| [`master_degree_dissertation_chrisander_bronstad.md`](master_degree_dissertation_chrisander_bronstad.md) | **C. Brønstad (2020 — USN)** | Pipeline *data-driven* de eventos submarinos (`detection`) |
| [`master_degree_dissertation_rodrigo_nascimento.md`](master_degree_dissertation_rodrigo_nascimento.md) | **R. S. F. Nascimento (2021 — UFLA)** | Reconhecimento de padrões e autoencoders em poços *gas lift* (`detection`) |
| [`master_degree_dissertation_igor_oliveira.md`](master_degree_dissertation_igor_oliveira.md) | **I. M. N. Oliveira (2020 — UFAL)** | Inferência e previsão para integridade de revestimentos (`detection`) |

### C. TCCs e Monografias (7)

| Arquivo `.md` | Autor (Ano — Inst.) | Foco Principal / Camadas |
| :--- | :--- | :--- |
| [`final_graduation_project_gabriel_rabelo.md`](final_graduation_project_gabriel_rabelo.md) | **G. R. Oliveira (2026 — UnB)** | Modelagem integrada de dados de garantia de escoamento (`detection`, `agent_rag`) |
| [`final_graduation_project_victor_benedito.md`](final_graduation_project_victor_benedito.md) | **V. Benedito (2025 — UEM)** | Sistema *Ensemble* supervisionado para 7 falhas do 3W (`detection`) |
| [`final_graduation_project_luiz_albino_thiago_fernandes.md`](final_graduation_project_luiz_albino_thiago_fernandes.md) | **L. H. S. Albino & T. F. Fernandes (2023 — UNICAMP)** | Algoritmos de falhas em sistemas de elevação (`detection`) |
| [`final_graduation_project_arthur_alves.md`](final_graduation_project_arthur_alves.md) | **A. V. S. Alves (2023 — UnB)** | Sensores virtuais com ML para poços offshore (`detection`) |
| [`final_graduation_project_martim_proenca.md`](final_graduation_project_martim_proenca.md) | **M. G. Proença (2022 — UFPR)** | Modelos de ML para detecção de anomalias no 3W (`detection`) |
| [`final_graduation_project_renato_rosa.md`](final_graduation_project_renato_rosa.md) | **R. L. Rosa (2020 — UFF)** | Classificação de eventos indesejáveis offshore (`detection`) |
| [`specialization_monograph_gustavo_momm.md`](specialization_monograph_gustavo_momm.md) | **G. G. Momm (2022 — USP)** | Detecção de anomalias em sensores submarinos (`detection`) |

---

## Como Agentes de IA Devem Consultar esta Pasta

1. Use o **frontmatter YAML** (`classes_3w_covered`, `variables_3w_used`, `models_evaluated`, `relevant_project_layers`) para filtrar rapidamente quais notas ler antes de codificar uma camada.
2. Consulte a seção **`## 6. Limitações, Armadilhas e Lições Diretas para o 3W Well Copilot`** de cada nota para evitar *data leakage*, falsos positivos em válvulas e erros de *Sim-to-Real*.
3. Use a seção **`## 7. Mapa Estrutural do PDF Original`** caso precise abrir uma figura ou tabela específica do PDF local.
