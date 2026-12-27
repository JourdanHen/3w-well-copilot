# 3W Well Copilot — Offshore Oil Well Anomaly Detection & Agentic RAG (`v1.0.0`)

[![CI — 3W Well Copilot](https://github.com/JourdanHen/3w-well-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/JourdanHen/3w-well-copilot/actions/workflows/ci.yml)

Sistema de engenharia ponta a ponta para **detecção precoce matemática de anomalias em séries temporais multivariadas (1 Hz)** combinada com um **Agente de IA + Hybrid RAG** para apoio à decisão operacional em salas de controle de poços de petróleo offshore, construído sobre o [**Petrobras 3W Dataset v2.0.0**](https://github.com/petrobras/3W) e o **3W Toolkit v3.4.1**.

---

## Por que este Projeto Existe?

Na operação de poços marítimos de petróleo, falhas de **Garantia de Escoamento (*Flow Assurance*)** e **Integridade de Poço (*Well Integrity*)** — como formação de hidrato, golfada severa (*severe slugging*), influxo abrupto de água (BSW) ou fechamento espúrio da válvula de segurança de subsuperfície (DHSV) — geram perdas severas de produção e intervenções com sondas offshore cujo custo supera **US$ 500.000/dia**.

Em vez de parar em um modelo isolado em Jupyter Notebook ou delegar séries numéricas brutas a um LLM (que sofre com latência e alucinação numérica), este projeto implementa uma arquitetura industrial híbrida:

1. **Rigor Matemático no Caminho Crítico (`1 Hz`):** Limpeza *valve-aware*, features estatísticas/wavelets em janelas deslizantes, **LightGBM / XGBoost**, explicabilidade exata via **TreeSHAP** e máquina de estados de alarme **ISA-18.2** (sem alucinar números).
2. **Raciocínio Agêntico Fundamentado sob Demanda:** Acionado *somente* em alarmes confirmados, o **Agente de IA** inspeciona a saúde dos sensores, lê os *drivers* físicos do SHAP e consulta Procedimentos Operacionais Padrão (**SOPs**) via **Hybrid RAG (BM25 + Semântico)**, entregando um plano de ação rastreável e com travas críticas de segurança.

---

## Arquitetura em 4 Camadas

| Camada | Módulo | Responsabilidade | Diferencial de Engenharia |
| :--- | :--- | :--- | :--- |
| **1. Simulador de Telemetria** | `src/well_copilot/replay/` | Lê arquivos `.parquet` reais/simulados do 3W v2.0.0 e emite janelas deslizantes causais (`1 Hz`). | Converte um benchmark estático em streaming realista de telemetria SCADA. |
| **2. Motor de Detecção & XAI** | `src/well_copilot/detection/` | Checagem *valve-aware* (18 sensores contínuos vs. 9 estados `ESTADO-*`), features temporais, `LightGBM`/`XGBoost`, `TreeSHAP` e Gate **ISA-18.2** (*k-de-n* + *Open-World*). | Mede **Lead Time de detecção precoce** no transiente (`classe + 100`), evita *alarm flooding* e previne falsos *frozen sensors* em válvulas. |
| **3. Copiloto Agêntico + RAG** | `src/well_copilot/agent/` | *Single Agent + Tool Calling* tipado (`Pydantic v2`) consultando `knowledge_base/sops/` com busca híbrida. | Zero tolerância a recomendações sem citação literal do SOP (`[SOP-08 §3.2]`). |
| **4. Sala de Controle (UI)** | `src/well_copilot/api/` + `frontend/` | Backend `FastAPI` (SSE/WebSocket) + Painel Web `React 19 + TypeScript + Vite + Tailwind v4` (tema claro editorial Petrobras). | Visualização em tempo real das curvas (`1 Hz`), faixa transiente (`+100`), marcador `ISA-18.2`, drivers `TreeSHAP` e drawer clicável de SOPs. |

---

## Resultados Quantitativos Auditados (`models/metrics_report.json`)

Avaliação estritamente *anti-leakage* (interseção zero de `(well_id, event_class)` entre `train`, `val` e `test`), combinando unificação termodinâmica `T-CKP`, roteamento nativo de `NaN` para sensores desligados e *sensor-dropout*:

| Modelo | Macro-F1 (Teste Misto) | Macro-F1 (100% Poços Reais Inéditos) | SoftED-F1 (Real) | Lead Time Médio antes do Regime Permanente | Latência Online (`Predict + TreeSHAP`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM` (Primário)** | **`0.9664`** | **`0.6293`** | **`0.7143`** | **`42.626,6 s`** | **`11,98 ms`** (`3,10 ms` só predição) |
| **`XGBoost`** | `0.9663` | **`0.6464`** | `0.7143` | `42.621,6 s` | `< 25 ms` |
| **`RandomForest` (Baseline)** | `0.9619` | `0.5542` | `0.6154` | `43.792,3 s` | `< 60 ms` |

---

## Escopo Evolutivo (MVP → Cobertura Total das 10 Classes do 3W v2.0.0)

Toda a configuração de eventos é declarativa via [`configs/events_registry.yaml`](configs/events_registry.yaml). Para expandir o sistema para novas classes de eventos indesejáveis no futuro, basta ativar `enabled: true` na classe desejada e incluir o respectivo SOP em [`knowledge_base/sops/`](knowledge_base/sops/):

| Código | Transiente | Evento Indesejável (3W v2.0.0) | Domínio | Escopo |
| :---: | :---: | :--- | :--- | :--- |
| **`0`** | — | Operação Normal (*Normal Operation*) | Base | **MVP (Fase 1)** |
| **`1`** | `101` | Aumento Súbito de BSW (*Abrupt Increase of BSW*) | Reservatório / Escoamento | **MVP (Fase 1)** |
| **`2`** | `102` | Fechamento Espúrio de DHSV (*Spurious Closure of DHSV*) | Integridade de Poço | **MVP (Fase 1)** |
| **`3`** | — | Golfada Severa (*Severe Slugging*) | Garantia de Escoamento | **MVP (Fase 1)** |
| **`8`** | `108` | Hidrato na Linha de Produção (*Hydrate in Production Line*) | Garantia de Escoamento | **MVP (Fase 1)** |
| **`4`** | — | Instabilidade de Escoamento (*Flow Instability*) | Garantia de Escoamento | Expansão (Fase 2) |
| **`6`** | `106` | Restrição Rápida no PCK (*Quick Restriction in PCK*) | Superfície / Escoamento | Expansão (Fase 2) |
| **`7`** | `107` | Incrustação no PCK (*Scaling in PCK*) | Garantia de Escoamento | Expansão (Fase 2) |
| **`9`** | `109` | Hidrato na Linha de Serviço (*Hydrate in Service Line*) | Gas Lift / Escoamento | Expansão (Fase 2) |
| **`5`** | `105` | Perda Rápida de Produtividade (*Rapid Productivity Loss*) | Reservatório / Elevação | Expansão (Fase 3) |

---

## Estrutura de Pastas do Projeto

```text
3w-well-copilot/
├── configs/
│   └── events_registry.yaml          # Catálogo extensível das 10 classes (0..9) e 27 variáveis
├── data/
│   ├── raw/3w_v2/                    # 3W Dataset v2.0.0 completo (2.228 arquivos .parquet, 1.85 GB — gitignored)
│   ├── processed/                    # Features e janelas processadas (gitignored)
│   └── samples/                      # Amostras leves (.parquet) das classes do MVP para testes/CI
├── docs/
│   ├── PROJECT_ROADMAP.md            # Roteiro vivo (M0..M6), critérios de validação e entregável final
│   ├── project_definition.md         # Arquitetura detalhada, decisões de engenharia e roadmap
│   ├── literature_guide.md           # Guia curado de estudo (Artigos, Teses, Dissertações e TCCs)
│   └── references/
│       ├── 3w_official/              # Documentação oficial Petrobras 3W + LISTS_OF_CITATIONS.md (+230 obras)
│       ├── academic_md/              # 24 sínteses técnicas estruturadas em .md (prontas para IA/estudo)
│       └── academic_pdfs/            # 24 PDFs completos locais (gitignored) + papers externos
├── external/
│   └── petrobras-3w/                 # Repositório upstream petrobras/3W (ThreeWToolkit v3.4.1 — gitignored)
├── knowledge_base/
│   └── sops/                         # Procedimentos Operacionais Padrão estruturados para Hybrid RAG
├── models/                           # Modelos treinados e relatórios JSON de métricas
├── notebooks/                        # EDA, validação de split anti-leakage, benchmarks ML/SHAP e evals RAG
├── scripts/
│   └── setup_3w_resources.ps1        # Download/organização automática do dataset 3W, toolkit e PDFs
├── src/well_copilot/
│   ├── registry.py                   # Loader tipado do catálogo extensível de classes e sensores
│   ├── schemas.py                    # Contratos Pydantic v2 entre Detector, Agente RAG e UI
│   ├── replay/                       # Camada 1: Simulador de telemetria 1 Hz
│   ├── detection/                    # Camada 2: Limpeza valve-aware, features, LightGBM + SHAP + Gate ISA-18.2
│   ├── agent/                        # Camada 3: Agente de diagnóstico + Hybrid RAG
│   └── api/                          # Camada 4 (Backend): FastAPI streaming
├── frontend/                         # Camada 4 (UI): Painel de Sala de Controle (React + TS + Vite + Tailwind)
└── tests/                            # Testes unitários e de contrato
```

---

## Quickstart (Configuração do Ambiente)

### 1. Baixar a Base 3W v2.0.0, Toolkit Oficial e Acervo Acadêmico
Em uma nova máquina (no PowerShell, na raiz do repositório):

```powershell
.\scripts\setup_3w_resources.ps1
```

### 2. Criar Ambiente Python 3.12 (recomendado via `uv`)

```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[agent,viz,dev]"
uv pip install -e .\external\petrobras-3w
```

### 3. Treinar Detectores, Executar Testes e Subir a Sala de Controle

```powershell
# Rodar suíte completa de testes e lint (24 testes M0..M6)
ruff check src tests scripts
pytest tests -v

# Compilar a Sala de Controle React e iniciar servidor único em http://127.0.0.1:8000
npm --prefix frontend install
npm --prefix frontend run build
.\.venv\Scripts\uvicorn.exe well_copilot.api.app:app --port 8000
```

> Para expandir o escopo às demais classes (`4, 5, 6, 7, 9`) sem alterar código, siga o passo a passo em [`docs/EXPANSION_GUIDE.md`](docs/EXPANSION_GUIDE.md).

---

## Principais Referências Científicas

* **Vargas, R. E. V. et al. (2026).** *3W Dataset 2.0.0: a realistic and public dataset with rare undesirable real events in oil wells.* **Nature — Scientific Data**. [doi:10.1038/s41597-026-07225-z](https://doi.org/10.1038/s41597-026-07225-z)
* **Vargas, R. E. V. et al. (2019).** *A realistic and public dataset with rare undesirable real events in oil wells.* **Journal of Petroleum Science and Engineering**, 181, 106223. [doi:10.1016/j.petrol.2019.106223](https://doi.org/10.1016/j.petrol.2019.106223)
* **Marins, M. A. et al. (2021).** *Fault detection and classification in oil wells and production/service lines using random forest.* **Journal of Petroleum Science and Engineering**, 197, 107879. [doi:10.1016/j.petrol.2020.107879](https://doi.org/10.1016/j.petrol.2020.107879)
* **Lopes, L. G. O., Vargas, R. E. V. et al. (2026).** *Aprendizado de Mundo Aberto em Poços de Petróleo: Da detecção baseada em regras à explicabilidade por agentes de linguagem.* [doi:10.5281/zenodo.22306796](https://doi.org/10.5281/zenodo.22306796)
* Veja o roteiro de progresso e definição do entregável final em [`docs/PROJECT_ROADMAP.md`](docs/PROJECT_ROADMAP.md).
* Veja o guia completo de estudo em [`docs/literature_guide.md`](docs/literature_guide.md) e as **24 sínteses acadêmicas em Markdown** em [`docs/references/academic_md/`](docs/references/academic_md/README.md).

---

## Licenças e Créditos

* Código deste projeto: **MIT License**.
* **3W Dataset v2.0.0** (Petrobras): **CC BY 4.0** | **3W Toolkit** (Petrobras / UFRJ): **Apache 2.0** — consulte [`docs/references/3w_official/CITATION.md`](docs/references/3w_official/CITATION.md).
