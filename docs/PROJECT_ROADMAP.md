# Roteiro e Acompanhamento do Projeto — 3W Well Copilot (`M0` → `M6`)

> Documento vivo de acompanhamento técnico, validação de etapas (*Exit Gates*) e definição final do entregável (**Definition of Done**) do projeto **3W Well Copilot**.
>
> **Regra de manutenção:** Ao concluir um marco, marque os checkboxes `[x]`, atualize o status na tabela de **Onde Estamos Agora** e registre uma linha no **Diário de Progresso**.

---

## Onde Estamos Agora

- **Posição Atual:** **`M6 Concluído — Projeto v1.0.0 (MVP Escalável Completo)`** (Todas as 4 camadas implementadas, auditadas e publicadas: CI `.github/workflows/ci.yml`, `README.md` consolidado com benchmarks reais, `docs/EXPANSION_GUIDE.md` + teste automatizado de expansão *plug-and-play* para as 10 classes `0..9`, Sala de Controle `FastAPI + React 19` em tema claro Petrobras e **`24 passed`** em `pytest` + `ruff` limpo)
- **Próxima Etapa Opcional (Evolução `v2.0.0`):** Ativar Fases 2 e 3 (`enabled: true` para classes `4, 5, 6, 7, 9`) conforme [`docs/EXPANSION_GUIDE.md`](EXPANSION_GUIDE.md)
- **Repositório Oficial:** [github.com/JourdanHen/3w-well-copilot](https://github.com/JourdanHen/3w-well-copilot)

| Marco | Etapa | Status | Progresso | Entregável-Chave |
| :---: | :--- | :---: | :---: | :--- |
| **`M0`** | Fundação, Base 3W v2.0.0, Docs `.md` e GitHub | ✅ Concluído | `100%` | Estrutura extensível, `events_registry.yaml`, 5 SOPs, 24 `.md` acadêmicos, repo `main` |
| **`M1`** | Ambiente Python (`uv`), EDA, Split e Replay `1 Hz` | ✅ Concluído | `100%` | `.venv` Python 3.12, `loader.py`, `splitter.py`, `stream.py`, `01_eda_3w_v2.ipynb` + 7 testes |
| **`M2`** | Limpeza *Valve-Aware*, Features e `LightGBM` + `TreeSHAP` | ✅ Concluído | `100%` | `health.py`, `features.py`, `classifier.py`, `explainer.py`, `metrics_report.json`, notebooks `02`–`03` |
| **`M3`** | Gate de Alarme `ISA-18.2` & Guarda *Open-World* | ✅ Concluído | `100%` | `alarm_gate.py` (*k-de-n*, histerese, *cooldown*, entropia, `DetectionPipeline`) + 5 testes |
| **`M4`** | Hybrid RAG (`BM25 + Dense`) e Agente de Diagnóstico | ✅ Concluído | `100%` | `rag.py`, `tools.py`, `copilot.py`, `golden_scenarios.json`, `04_rag_and_agent_eval.ipynb` + 4 testes |
| **`M5`** | API Streaming (`FastAPI`) e UI Sala de Controle (`React`) | ✅ Concluído | `100%` | `api/app.py` (REST/SSE/WS) + `frontend/` React 19/TS/Vite/Tailwind v4 + 2 testes |
| **`M6`** | Hardening, CI, Documentação Final e Expansão (`4, 5, 6, 7, 9`) | ✅ Concluído | `100%` | `.github/workflows/ci.yml`, `EXPANSION_GUIDE.md`, `test_plug_and_play_expansion.py`, `README.md` `v1.0.0` |

---

## 1. Definição Final do Entregável do Projeto (*Definition of Done*)

O **3W Well Copilot** será considerado concluído (versão `v1.0.0` do MVP escalável) quando os **5 pilares abaixo** estiverem integrados, testados automaticamente e demonstráveis ponta a ponta a partir de um único clone do repositório:

1. **Simulador de Telemetria Reprodutível (`Camada 1` — `src/well_copilot/replay/`):**
   - Streaming **estritamente causal** a `1 Hz` (com multiplicador configurável `1x..60x`, *pause/resume* e *seek*) sobre arquivos `.parquet` reais/simulados do 3W Dataset v2.0.0.
   - Emissão contínua de janelas deslizantes (`180 s`, passo `15 s`) garantindo **zero *look-ahead*** (nenhum dado futuro vaza para a janela atual).
2. **Motor Matemático Auditado + XAI (`Camada 2A` — `src/well_copilot/detection/`):**
   - Limpeza *valve-aware* (separando as **18 variáveis físicas contínuas** dos **9 estados discretos `ESTADO-*`** — zero falso-positivo de *frozen sensor* em válvulas).
   - Extração de atributos estatísticos, derivadas temporais ($\Delta/\Delta t$) e coeficientes *wavelet* sobre a janela deslizante.
   - Classificador `LightGBM` benchmarked lado a lado contra `Random Forest` (baseline Marins et al.) e `XGBoost`, usando *split anti-leakage* agrupado por poço/instância e estratégia *Sim-to-Real* (crítica para a Classe `1` — BSW).
   - Explicabilidade local exata via **TreeSHAP** retornando os *top-5* sensores/atributos que sustentaram a predição + $\Delta$ físico na janela.
   - Relatório versionável `models/metrics_report.json` reportando `Macro-F1` (em teste 100% Real `WELL-*` e Misto), matriz de confusão, **Lead Time de detecção precoce** na fase transiente (`classe + 100`), métricas suaves **SoftED** e latência média `< 15 ms/janela`.
3. **Gate de Alarme `ISA-18.2` & Guarda *Open-World* (`Camada 2B`):**
   - Máquina de estados com confirmação *k-de-n* (`3` em `5` janelas consecutivas), histerese e *cooldown* (`60 s`), eliminando *alarm chattering* e chamadas redundantes ao LLM.
   - Guarda de entropia probabilística sinalizando **`Anomalia Não Catalogada (Open-World)`** sempre que o poço desviar da Classe `0` sem classe conhecida dominante (proteção essencial enquanto o escopo está no MVP `0, 1, 2, 3, 8`).
4. **Copiloto Agêntico + Hybrid RAG Zero-Alucinação (`Camada 3` — `src/well_copilot/agent/`):**
   - Índice híbrido (**`BM25` + busca vetorial densa**) sobre `knowledge_base/sops/` com *chunking* estruturado por seção e metadados (`event_class`, `primary_tags`).
   - *Single Agent + Tool Calling* tipado (`Pydantic v2`) retornando `CopilotDiagnosis` com **`100%` de citações verificáveis** (`[SOP-0X §Y.Z]`), travas de segurança obrigatórias (DHSV $\Delta P$ em `SOP-02 §3.2` e efeito projétil em hidrato em `SOP-08 §3.2`) e **modo *fallback* determinístico offline** quando não houver chave de API.
5. **Aplicação Web de Sala de Controle & Pacote de Portfólio (`Camada 4` — `src/well_copilot/api/` + `frontend/`):**
   - Backend `FastAPI` (SSE/WebSocket) + Frontend `React + TypeScript + Vite + Tailwind CSS` (paleta operacional limpa pessoal, sem cores corporativas de terceiros).
   - Visualização sincronizada das curvas a `1 Hz`, faixa de transição transiente vs. detecção confirmada, status de integridade dos sensores, barras `TreeSHAP` e card estruturado do Copiloto com citações dos SOPs.
   - Suíte `pytest` + `ruff` passando verde em CI e GIF/vídeo curto de demonstração no `README.md`.

---

## 2. Roteiro Passo a Passo (`M0` → `M6`) e Critérios de Validação

### `M0` — Fundação, Arquitetura Extensível, Base 3W v2.0.0 e Acervo em `.md` ✅ Concluído

- [x] Definir arquitetura em 4 camadas + Gate `ISA-18.2` + `TreeSHAP` + *Open-World Guard* em [`docs/project_definition.md`](project_definition.md).
- [x] Criar catálogo declarativo extensível [`configs/events_registry.yaml`](../configs/events_registry.yaml) com todas as 10 classes (`0..9` + transientes `+100`) e loader tipado [`src/well_copilot/registry.py`](../src/well_copilot/registry.py).
- [x] Definir contratos `Pydantic v2` entre camadas em [`src/well_copilot/schemas.py`](../src/well_copilot/schemas.py).
- [x] Baixar e organizar localmente o **3W Dataset v2.0.0** (`2.228` arquivos `.parquet`, `1,85 GB`) em `data/raw/3w_v2/`, o **3W Toolkit v3.4.1** em `external/petrobras-3w/` e 5 amostras leves em `data/samples/`.
- [x] Criar script reprodutível [`scripts/setup_3w_resources.ps1`](../scripts/setup_3w_resources.ps1) e `.gitignore` seguro (zero binários pesados ou PDFs no GitHub).
- [x] Criar SOPs iniciais do RAG (`SOP-00`, `SOP-01`, `SOP-02`, `SOP-03`, `SOP-08`) + `_TEMPLATE-SOP-Nova-Classe.md` em `knowledge_base/sops/`.
- [x] Baixar os **24 PDFs acadêmicos oficiais** (8 Teses, 9 Dissertações, 6 TCCs, 1 Monografia) e convertê-los em **24 arquivos `.md` estruturados** via subagentes em [`docs/references/academic_md/`](references/academic_md/README.md).
- [x] Criar este roteiro vivo ([`docs/PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md)).
- [x] Configurar remoto e subir o commit inicial para `https://github.com/JourdanHen/3w-well-copilot.git`.

**Como validar `M0`:**
- `Get-ChildItem docs/references/academic_md/*.md` lista 25 arquivos (`README.md` + 24 sínteses estruturadas).
- `git status` limpo em `main` rastreando `origin/main` sem `.pdf`, sem `data/raw/3w_v2/` e sem `external/petrobras-3w/`.

---

### `M1` — Ambiente Python 3.12 (`uv`), EDA Dirigida, Split *Anti-Leakage* e Replay `1 Hz` (Camada 1) ✅ Concluído

- [x] Provisionar ambiente virtual Python `3.12` com `uv` (`uv venv --python 3.12 .venv` + instalação editável `.[viz,dev]` + `threewtoolkit==3.4.1`).
- [x] Rodar `pytest tests/test_registry.py` verde pela primeira vez.
- [x] Criar e executar [`notebooks/01_eda_3w_v2.ipynb`](../notebooks/01_eda_3w_v2.ipynb) validando taxa de `NaN`, sensores contínuos vs. `ESTADO-*`, distribuição de poços reais por classe e presença de transientes (`101, 102, 108`) nas classes do MVP.
- [x] Implementar [`src/well_copilot/replay/loader.py`](../src/well_copilot/replay/loader.py) (leitura de metadados sem colisão de `SIMULATED_00001.parquet` entre classes, origem `real`/`simulated`/`drawn`, separação de `state` fora das 27 features e normalização de rótulos).
- [x] Implementar [`src/well_copilot/replay/splitter.py`](../src/well_copilot/replay/splitter.py) (*split* estrito por arquivo e por par `(well_id, event_class)` + propriedades *Sim-to-Real*).
- [x] Implementar [`src/well_copilot/replay/stream.py`](../src/well_copilot/replay/stream.py) (gerador síncrono e assíncrono causal de janelas deslizantes `180 s` / passo `15 s` com controle de velocidade e `pause_event`).
- [x] Criar e validar [`tests/test_replay_and_split.py`](../tests/test_replay_and_split.py) (`7 passed`, `ruff check` limpo).

**Critério de Validação (*Exit Gate* `M1`):**
- `pytest tests/test_replay_and_split.py` passa provando **interseção zero** de arquivos e de pares `(well_id, event_class)` entre `train`, `val` e `test` tanto no MVP (`961` arquivos) quanto nas 10 classes completas (`2.228` arquivos), com todas as classes representadas por poços reais inéditos no conjunto de teste.
- *Smoke test* do `stream.py` percorre as 5 amostras de `data/samples/` (`0, 1, 2, 3, 8`) emitindo timestamps estritamente crescentes e zero *look-ahead*.

**Próxima etapa após `M1`:** `M2`.

---

### `M2` — Limpeza *Valve-Aware*, Extração de Features e `LightGBM` + `TreeSHAP` (Camada 2A) ✅ Concluído

- [x] Implementar [`src/well_copilot/detection/health.py`](../src/well_copilot/detection/health.py) (checagem *valve-aware*: variância zero em `60 s` e `% NaN > 30%` apenas nos 18 canais contínuos; nunca acusar *frozen sensor* nas 9 válvulas `ESTADO-*`).
- [x] Implementar [`src/well_copilot/detection/features.py`](../src/well_copilot/detection/features.py) (131 atributos causais multiescala: desvios relativos à âncora, derivadas, gradientes físicos `DP-WELLBORE` e `DP-FLOWLINE`, unificação termodinâmica `T-CKP`, energia *wavelet* `db2` e roteamento nativo de `NaN` para canais mortos/ausentes).
- [x] Implementar [`src/well_copilot/detection/classifier.py`](../src/well_copilot/detection/classifier.py) (interface unificada para `RandomForest`, `LightGBM` e `XGBoost` parametrizada por `events_registry.yaml` + avaliação temporal `Lead Time` e `SoftED`).
- [x] Implementar [`src/well_copilot/detection/explainer.py`](../src/well_copilot/detection/explainer.py) (extração `TreeSHAP` nativa via LightGBM C++ `pred_contrib=True` retornando *top-5* `FeatureContribution` + valor atual e $\Delta$ físico na janela).
- [x] Criar [`scripts/train_detector.py`](../scripts/train_detector.py) e executar [`notebooks/02_feature_engineering_and_split.ipynb`](../notebooks/02_feature_engineering_and_split.ipynb) + [`notebooks/03_ml_benchmark_and_shap.ipynb`](../notebooks/03_ml_benchmark_and_shap.ipynb).
- [x] Salvar artefatos em `models/` e relatório comparativo [`models/metrics_report.json`](../models/metrics_report.json).

**Critério de Validação (*Exit Gate* `M2`):**
- Testes unitários comprovam **zero falso *frozen sensor*** em instâncias com `ESTADO-DHSV = 1.0` constante.
- `models/metrics_report.json` reporta separadamente teste **100% Real (`WELL-*`)** e **Misto**, incluindo `Macro-F1`, **Lead Time** no período transiente (`101, 102, 108`), métricas **SoftED** e latência `< 15 ms/janela`.
- Inspeção `TreeSHAP` confirma coerência física nos 4 eventos (ex.: `ESTADO-DHSV`/`P-PDG`/`P-TPT` dominando Classe `2`; divergência `P-TPT` vs `P-MON-CKP` e `T-*` dominando Classe `8`).

**Próxima etapa após `M2`:** `M3`.

---

### `M3` — Máquina de Estados de Alarme `ISA-18.2` & Guarda *Open-World* (Camada 2B) ✅ Concluído

- [x] Implementar [`src/well_copilot/detection/alarm_gate.py`](../src/well_copilot/detection/alarm_gate.py) (confirmação *k-de-n* `[3, 5]`, limiar `min_confidence: 0.70`, histerese de retorno ao normal, `cooldown_seconds: 60` e entropia máxima `open_world_max_entropy: 1.35`).
- [x] Integrar saída de `classifier.py` + `health.py` + `explainer.py` + `alarm_gate.py` via `DetectionPipeline` emitindo o contrato `DetectionResult` completo.
- [x] Criar e validar [`tests/test_alarm_gate.py`](../tests/test_alarm_gate.py) (`5 passed`; `17 passed` na suíte total `M0..M3`).

**Critério de Validação (*Exit Gate* `M3`):**
- Ruído/oscilação isolada (`0 -> 8 -> 0`) **não** confirma alarme nem dispara o Agente.
- Anomalia sustentada (`3` de `5` janelas) confirma **exatamente 1 disparo** dentro da janela de *cooldown*.
- Injeção de série de classe fora do MVP (ex.: Classe `4` ou `6` de `data/raw/3w_v2/`) com alta entropia probabilística aciona `is_open_world_unknown = True`.

**Próxima etapa após `M3`:** `M4`.

---

### `M4` — Hybrid RAG (`BM25 + Dense`) sobre SOPs e Agente de Diagnóstico (Camada 3) ✅ Concluído

- [x] Implementar [`src/well_copilot/agent/rag.py`](../src/well_copilot/agent/rag.py) (*chunking structure-aware* preservando `doc_id` e seções `§X.Y`, *Contextual Retrieval* e fusão `RRF` entre `BM25` exato para tags SCADA e representação vetorial densa + filtro de metadados por `event_class`).
- [x] Implementar [`src/well_copilot/agent/tools.py`](../src/well_copilot/agent/tools.py) (`inspect_sensor_health`, `explain_shap_signature`, `retrieve_operational_sop`, `emit_diagnostic_report` e `verify_diagnosis_compliance`).
- [x] Implementar [`src/well_copilot/agent/copilot.py`](../src/well_copilot/agent/copilot.py) (*Single Agent + Tool Calling* com suporte `Gemini`/`OpenAI`, validação estrita `CopilotDiagnosis`, *compliance guard* que bloqueia ações sem `SOPCitation` ou seções inexistentes e *fallback* determinístico offline sem chave de API).
- [x] Criar e validar [`evals/golden_scenarios.json`](../evals/golden_scenarios.json), [`notebooks/04_rag_and_agent_eval.ipynb`](../notebooks/04_rag_and_agent_eval.ipynb) e [`tests/test_agent_rag.py`](../tests/test_agent_rag.py) (`4 passed`; `21 passed` na suíte total `M0..M4`).

**Critério de Validação (*Exit Gate* `M4`):**
- `100%` dos cenários do *golden set* passam na validação `Pydantic v2` (`CopilotDiagnosis`).
- `100%` das citações `SOPCitation` correspondem a seções reais existentes em `knowledge_base/sops/`.
- Alertas críticos de segurança obrigatórios aparecem sempre na Classe `2` (`SOP-02 §3.2` — equalizar $\Delta P$ antes de reabrir DHSV) e Classe `8` (`SOP-08 §3.2` — risco de projétil em despressurização unilateral).
- Modo offline (sem `GEMINI_API_KEY` / `OPENAI_API_KEY`) entrega laudo coerente e citado sem quebrar a execução.

**Próxima etapa após `M4`:** `M5`.

---

### `M5` — API Streaming (`FastAPI`) e Painel de Sala de Controle (`React + Vite + Tailwind`) (Camada 4) ✅ Concluído

- [x] Implementar [`src/well_copilot/api/app.py`](../src/well_copilot/api/app.py) (endpoints `/api/health`, `/api/metrics`, `/api/scenarios`, `/api/sops/{doc_id}`, `/api/diagnose`, stream SSE `/api/stream` com *smart seek* pré-evento e WebSocket `/api/ws/replay`, além de servir `frontend/dist` em porta única) + [`tests/test_api_m5.py`](../tests/test_api_m5.py) (`2 passed`; `23 passed` totais).
- [x] Construir [`frontend/`](../frontend/README.md) (`React 19 + TypeScript + Vite + Tailwind CSS v4`, tema claro editorial elegante com paleta Petrobras `#008542` / `#FDC82F` / `#006298`):
  - Seletor de poço/cenário (5 classes do MVP + cenário real Classe `6` para demo *Open-World*).
  - Controles de playback (`Play/Pause`, `1x / 10x / 60x`, *Pré-evento*, *Reset* e *Consultar Copiloto*).
  - 3 gráficos multivariados SVG sincronizados (`P-PDG`/`P-TPT`/`P-MON-CKP`, `T-TPT`/`T-CKP`, `ESTADO-DHSV`/`ABER-CKP`) com faixa sombreada de período transiente (`+100`) e linha vertical de confirmação `ISA-18.2`.
  - Indicadores *valve-aware* de saúde de sensores (`SOP-00`).
  - Painel de barras `TreeSHAP` (top-5 drivers físicos).
  - Card estruturado do Copiloto com badge de severidade, travas críticas de segurança destacadas e citações clicáveis abrindo o drawer `SopDrawer` na cláusula exata.

**Critério de Validação (*Exit Gate* `M5`):**
- Execução ponta a ponta ao vivo no navegador validando os 5 cenários do MVP (`0, 1, 2, 3, 8`): curva em tempo real → transiente → confirmação `ISA-18.2` → explicação `TreeSHAP` → card RAG com SOP citado.

**Próxima etapa após `M5`:** `M6`.

---

### `M6` — Hardening, CI, Documentação Final e Expansão Plug-and-Play (Classes `4, 5, 6, 7, 9`) ✅ Concluído

- [x] Criar [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) executando `ruff check` + `pytest` sobre `data/samples/` (sem depender do download de `1,85 GB`) + build `TypeScript + Vite` do frontend.
- [x] Consolidar [`README.md`](../README.md) com tabela de métricas auditadas (`models/metrics_report.json`), quickstart completo da Sala de Controle e badge de CI *(captura de print/GIF dispensada pelo usuário)*.
- [x] Documentar guia prático de ativação das classes restantes em [`docs/EXPANSION_GUIDE.md`](EXPANSION_GUIDE.md) e validar via teste automatizado [`tests/test_plug_and_play_expansion.py`](../tests/test_plug_and_play_expansion.py):
  - **Fase 2 (*Flow Assurance*):** `+ 4` (Instabilidade), `+ 6` (Restrição Rápida no PCK), `+ 7` (Incrustação no PCK), `+ 9` (Hidrato na Linha de Serviço).
  - **Fase 3 (Cobertura Total 3W):** `+ 5` (Perda Rápida de Produtividade) + calibração de `open_world_max_entropy`.
- [x] Publicar versão consolidada `v1.0.0` (MVP escalável `M0..M6`, `24 passed` em `pytest` + `ruff` limpo) no GitHub (`JourdanHen/3w-well-copilot`).

---

## 3. Diário de Progresso (*Changelog Interno de Marcos*)

| Data | Marco | Resumo do Avanço |
| :---: | :---: | :--- |
| `2026-12-27` | **`M6`** | Entrega `v1.0.0` concluída (`24 passed`, `ruff` limpo, CI pronto): criados `.github/workflows/ci.yml` (Python 3.12 `ruff` + `pytest` sobre `data/samples/` + Node 22 `tsc && vite build`), `docs/EXPANSION_GUIDE.md` e `tests/test_plug_and_play_expansion.py` (provando ativação *plug-and-play* das 10 classes `0..9` + novo SOP sem alterar código), `README.md` atualizado com benchmarks finais e publicação em `JourdanHen/3w-well-copilot`. |
| `2026-12-27` | **`M5`** | Camada 4 concluída e validada (`23 passed`, `ruff` limpo, `tsc && vite build` em `2,79 s` / `77,8 KB` gzip): implementados `src/well_copilot/api/app.py` (`FastAPI` REST + SSE `/api/stream` com *smart seek* pré-evento + WebSocket `/api/ws/replay` + montagem automática de `frontend/dist`) e `frontend/` (`React 19 + TypeScript + Vite + Tailwind CSS v4`, paleta marítima escura pessoal, 3 gráficos SVG sincronizados com faixa transiente `+100` e marcador `ISA-18.2`, barras `TreeSHAP`, painel *valve-aware* e card RAG com drawer interativo de SOPs). Validado em servidor `uvicorn` real percorrendo todos os 5 cenários do MVP (`0, 1, 2, 3, 8`). |
| `2026-12-27` | **`M4`** | Camada 3 concluída e validada (`21 passed`, `ruff` limpo): `rag.py` (*chunking structure-aware* `§X.Y`, *Contextual Retrieval* e busca híbrida `BM25 + Dense LSA` com `RRF`), `tools.py` (4 ferramentas determinísticas + `verify_diagnosis_compliance` zero-alucinação garantindo travas `SOP-02 §3.2` e `SOP-08 §3.2`) e `copilot.py` (`WellDiagnosticCopilot` com `Gemini`/`OpenAI` + *fallback* determinístico offline). `100%` de aprovação nos 7 cenários de `evals/golden_scenarios.json`, `notebooks/04_rag_and_agent_eval.ipynb` executado e publicado no GitHub. |
| `2026-12-27` | **`M3`** | Camada 2B concluída e validada (`17 passed`, `ruff` limpo): implementado `alarm_gate.py` (`ISA182AlarmGate` com *k-de-n* `[3, 5]`, histerese de retorno ao normal, *cooldown* `60 s` e Guarda *Open-World* por entropia + `DetectionPipeline` integrando `health.py`, `features.py`, `classifier.py` e `explainer.py` no contrato `DetectionResult`). Validado em spikes isolados (`0 -> 8 -> 0`), confirmação única no *cooldown*, episódio real completo de Hidrato (`samples/8`) e séries reais fora do MVP (Classe `6`). |
| `2026-12-26` | **`M2`** | Camada 2A concluída e validada (`12 passed`, `ruff` limpo): `health.py` (*valve-aware* vetorizado), `features.py` (131 features causais multiescala com `T-CKP` unificado, `DP-WELLBORE`/`DP-FLOWLINE`, *wavelet* `db2` e `NaN` nativo para canais mortos), `classifier.py` (`LightGBM`, `XGBoost`, `RandomForest` + `Lead Time` e `SoftED`) e `explainer.py` (`TreeSHAP` C++ nativo). Treino balanceado por `(classe, fonte, poço)` + *sensor-dropout* atingiu `LightGBM Test REAL Macro-F1 = 0,6293` (`SoftED-F1 = 0,7143`, `XGBoost = 0,6464`, `RF = 0,5542`), `Test MIXED Macro-F1 = 0,9664`, `Lead Time = 42.626,6 s` e latência `3,10 ms` (`11,98 ms` com `TreeSHAP`, abaixo do gate `< 15 ms`). Notebooks `02` e `03` executados e `models/metrics_report.json` gerado. |
| `2026-12-26` | **`M1`** | Ambiente Python `3.12.16` provisionado via `uv` (`.venv` + `threewtoolkit==3.4.1`); implementados `loader.py` (isolando `state` fora das 27 variáveis e evitando colisão de nomes `SIMULATED_00001.parquet`), `splitter.py` (0 interseção de `(well_id, event_class)` nos 2.228 arquivos) e `stream.py` (replay causal síncrono e assíncrono `180 s / 15 s`); executado `notebooks/01_eda_3w_v2.ipynb` e validados 7 testes em `pytest` + `ruff`. |
| `2026-12-26` | **`M0`** | Fundação concluída: arquitetura em 4 camadas + Gate `ISA-18.2`, catálogo extensível `0..9`, download local do 3W Dataset v2.0.0 (`1,85 GB`, `2.228` `.parquet`) e `ThreeWToolkit` v3.4.1, 5 SOPs iniciais + template, conversão paralela de 24 PDFs acadêmicos para `.md` em `docs/references/academic_md/`, criação deste roadmap e publicação inicial em `JourdanHen/3w-well-copilot`. |
